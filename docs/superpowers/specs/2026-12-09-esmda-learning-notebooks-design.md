# ES-MDA learning notebooks: design

Date: 2026-12-09
Status: draft for approval

## Intent

Rory needs to learn ES-MDA before using it to invert ERT data, with his
TensorFlow surrogate of R2 as the forward model. He has an MSci in geophysics,
so he knows least squares, Tikhonov regularisation and Gauss-Newton inversion,
but not Kalman methods. The notebooks should teach the method from first
principles and work through the three examples in Todaro et al. (2022). They
end with an ERT set-up that he can carry over to his ML_for_ERT_R2 project.

Success means Rory can:
1. explain every line of the ES-MDA update, and say how it relates to a
   regularised least-squares inversion;
2. choose ensemble size, number of iterations, the alpha schedule,
   transforms, localisation and inflation for a new problem, and recognise
   when one of them is failing;
3. connect ES-MDA to his own forward model in either form: R2 run as a
   separate program, or a batched tf.keras surrogate.

## Goals

- Toy problems first, progressing from simple to hard, then the three paper
  cases, then ERT.
- Theory taken from the paper (Eqs. 1-14), with equation numbers cited, and
  explained in geophysical language.
- All three paper cases. Each runs on Linux with a Python stand-in forward
  model by default. Cases 2 and 3 have optional cells that run the real
  MODFLOW/MT3D models.
- A forward-model interface that works the same way for an external
  executable and for a batched ML surrogate.
- Three ERT parameterisations: pixel-based (a gridded log-resistivity field,
  for example 50 x 100), object-based (a clay lens described by a few
  parameters), and the surrogate's own buried box. Only the box may use
  the surrogate.

## Non-goals

- Changing genES-MDA's own code.
- Reproducing the paper's numbers exactly with the stand-in models. The
  stand-ins are physically similar, not identical.
- Building a production ES-MDA library or HPC scripts.
- Tuning or retraining Rory's actual surrogate.

## Anti-goals (failure even if it runs)

- ES-MDA treated as a black box. If an update can't be traced back to the
  equations, the notebook has failed.
- Paper results quoted inaccurately. Paper numbers are quoted only from the
  PDF, with the table or figure number.
- Theory cells with no runnable example nearby.
- A surrogate prior wider than the surrogate's training distribution. This
  is stated as a rule and demonstrated.

## Constraints

- Platform: Linux laptop, CPU only for now. The env is conda `esmda-learn`,
  defined in this repo's `environment.yml`: Python 3.12, TF 2.21 and Keras
  3.15 (the same pins as ML_for_ERT_R2), plus `flopy`.
- R2: `src/R2_library`, `solver_binaries/R2/R2.e` and the R2 library tests
  are copied into this repo from ML_for_ERT_R2. Rory allowed the copy, and
  the copy may be edited freely. R2.e is a native Linux build. On Windows,
  or with a Windows R2.exe, the same code runs with a `wine` command prefix.
  R2 returns exit code 0 on FATAL errors, so a run counts as successful only
  if R2.out says "ended normally".
- Case 1 (HEC-RAS) drives HEC-RAS through its Windows-only COM controller
  (`win32com`). It cannot run on Linux, so it uses the stand-in only.
- Cases 2 and 3 ship Windows `.exe` builds of MODFLOW-2005 and MT3D-USGS.
  The optional cells use either `wine` with those files or Linux builds from
  `flopy`'s `get-modflow`. They are skipped cleanly if `flopy` or the
  binaries are missing. `flopy` is in the `esmda-learn` env.
- Notebooks: no absolute local paths. Configuration goes in one cell at the
  top. Each notebook starts with a Markdown cell giving the objective,
  inputs, assumptions and expected outputs. Figures have labelled axes and
  units. Random seeds are fixed.
- Code Claude writes is marked with Rory's convention: docstrings start with
  `AI GENERATED FUNCTION - `.

## Approaches considered (for the paper cases)

- A. Real models only. Faithful, but Case 1 cannot run, and Cases 2 and 3
  need wine or new binaries before anything works.
- B. Python stand-ins only. Fast and portable, but never exercises an
  external program.
- **C. Stand-ins by default, plus optional real MODFLOW/MT3D cells for Cases
  2 and 3. Chosen by Rory.** Calling an external program for each ensemble
  member is the same pattern he will use for R2.

## Design

### Files

| File | Content |
|---|---|
| `src/esmda_lib.py` | Small shared module: ES-MDA loop, alpha schedule, Gaspari-Cohn localisation, transforms, metrics, forward-model adapters. Each function is first derived step by step in notebook 01; later notebooks import it. It sits next to `src/R2_library`. |
| `tests/test_esmda_lib.py` | Tests for the update step. In the linear-Gaussian case, ES and ES-MDA must match the exact posterior within sampling error. Also tests the alpha schedule, Gaspari-Cohn values and transform round trips. |
| `notebooks/01_ESMDA_Foundations.ipynb` | Theory plus toy problems |
| `notebooks/02_Case1_Reverse_Flow_Routing.ipynb` | Paper Case 1 |
| `notebooks/03_Case2_Hydraulic_Conductivity.ipynb` | Paper Case 2 |
| `notebooks/04_Case3_Contaminant_Release.ipynb` | Paper Case 3 |
| `notebooks/05_ERT_ESMDA_Pixel_and_Lens.ipynb` | ERT with R2 and a TF surrogate |

Notebooks are numbered, following Rory's convention. Splitting the work into
five notebooks keeps each one runnable in a few minutes. Notebook 05 caches
R2 output to disk.

### Conventions

The ensemble matrix is X with shape (N_p, N_e): one column per member, the
same as genES-MDA and the paper. Each notebook includes a table mapping its
code to genES-MDA's `ES_MDA.py` and `InputSettings.py`, and to the paper's
equation numbers.

### Forward-model interface (`esmda_lib.py`)

The ES-MDA loop sees only one function, `forward(X) -> Y`, where X has shape
(N_p, N_e) and Y has shape (m, N_e). Two adapters provide it:

- `ExternalProgramModel(write_input, run_cmd, read_output, workdir_template,
  n_workers, cmd_prefix=None)`. Each member runs in its own copy of the
  model folder, so runs can be parallel. genES-MDA runs serially in a single
  `Model/` folder, so it can't run members in parallel. `cmd_prefix=["wine"]`
  covers Windows executables. A run fails loudly on a bad exit code or on a
  user-supplied success check (for R2, the "ended normally" check). Failed
  members are reported, never silently dropped.
- `BatchedModel(predict_fn, batch_size, to_input, from_output)`. This makes a
  single batched call per iteration, for example `model.predict` in
  tf.keras. `to_input` and `from_output` hold the surrogate's normalisation
  and its grid-to-data reshaping. Those are where surrogate bugs hide, so
  they are explicit arguments.

Parameterisation is kept separate from the forward model:
`params -> resistivity grid -> forward -> data`. This lets the pixel and
lens cases share the same R2 and surrogate adapters. Rory's surrogate takes
a gridded resistivity tensor of shape (batch, H, W, 1) and returns a gridded
pseudosection of shape (batch, H_out, W_out, 1).

### 01 Foundations: theory and toys (simple to hard)

1. Bayes' rule in inversion language: prior, likelihood, posterior. Compare
   with the Tikhonov objective he already knows.
2. Scalar Kalman update: the posterior is a variance-weighted average of
   prior and data. The Kalman gain is "how much to trust the data".
3. Linear two-parameter problem (straight-line fit). Compare the exact
   Gaussian posterior with an ensemble smoother (ES). Show how the error
   shrinks as N_e grows, and why the observations are perturbed (Eq. 5's
   epsilon term).
4. ES-MDA: why assimilate the same data N times with inflated R. The sum of
   1/alpha must equal 1 (Eq. 1). Show that for a linear problem ES-MDA gives
   the same answer as ES. Cover the geometric alpha schedule (Eqs. 2-3);
   note that genES-MDA's code applies the largest alpha first.
5. Nonlinear problem with few parameters, for example a Theis-type drawdown
   curve. Single-step ES fails or overshoots; ES-MDA succeeds. Compare
   against a dense-grid "true" posterior.
6. Positive parameters and transforms: log and bounded log (Eqs. 18-21).
   Show what goes wrong without them (negative values).
7. Many parameters, small ensemble: a 1D linear deconvolution or gravity
   profile with about 100 parameters and N_e = 20 to 50. Show spurious
   long-range correlations and ensemble collapse. Then fix them with
   Gaspari-Cohn localisation (Eqs. 9-13), inflation (Eq. 14) and relaxation
   (Eq. 8), with before/after figures.
8. Diagnostics: RMSE_obs, parameter RMSE, AES, NSE (Eqs. 22-24); the spread
   of the ensemble data misfit; how to tell collapse from convergence.

### 02-04 Paper cases

Each paper-case notebook follows the same structure: problem and physics;
the paper's set-up (settings table from the repo's `InputSettings.py`); the
stand-in forward model and how it differs from the real one; a run using the
repo's own `Obs.txt`, `Par.txt`, `Ens.txt`, `Errors.txt` and `R.txt` where
they fit; comparison with the paper's figure or table; and one or two
sensitivity experiments (for example, without localisation, or with a
smaller N_e).

- **Case 1, reverse flow routing.** 73 hourly inflows are estimated from 73
  downstream stage readings. The stand-in is a routing model (Muskingum or
  linear-reservoir) plus a Manning rating curve, with the known upstream
  tributary added at the junction. The prior is PdfNormal. Temporal
  localisation uses b_t = 10 h. Inflation r = 1.01, log transform. HEC-RAS
  is explained with a walk-through of the repo's `Mod.py`, but not run.
- **Case 2, five-zone conductivity.** The stand-in is a 2D steady
  finite-difference groundwater solver. It uses the zone map in
  `Model/Kfield_indices.txt`, 100 m cells, constant heads of 100 m and 80 m,
  and a 3000 m^3/day well; the geometry is read from the MODFLOW files.
  Results are compared with Table 1. In the optional cell, real MODFLOW is
  run through `ExternalProgramModel`.
- **Case 3, contaminant release.** Eight source fluxes are estimated. The
  stand-in reuses Case 2's flow field with an explicit finite-volume
  transport solver. A key teaching point: concentration is linear in the
  source flux, so this problem is linear. Results are compared with Table 3.
  The optional cell runs real MT3D.

Paper and repo mismatches to point out, not paper over:
- Case 3: the paper gives N_e = 50, N = 5, m = 28 and b_t = 5 years. The
  repo uses N_e = 40 (`Ens.txt`), N_iter = 6, 35 observations and
  a_time = 18000 (days).
- Case 1: the printed prior ranges in the paper do not match the repo's
  `Func_ens`.

The repo's values are used, and the paper's values are noted.

### 05 ERT

Notebook 05 has three parameterisations. Only the box case may use the
surrogate, because the surrogate is valid only on the buried-box model it was
trained on (Rory, 2026-12-09).

- **Survey and mesh.** R2 forward runs use the local copy of `R2_library`
  (`generate2DSurvey`, `create_buried_box`, `run_r2`) and
  `solver_binaries/R2/R2.e`. The executable path and an optional `wine`
  prefix are set in the config cell. The box case uses the surrogate's training survey: for Run 12, a 200 m
  line, 48 electrodes, pole-pole, 0.25 m cells and 25 m depth. These values
  are read from the training run's `box_parameters.csv` and generator
  settings, never retyped by hand. One R2 run on that survey takes about 1-2
  minutes on the 4-core laptop (measured 2026-12-09). So the box R2
  ensembles are made by a cache-filling script (about 1-1.5 h, run once,
  HEX-capable), and the notebook reads the cache. The lens and pixel cases
  are R2-only, so they use a smaller interactive survey (50 m, 24
  electrodes, 0.5 m cells, 12.5 m deep).
- **Box case (R2 and surrogate).** The parameters are exactly those of the
  training generator: box position and size (x_start, x_end, z_start, z_end,
  or the equivalent centre, width, height and depth) and log10 of the box
  resistivity. The background is fixed at its training value (100 ohm m).
  - **Prior:** the generator's own sampling distribution and ranges, so the
    prior equals the training distribution. Bounded transforms keep every
    member inside those ranges at every iteration, which keeps the surrogate
    inside its training domain.
  - **Forward:** a box is drawn onto the mesh in the same way as
    `create_buried_box`. From there:
    - R2 path: the box goes to `ExternalProgramModel`.
    - Surrogate path: it goes through the training run's exact gridding and
      normalisation into `BatchedModel`, then the output is
      de-normalised.
  - **Data space:** ES-MDA compares data in one stated space, preferably
    log apparent resistivity, using the cells where data exist. Observations
    and predictions pass through the same processing.
  - **Surrogate error:** estimated from the training run's held-out test set
    and added to R as a model-error covariance.
  - **Comparison:** the same box inversion is run with R2 and with the
    surrogate. Compared: wall time, the posteriors, and the data misfit when
    the surrogate-based posterior ensemble is re-run through R2.
- **Surrogate: DNN_Tuned from Run 12 (Rory's choice, 2026-12-09).** Its
  details were checked on the `Claude-Assisted-Mixup-PCA-and-model-fixes`
  branch of ML_for_ERT_R2 and in its `data/` folder.
  - **Model file:** `data/261203_Training_Run_12/ml_models/DNN_Tuned/20261203_182738_DNN_Tuned.keras`
    (74 MB, 6.18 M parameters). It loads with `compile=False` in
    `esmda-learn`. On the laptop CPU, 100 predictions take 0.16 s.
  - **Training data:** Run 12 used Run 10's data, a 3500 / 750 / 750 split
    with `train_test_split(random_state=42)` applied twice (test size 0.3,
    then 0.5).
    - Survey: 200 m line, 48 electrodes, pole-pole, 0.25 m cells, 25 m
      deep.
    - Box ranges (from `box_parameters.csv`): width 1-20 m, height 1-10 m,
      top 2-24.7 m deep (bottoms reach 34.6 m, below the survey depth),
      x anywhere on the line, log10 rho 2.3-4.0 (log-uniform), background
      100 ohm m.
  - **Input:** shape (N, 107, 827, 1). The mesh resistivity is gridded,
    then ln(rho) is min-max scaled using `normalization_params.npz` from
    Run 10's `training_data_processing/`
    (ln rho in [4.605, 9.206], fitted on train only).
  - **Output:** shape (N, 45, 44, 1), the pole-pole pseudosection of ln rho_a
    min-max scaled (ln rho_a in [4.450, 5.699]), folded left. 1034 of the
    1980 cells are valid; the rest are NaN.
  - **De-normalising:** rho_a = exp(y * (max - min) + min).
  - **Data space for ES-MDA:** ln rho_a on the 1034 valid cells of the
    folded grid. R2 output goes through the same `data_to_arrays`, gridding
    and folding chain, so both paths produce exactly the same vector.
  - **Skill:** held-out test skill is +0.855, about the same as ridge
    (+0.856) and the weakest of the Run 12 models (CNN_VFlip_Offset reaches
    +0.990). Its error covariance is therefore large, and adding it to R
    matters.
  - **Code copied from the Run 12 branch:** the processing functions this
    chain needs (`data_to_arrays`, `tablular_coords_to_grid`, the fold,
    `normalize_array_log`, `denormalize_log_minmax`) are copied from
    `src/ML_library` into this repo's `src/ML_library`. Only those functions
    are copied, not the whole library.
  - **Check before use:** regenerate a few Run 10 test boxes with R2 from
    `box_parameters.csv` and push them through the copied chain. The
    resulting input and output arrays must match the stored
    `x_test_normalized_gridded.npy` and `Y_test_normalized_gridded.npy`
    within float32 tolerance. If they don't, the adapter is wrong and the
    surrogate comparison is invalid.
  - **CPU only:** TensorFlow runs on the CPU (the laptop has no GPU). Large
    arrays are memory-mapped (`mmap_mode="r"`): only the 750-sample test set
    is read, for the surrogate-error estimate, and never `x_train`
    (1.2 GB).
- **Lens case (R2 only).** About 8 parameters: centre x and depth, length,
  thickness, roundness (superellipse exponent), dip angle, lens resistivity
  and background resistivity. Bounded transforms keep each parameter in its
  range. A rasteriser draws the lens onto the mesh. Covered: non-uniqueness,
  multimodality (a bimodal posterior can't be represented by the ensemble's
  Gaussian assumption), and why localisation does not apply when the
  parameters have no locations. The box is a special case of the lens
  (square corners, no dip, fixed background), and that link is stated.
- **Pixel case (R2 only).** The parameter grid is 25 x 100 log10(rho) blocks
  of 0.5 m on the small survey by default; Rory's 50 x 100 is a config option, with each block mapped to a set of mesh cells. The prior
  is a Gaussian random field with stated correlation lengths. The notebook
  shows why N_e (about 100) is far smaller than N_p, why spatial localisation
  is needed, and what the posterior mean and standard deviation look like.
- **"The prior is part of the model" section.** This is a key teaching
  section, placed before the surrogate runs. It explains with figures why
  choosing a parameterisation means assuming the earth looks like it, and
  why a surrogate makes that assumption binding:
  1. *Bayes:* the posterior is the prior times the likelihood. Wherever the
     prior gives zero probability, the posterior does too, so no amount of
     data can produce two lenses, a fault or a layered background from a
     one-body parameterisation. The parameterisation is a structural prior,
     not just a convenient set of variables.
  2. *ES-MDA's ensemble subspace:* each update adds a linear combination of
     the ensemble's deviations from its mean. Updated members are therefore
     built from prior members. If the update were done on pixels, a box-only
     prior ensemble would give updated members that are blends of boxes:
     blurred, overlapping shapes that are no longer boxes. Updating the box
     parameters instead means every member is drawn as a valid box, but
     parameter values can drift outside their ranges unless bounded
     transforms are used.
  3. *Surrogate validity:* the surrogate learned the forward response only
     for models like its training set. Any member outside that set (a
     blended pixel field, a rotated or rounded lens, or a box outside the
     trained ranges) gets an unreliable prediction with no warning, and R
     does not account for that error. So the surrogate can only be used with
     the box parameterisation and the training ranges.
  4. *Demonstration:* run the box-trained surrogate on lens members and on
     pixel random-field members. Compare against R2, plotting surrogate error
     against distance from the training set.
  5. *When the assumption is wrong:* invert data from a two-body truth using
     the one-box prior. Show that the misfit stays high and the ensemble
     confidently converges to a wrong answer. Then list what tells you this
     is happening: final data misfit compared with the noise level, and
     residual patterns.

## Left to the builder

- Exact stand-in model formulations and their numerical parameters.
- The toy problems' exact functions and sizes.
- R2 run-time budget: the survey is fixed by the training run, so choose
  N_e, the number of iterations, parallel workers and the cache layout so
  notebook 05 runs in tens of minutes on CPU at most. The R2 runs are cached
  to disk.
- Whether the optional MODFLOW/MT3D cells use wine with the shipped `.exe`
  files, or Linux builds from `get-modflow`.

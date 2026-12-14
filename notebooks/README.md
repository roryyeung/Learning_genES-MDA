# ES-MDA learning notebooks

Five notebooks that teach the ensemble smoother with multiple data assimilation (ES-MDA), as implemented in
genES-MDA (Todaro et al., 2022, *Computers & Geosciences* 167, 105210). They are written for a geophysicist who
knows least squares but is new to Kalman methods. Read them in order.

## Reading order

| Notebook | What it teaches | Run time |
|---|---|---|
| `01_ESMDA_Foundations` | From Bayes and Tikhonov to ES-MDA, one idea at a time: the Kalman update, the alpha schedule, transforms for positive parameters, localisation, inflation and diagnostics. Toy problems only. | well under 1 min |
| `02_Case1_Reverse_Flow_Routing` | Paper Case 1: estimate a river inflow hydrograph (73 values) from downstream stage. Time localisation, fresh versus reused perturbations. Uses a stand-in for HEC-RAS (Windows only). | about 6 s |
| `03_Case2_Hydraulic_Conductivity` | Paper Case 2: five conductivity zones from eleven heads. A finite-difference stand-in for MODFLOW, checked against the paper's tables. | seconds (under 1 min with the MODFLOW cell) |
| `04_Case3_Contaminant_Release` | Paper Case 3: eight contaminant release fluxes from seven wells. Shows what a biased forward model does to the posterior. | about 10 s (about 2 min with `RUN_MT3D = True`) |
| `05_ERT_ESMDA_Pixel_and_Lens` | ES-MDA for electrical resistivity tomography with the R2 solver and a neural-network surrogate (DNN_Tuned): a buried box, a clay lens and a pixel grid. Shows that the parameterisation is itself an assumption about the earth. | about 1-3 min with the caches filled; see below for a cold start |

## Set-up

Nothing outside this repository is needed. The surrogate files from ML_for_ERT_R2 are already copied into
`data/ert_run12/` (see the README there), and R2 is in `solver_binaries/R2/`.

**R2 needs Linux x86-64.** `solver_binaries/R2/R2.e` is a statically linked Linux x86-64 executable, and the code runs
`./R2.e` directly: no `wine` is needed. Notebook 05 therefore cannot run R2 on Windows or macOS (the R2 tests are
skipped there, see `tests/conftest.py`).

```
conda env create -f environment.yml
conda activate esmda-learn
python -m ipykernel install --user --name esmda-learn --display-name "Python (esmda-learn)"
jupyter lab notebooks/
```

Choose the `esmda-learn` kernel and use Run All. Only a CPU is needed (no GPU). Tests: `pytest -q` from the repo root. The notebook 05 test is skipped until the R2 cache is filled (see below).

## Optional solvers

The notebooks run without these; the optional cells print why they were skipped.

- **MODFLOW** (notebook 03, section 9, flag `RUN_MODFLOW = True`) needs `flopy` (in the environment), `wine` and
  `mf2005dbl.exe`, which is in `Examples/Examples_paper_Todaro_et_al_2022/Case2/Model/`. Without them the cell is skipped.
- **MT3D** (notebook 04, flag `RUN_MT3D`, default `False`) needs `flopy`, `wine` and `mt3d-usgs_1.1.0_64.exe`
  (in `Case3/Model/`). With the default, the notebook loads a stored real-MT3D run from `src/paper_models/data/`,
  so you see the paper's model without running it. Setting `True` re-runs MT3D and overwrites the stored results.

## Notebook 05: the R2 cache

The box case needs 263 R2 runs on the surrogate's 200 m, 48-electrode mesh. They are made once and cached in
`.cache/ert/notebook05/`, which is git-ignored, so a fresh clone has no cache. On a 2-core, 4-thread laptop a cold fill took
about 4.3 h (about 224 s per batch of 4 runs). A warm notebook takes about 1-3 min.

Fill the cache before running the notebook:

```
python notebooks/05b_run_r2_box_ensembles.py --dry-run   # print the plan and a time estimate, run nothing
python notebooks/05b_run_r2_box_ensembles.py             # the runs; add --workers N to change the parallelism
```

You can interrupt it safely: finished chunks are cached and a re-run skips them. If you run notebook 05 cold
instead, it warns that members are not in the cache and then runs R2 itself, so expect the same hours of waiting.
The smaller lens and pixel cases (50 m survey) fill their own cache the first time, in about 17 minutes.

`notebooks/tools/build_nb05.py` regenerates notebook 05 (unexecuted) from its cell sources. Edit that file, not the
notebook, if you change the notebook.

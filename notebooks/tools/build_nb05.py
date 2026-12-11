"""AI GENERATED FUNCTION - Build notebooks/05_ERT_ESMDA_Pixel_and_Lens.ipynb (unexecuted) from the cells below.

Usage, from the repository root:
    python notebooks/tools/build_nb05.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=esmda-learn \
        --ExecutePreprocessor.timeout=-1 notebooks/05_ERT_ESMDA_Pixel_and_Lens.ipynb
Edit the cells here, rebuild, then execute (warm, after 05b_run_r2_box_ensembles.py has filled the R2 cache).
"""
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[2]
cells = []


def md(text):
    """AI GENERATED FUNCTION - Append a Markdown cell with the given text."""
    cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    """AI GENERATED FUNCTION - Append a code cell with the given source."""
    cells.append(nbformat.v4.new_code_cell(text.strip("\n")))


# =====================================================================================  intro
md(r"""
# 05 · ES-MDA for ERT: a buried box (R2 and its DNN surrogate), a clay lens and a pixel grid

**Objective.** Apply ES-MDA to electrical resistivity tomography (ERT), the problem notebooks 01-04 prepare for. The forward model is the finite-element solver **R2**,
and for one parameterisation also **DNN_Tuned**, the neural-network surrogate of R2 from ML_for_ERT_R2 (Training Run 12). Three ways of describing the ground are compared:
a **buried box** (5 numbers, the surrogate's own training model), a **clay lens** (8 numbers) and a **pixel grid** (2500 blocks).
Before any inversion, §2 shows why the choice of parameterisation is itself an assumption about the earth, and why a surrogate makes that assumption binding.

**Inputs.**
- From ML_for_ERT_R2 (read in place, never copied; path from the environment variable `ERT_R2_REPO`, default `../../../260804_ML_for_ERT_R2`): the DNN_Tuned model file, the Run 10 normalisation bounds,
  the 750 stored test samples (`x_test`, `Y_test`, memory-mapped) and `box_parameters.csv` (the 5000 training boxes).
- R2 (`solver_binaries/R2/R2.e`) and the copied `R2_library`. The chain from parameters to data is in `src/ert/` (box, lens, pixel, R2 runner, surrogate adapter, cache); the box case's settings and seeds are in `src/ert/notebook05.py`.
- The box case's R2 runs come from a **cache** filled once by `notebooks/05b_run_r2_box_ensembles.py` (§1 explains why).

**Assumptions.**
- Synthetic data: every "observation" is an R2 run on a known truth plus Gaussian noise of 3 % on $\rho_a$ ($\sigma = 0.03$ in $\ln\rho_a$). The truths are known, so parameter errors can be measured.
- The box case uses the surrogate's training survey (200 m line, 48 electrodes, pole-pole, 0.25 m cells) and its exact mesh. The lens and pixel cases use a smaller 50 m survey so that R2 takes seconds, not minutes; there is no surrogate for it.
- The data space is $\ln\rho_a$ throughout.

**Expected outputs.** Three sanity checks of the set-up; five figures on "the prior is part of the model"; posteriors of the box with R2, with the surrogate (with and without its error in $\mathbf{R}$) and the surrogate's posterior re-checked with R2;
a lens posterior with its trade-offs; pixel posteriors with and without localisation; a summary table and what to change for your own survey.
**Run time:** about 1-3 minutes with the caches filled (measured in the last cell). Filling them took about 4.3 hours of R2 for the 200 m survey (the script; 263 runs) and about 17 minutes for the lens and pixel cases (the first run of this notebook), on a 2-core, 4-thread laptop.

| § | Topic |
|---|---|
| 1 | Set-up: the surrogate's training run, and three checks |
| 2 | The prior is part of the model |
| 3 | Box with R2 |
| 4 | Box with the surrogate, and its error in $\mathbf{R}$ |
| 5 | Lens with R2 |
| 6 | Pixel grid with R2, with and without localisation |
| 7 | Summary, and carrying this over to ML_for_ERT_R2 |
""")

md(r"""
## Symbols

The notation follows notebooks 01 to 04. Matrices have **one column per ensemble member**.

| Symbol | Shape | Meaning |
|---|---|---|
| $N_p$ | – | number of parameters: 5 (box), 8 (lens), 2500 (pixel) |
| $m$ | – | number of data: 1034 (box: the valid cells of the surrogate's pseudosection grid) or 231 (50 m survey) |
| $N_e$ | – | ensemble size: 40 (box), 60 (lens), 100 (pixel) |
| $\mathbf{X}$ | $(N_p, N_e)$ | parameter ensemble |
| $\mathbf{Y} = g(\mathbf{X})$ | $(m, N_e)$ | predicted data, $\ln\rho_a$ (ln Ω·m) |
| `d_obs` | $(m,)$ | observed data, $\ln\rho_a$ |
| $\mathbf{R}$ | $(m, m)$ | data-error covariance: noise $\sigma^2\mathbf{I}$, plus the surrogate's error covariance $\mathbf{C}$ in §4 |
| $\mathbf{u}$ | $(5,)$ | box parameters, each in $(0, 1)$: the generator's own uniform draws (width, height, $x$, depth, $\log_{10}\rho$) |
| $\rho$, $\rho_a$ | – | resistivity and apparent resistivity (Ω·m); also the localisation weight $\rho$ of Eq. 13 in §6 (the context tells which) |
| $\chi^2/m$ | – | misfit of the ensemble-mean prediction in units of the noise, $\frac{1}{m}\sum_i (\bar y_i - d_i)^2/\sigma^2$; about 1 means "fitted to the noise level" |
""")

md(r"""
## Configuration

The library lives in `../src`, relative to this notebook. The box case's settings and seeds live in `src/ert/notebook05.py`, because the cache-filling script must use exactly the same ones (§1); they are printed in §1.
The lens and pixel settings are here. All three cases use the same noise level.
""")

code(r"""
import json
import os
import sys
import time
from pathlib import Path

NOTEBOOK_START = time.perf_counter()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path.cwd().parent / "src"))
from esmda_lib import localisation_matrices, run_esmda
from ert import box, lens, mesh, notebook05, pixel, plots, run12_config, surrogate
from ert.run12_config import SMALL_SURVEY

N_WORKERS = 4                          # parallel R2 runs (one core each)
BOX_N_E_LARGE = 200                    # a larger box ensemble in section 4 (cheap with the surrogate)
SEED = 42                              # lens and pixel cases; the box case's seeds are in src/ert/notebook05.py
NOISE_SIGMA = notebook05.NOISE_SIGMA   # 0.03 in ln(rho_a), i.e. 3 % Gaussian noise on rho_a, in all three cases

# Lens case (section 5), 50 m survey
LENS_N_E = 60
LENS_N_ITER = 4
LENS_TRUTH = np.array([20.0, -3.5, 14.0, 2.5, 4.0, 10.0, 1.0, 2.0])  # xc, zc (m), length, thickness (m), roundness, dip (deg), log10 rho lens, log10 rho background

# Pixel case (section 6), same survey and data
PIXEL_N_E = 100
PIXEL_N_ITER = 4
PIXEL_NZ, PIXEL_NX = 25, 100           # blocks of 0.5 m over 12.5 m x 50 m
GRF = dict(corr_len_x=8.0, corr_len_z=2.0, mean_log10=2.0, std_log10=0.4)   # prior: Gaussian random field of log10(rho)
LOCALISATION_LENGTHS = (6.0, 12.0, 24.0)   # m, Gaspari-Cohn lengths b to compare (weight 0 beyond 2b); 6 m is the brief's

plt.rcParams["figure.dpi"] = 90
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
""")

# =====================================================================================  section 1
md(r"""
## 1. Set-up: the surrogate's training run, and three checks

`run12_config.load()` reads the Run 12 settings from ML_for_ERT_R2 and checks every row of `box_parameters.csv` against the survey and the box prior written in `src/ert/run12_config.py` (it raises an error if they disagree).
Nothing is typed in from memory: the survey, the prior ranges and the normalisation bounds below all come from, or are checked against, the training run's files. If the data or R2 are missing, the notebook stops here with the reason.
""")

code(r"""
try:
    cfg = run12_config.load()
except FileNotFoundError as error:
    raise SystemExit(f"Notebook 05 needs ML_for_ERT_R2's Run 12 data, which was not found ({error}). "
                     "Set the environment variable ERT_R2_REPO and restart the kernel.")
if not mesh.R2_EXE.is_file():
    raise SystemExit("R2 not found at solver_binaries/R2/R2.e")

print("ML_for_ERT_R2:", os.path.relpath(cfg.ert_repo), "   surrogate:", cfg.model_path.relative_to(cfg.ert_repo))
print("survey:   ", cfg.survey)
print("box prior:", cfg.prior)
print("ln(rho) and ln(rho_a) normalisation bounds (ln ohm.m):", cfg.norm)

x_test = np.load(cfg.x_test_path, mmap_mode="r")
Y_test = np.load(cfg.Y_test_path, mmap_mode="r")
mask = surrogate.valid_mask(cfg)
m = int(mask.sum())
print(f"\nstored test set: x_test {x_test.shape} (normalised ln rho on the 107 x 827 input grid), "
      f"Y_test {Y_test.shape} (normalised ln rho_a, folded pseudosection)")
print(f"data vector: ln rho_a on the m = {m} cells of the 45 x 44 grid that hold a measurement")
print(f"box case: N_e = {notebook05.N_E}, N_iter = {notebook05.N_ITER}, noise sigma = {NOISE_SIGMA}; seeds: truth {notebook05.TRUTH_SEED}, "
      f"prior {notebook05.PRIOR_SEED}, noise {notebook05.NOISE_SEED}, ES-MDA {notebook05.ESMDA_SEED}")
""")

md(r"""
**Why a cache, and a separate script.** One R2 run on this survey takes about 1 minute alone and about 4 minutes when four run at once on this laptop (2 cores, 4 threads), so four runs take 224 s.
The 200 m survey needs 263 of them (planned below): about 4 hours. `notebooks/05b_run_r2_box_ensembles.py` makes them once, and each result is stored on disk under `.cache/ert/notebook05/`
(git-ignored), named by a hash of the member's parameters and the survey settings. This notebook then makes **the very same calls with the same seeds**. ES-MDA is deterministic once its seeds and its forward outputs are fixed,
so it asks R2 for exactly the members the script ran, and reads each from the cache. If the cache is missing, the next cell runs the script's function here instead (with the time estimate printed).
""")

code(r"""
if notebook05.cache_is_filled():
    print("The box case's R2 runs are cached (05b_run_r2_box_ensembles.py has run).")
else:
    n_runs = sum(n for _, n in notebook05.planned_runs())
    print(f"The box case's R2 cache is not filled: running {n_runs} R2 runs now, about "
          f"{notebook05.estimated_hours(n_runs, N_WORKERS):.1f} h (better: run notebooks/05b_run_r2_box_ensembles.py in a terminal).")
    notebook05.fill_cache(cfg, N_WORKERS)
for stage, n_runs in notebook05.planned_runs():
    print(f"  {stage:<40}{n_runs:>4} R2 runs")

start = time.perf_counter()
surrogate_model, errors, C = notebook05.surrogate_and_error(cfg)   # DNN_Tuned, its error on the 750 test samples, their covariance
R_noise = notebook05.noise_covariance(m)                            # sigma^2 I
print(f"\nDNN_Tuned loaded and its error on the 750 test samples computed in {time.perf_counter() - start:.0f} s")
""")

md(r"""
**The survey and the prior.** The truth and the prior ensemble are drawn by `notebook05.truth_and_prior()`: five uniform numbers $\mathbf{u}$ per box, turned into a box by `box.unit_to_box` exactly as the training-data generator did.
So **the prior is the training distribution**. The figure shows the region of interest with ten prior boxes.
The Run 10 electrode layout is odd, and R2 must use it to match the training data: electrode 2 is at $x = -2$ m, electrodes 3-46 every 4.5 m from 4.25 to 197.75 m, electrode 47 far out at 969.75 m, and the remotes at $-2030$ and $2229.75$ m.
""")

code(r"""
u_true, U0 = notebook05.truth_and_prior()
run10_mesh = mesh.make_mesh(cfg.survey)
electrode_x = np.array([run10_mesh.x_coords[column - 1] for _, column, _ in run10_mesh.electrodes])
on_line = electrode_x[(electrode_x > -5) & (electrode_x < 205)]
print(f"{len(electrode_x)} electrodes; x of the first three and the last three (m): {electrode_x[:3]} ... {electrode_x[-3:]}")

fig, ax = plt.subplots(figsize=(12, 3.0))
for j in range(10):
    ax.plot(*plots.box_outline(U0[:, j]), color="C0", lw=1, label="prior boxes (10 of 40)" if j == 0 else None)
ax.plot(on_line, np.zeros_like(on_line), "kv", ms=4, label=f"electrodes on the line ({len(on_line)} of {len(electrode_x)})")
ax.axhline(cfg.survey.depth_m, color="k", ls=":", lw=1, label="survey depth (boxes may extend below it)")
ax.set(xlim=(-5, 205), ylim=(-36, 1), xlabel="x (m)", ylabel="z (m)", title="Region of interest of the Run 10/12 survey")
ax.legend(fontsize=8, loc="lower left", ncol=3)
plt.tight_layout()
""")

md(r"""
**Check 1: our prior is the training distribution.** 5000 draws of `unit_to_box` against the 5000 training boxes in `box_parameters.csv`, quantity by quantity, with the two-sample Kolmogorov-Smirnov statistic (0 = identical distributions; about 0.03 is sampling noise for 5000 against 5000).
""")

code(r"""
training = pd.read_csv(cfg.box_csv)
draws = box.unit_to_box(np.random.default_rng(SEED).uniform(size=(5, 5000)))
quantities = {
    "width (m)": (training["box_width_m"], draws["x_end"] - draws["x_start"]),
    "height (m)": (training["box_height_m"], draws["z_start"] - draws["z_end"]),
    "x_start (m)": (training["x_start"], draws["x_start"]),
    "z_start, top (m)": (training["z_start"], draws["z_start"]),
    "log10 rho (ohm.m)": (training["log10_box_resistivity"], draws["log10_rho"]),
}
fig, axes = plt.subplots(1, 5, figsize=(15, 2.8))
for ax, (label, (from_csv, ours)) in zip(axes, quantities.items()):
    bins = np.linspace(min(from_csv.min(), ours.min()), max(from_csv.max(), ours.max()), 30)
    ax.hist(from_csv, bins, density=True, alpha=0.5, label="box_parameters.csv")
    ax.hist(ours, bins, density=True, histtype="step", color="k", label="unit_to_box(uniform u)")
    ax.set(xlabel=label, title=f"KS = {ks_2samp(from_csv, ours).statistic:.3f}")
axes[0].set_ylabel("density")
axes[0].legend(fontsize=7)
plt.tight_layout()
""")

md(r"""
**Check 2: R2 reproduces a stored training target.** Test sample 0 of Run 10 is found again in `box_parameters.csv` (the row whose rendered input equals `x_test[0]` to $10^{-6}$), run through our R2 chain (`BoxR2`: same mesh, same `res.dat` format, same gridding and fold),
and compared with the stored `Y_test[0]`. If this failed, R2 and the surrogate would not be predicting the same numbers, and every comparison below would be meaningless. (The test suite checks three samples.)
**Check 3** is the surrogate on the same sample: its error is what §4 puts into $\mathbf{R}$.
""")

code(r"""
u_stored = notebook05.stored_test_sample_box(cfg, surrogate_model, notebook05.STORED_TEST_SAMPLE)
r2_truths = notebook05.box_r2(cfg, "stored test sample and truth", N_WORKERS)    # BoxR2 + cache
d_stored_r2 = r2_truths(u_stored[:, None])[:, 0]
scale = cfg.norm.output_max - cfg.norm.output_min
d_stored = np.asarray(Y_test[notebook05.STORED_TEST_SAMPLE, ..., 0])[mask] * scale + cfg.norm.output_min
d_stored_surrogate = surrogate_model(u_stored[:, None])[:, 0]
print(f"check 2, R2 against the stored target:        max |difference| = {np.abs(d_stored_r2 - d_stored).max():.1e} ln(ohm.m)")
print(f"check 3, surrogate against the stored target: RMS {np.sqrt(np.mean((d_stored_surrogate - d_stored) ** 2)):.4f}, "
      f"max {np.abs(d_stored_surrogate - d_stored).max():.4f} ln(ohm.m)   (noise sigma {NOISE_SIGMA})")
assert np.abs(d_stored_r2 - d_stored).max() < 1e-4, "R2 does not reproduce the training data: the chain is wrong"
""")

md(r"""
**What to notice.** R2 reproduces the stored target to about $10^{-7}$, so the R2 path and the surrogate's training data are the same function. The surrogate's error on this sample is about 0.009 RMS, a third of the noise $\sigma = 0.03$, though at its worst cell (0.05) it exceeds $\sigma$.

Three small helpers for the rest of the notebook: the misfit $\chi^2/m$, the physical box quantities of an ensemble, and whether the truth lies in a member spread's 5-95 % band.
""")

code(r"""
def chi2_per_m(Y, d_obs, sigma=NOISE_SIGMA):
    '''AI GENERATED FUNCTION - Misfit of the ensemble-mean prediction in units of the noise; about 1 = fitted to the noise level.'''
    return float(np.mean(((Y.mean(axis=1) - d_obs) / sigma) ** 2))


def box_quantities(U):
    '''AI GENERATED FUNCTION - Physical quantities of each box of an ensemble U (5, N_e).'''
    geometry = box.unit_to_box(U)
    return {"width (m)": geometry["x_end"] - geometry["x_start"],
            "height (m)": geometry["z_start"] - geometry["z_end"],
            "x centre (m)": (geometry["x_start"] + geometry["x_end"]) / 2,
            "depth to top (m)": -geometry["z_start"],
            "log10 rho (ohm.m)": geometry["log10_rho"]}


def in_band(samples, truth):
    '''AI GENERATED FUNCTION - True if the truth lies between the 5th and 95th percentile of the samples.'''
    low, high = np.percentile(samples, [5, 95])
    return bool(low <= truth <= high)
""")

# =====================================================================================  section 2
md(r"""
## 2. The prior is part of the model

Choosing a parameterisation means assuming that the earth looks like it. A box parameterisation can only ever produce one box in a 100 Ω·m half-space, whatever the data say.
That is not a defect of ES-MDA; it is what a prior is. The five parts below show it from five sides, and the last two show what it costs when the assumption is wrong.
For the surrogate the assumption is not optional: the network has only ever seen boxes, so the box prior is the only one under which its predictions mean anything.

### 2.1 Bayes: the posterior lives where the prior does

The posterior is prior $\times$ likelihood (notebook 01). Where the prior is zero, so is the posterior, and no amount of data changes that.
A one-dimensional example: the box width has a uniform prior on 1-20 m (the training range), and suppose the data favour a width of 24 m ($\pm 3$ m).
""")

code(r"""
width = np.linspace(0, 32, 641)                                     # m
prior = ((width >= 1) & (width <= 20)) / 19.0
likelihood = np.exp(-0.5 * ((width - 24) / 3) ** 2)
posterior = prior * likelihood
posterior /= np.trapezoid(posterior, width)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(width, prior, label="prior: uniform on 1-20 m (the training range)")
ax.plot(width, likelihood / np.trapezoid(likelihood, width), label="likelihood: the data say 24 ± 3 m")
ax.fill_between(width, posterior, alpha=0.4, color="C2", label="posterior = prior x likelihood")
ax.set(xlabel="box width (m)", ylabel="probability density (1/m)", title="Zero prior probability means zero posterior probability")
ax.legend(fontsize=8)
plt.tight_layout()
""")

md(r"""
**What to notice.** The posterior piles up against the 20 m bound: the most likely width it allows is the largest the prior allows. Nothing above 20 m is possible.
The same holds for structure: a one-box prior gives zero probability to two boxes, a layered background or a fault, so the posterior does too. The parameterisation is a **structural prior**, not just a convenient set of variables.

### 2.2 ES-MDA's ensemble subspace: averaging boxes in pixel space does not give a box

Each ES-MDA update adds to every member a linear combination of the ensemble's deviations from its mean (notebook 01, Eq. 5). If the parameters were the resistivity of every cell (pixels), an ensemble of boxes would be updated into **blends of boxes**.
The simplest blend is the average of two members. Updating the box parameters instead averages the numbers $\mathbf{u}$, and every member stays a valid box.
""")

code(r"""
background = surrogate_model.load_background()          # the 100 ohm.m forward model of the Run 10 mesh (one cached R2 run)
u_a = box.box_to_unit(dict(x_start=50.0, x_end=70.0, z_start=-3.0, z_end=-9.0, log10_rho=3.5))[:, 0]
u_b = box.box_to_unit(dict(x_start=80.0, x_end=95.0, z_start=-8.0, z_end=-16.0, log10_rho=2.5))[:, 0]
log10_a = box.render_box(background, u_a)["log10(resis)"].to_numpy()
log10_b = box.render_box(background, u_b)["log10(resis)"].to_numpy()
panels = {"box A": log10_a, "box B": log10_b,
          "pixel update: (A + B) / 2 in log10 rho": (log10_a + log10_b) / 2,
          "parameter update: the box of (u_A + u_B) / 2": box.render_box(background, (u_a + u_b) / 2)["log10(resis)"].to_numpy()}

fig, axes = plt.subplots(2, 2, figsize=(12, 4.6), sharex=True, sharey=True)
for ax, (title, values) in zip(axes.ravel(), panels.items()):
    image, extent = plots.cell_image(background["x"], background["z"], values, (30, 115), (0, -20), cfg.survey.cell_m)
    shown = ax.imshow(image, extent=extent, cmap="viridis", vmin=2, vmax=3.5, aspect="auto")
    ax.set(title=title, xlabel="x (m)" if ax in axes[1] else "", ylabel="z (m)" if ax in axes[:, 0] else "")
    ax.grid(False)
fig.colorbar(shown, ax=axes, label="log10 rho (ohm.m)")
""")

md(r"""
**What to notice.** The pixel average is two half-strength boxes, neither at 3162 nor at 316 Ω·m: a model the box prior can never produce, and which the surrogate never saw.
The parameter average is a proper box (between the two in position, size and resistivity). That is why the box case updates $\mathbf{u}$, through a logit transform (`box.box_transform`), which also keeps every $u$ inside $(0, 1)$ and so every box inside the training ranges.

### 2.3 Surrogate validity: what the network has seen

DNN_Tuned learned R2's response only for its training set: one resistive box of 200-10000 Ω·m in a 100 Ω·m half-space. Its inputs are $\ln\rho$ min-max scaled with the training range (100-10000 Ω·m, printed in §1). A member outside that set,
such as a conductive clay lens, a smooth random field, or a box outside the trained ranges, still gets a prediction, with no warning, and the error estimated on the test set (§4) says nothing about it.
""")

code(r"""
lenses_ood, fields_ood = notebook05.ood_members()          # out-of-distribution members on the 200 m line (used in 2.4)
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.hist(training["log10_box_resistivity"], bins=40, density=True, color="C0", alpha=0.6, label="training boxes (box_parameters.csv)")
ax.axvline(np.log10(cfg.survey.background_ohm_m), color="C0", lw=3, label="training background (100 ohm.m)")
lens_bounds = notebook05.LENS_PRIOR_200M
ax.axvspan(*lens_bounds.log10_rho_lens, color="C3", alpha=0.25, label="lens prior: lens")
ax.axvspan(*lens_bounds.log10_rho_bg, color="C1", alpha=0.25, label="lens prior: background")
ax.hist(fields_ood.ravel(), bins=40, density=True, histtype="step", color="k", label="random-field blocks")
ax.axvspan(np.log10(np.exp(cfg.norm.input_min)), np.log10(np.exp(cfg.norm.input_max)), ymin=0.93, ymax=1, color="k", alpha=0.5,
           label="range of the normalised training inputs")
ax.set(xlabel="log10 rho (ohm.m)", ylabel="density", title="Resistivities the surrogate has seen, and those of other priors")
ax.legend(fontsize=7, loc="upper right")
plt.tight_layout()
""")

md(r"""
**What to notice.** The training inputs span 100-10000 Ω·m, and the only value below 200 Ω·m is the 100 Ω·m background. A clay lens (3-50 Ω·m) is entirely outside, and about half of a random field's blocks are below 100 Ω·m.
Even where the values are inside the range, the *shapes* are not: the network never saw a dipping lens or a smooth field.

### 2.4 Demonstration: the surrogate against R2 outside its training set

`notebook05.ood_members()` draws a few lenses (a lens prior scaled to the 200 m line, with clay resistivities) and Gaussian random fields (1 m blocks, correlation lengths 32 m by 8 m, $\log_{10}\rho$ = 2 ± 0.4) on the same 200 m line.
Each is run through R2 (cached) and through the surrogate, and compared with prior boxes. Ten of each. Every R2 run on this survey costs about a minute of computing (224 s for a batch of four running at once), so these 20 runs took about 25 minutes of R2 when the cache was filled.
""")

code(r"""
n_ood = notebook05.N_OOD
grid_200m = notebook05.grf_grid_map(background)
lens_models = [lens.render_forward_model(background, lenses_ood[:, j]) for j in range(n_ood)]
field_models = [grid_200m.render_forward_model(background, fields_ood[:, j]) for j in range(n_ood)]
box_members = U0[:, :10]                                     # their R2 runs are the first ES-MDA iteration of section 3 (cached)

r2_of = {"box (training distribution)": notebook05.box_r2(cfg, "box ES-MDA (R2)", N_WORKERS)(box_members),
         "clay lens": notebook05.lens_r2(cfg, N_WORKERS)(lenses_ood),
         "random field": notebook05.grf_r2(cfg, N_WORKERS)(fields_ood)}
surrogate_of = {"box (training distribution)": surrogate_model(box_members),
                "clay lens": surrogate_model.predict_forward_models(lens_models),
                "random field": surrogate_model.predict_forward_models(field_models)}
rms_error = {kind: np.sqrt(np.mean((surrogate_of[kind] - r2_of[kind]) ** 2, axis=0)) for kind in r2_of}
for kind, values in rms_error.items():
    print(f"{kind:<30} RMS surrogate - R2 per member (ln ohm.m): {np.round(values, 3)}")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
ax = axes[0]
for k, (kind, values) in enumerate(rms_error.items()):
    ax.plot(np.full(len(values), k), values, "o", color=f"C{k}", alpha=0.7)
ax.axhline(NOISE_SIGMA, color="k", ls="--", label=f"noise sigma = {NOISE_SIGMA}")
ax.axhline(np.sqrt(np.mean(errors ** 2)), color="k", ls=":", label="test-set RMS error (750 boxes)")
ax.set(yscale="log", xticks=range(3), xticklabels=list(rms_error), xlim=(-0.5, 2.5), ylabel="RMS error per member (ln ohm.m)",
       title="Surrogate error against R2")
ax.legend(fontsize=8)
ax = axes[1]
for k, kind in enumerate(r2_of):
    ax.plot(r2_of[kind].ravel(), surrogate_of[kind].ravel(), ".", ms=1, color=f"C{k}", label=kind)
limits = [min(r.min() for r in r2_of.values()), max(r.max() for r in r2_of.values())]
ax.plot(limits, limits, "k--", lw=1)
ax.set(xlabel="ln rho_a from R2 (ln ohm.m)", ylabel="ln rho_a from the surrogate (ln ohm.m)", title="Every datum of every member")
ax.legend(fontsize=8, markerscale=10)
plt.tight_layout()
""")

md(r"""
**What to notice.** For boxes from the prior the surrogate's error (0.002-0.012, mean 0.007) is at the level of the test-set error, well below the noise. For the lenses (0.10-0.72, mean 0.38) and the random fields (0.19-0.81, mean 0.46) it is 3 to 27 times the noise, about 13-15 times on average: the network answers, with no warning, and wrongly.
The scatter plot shows how: the box points sit on the 1:1 line, but for lenses and fields the surrogate's predictions stay near the plain 100 Ω·m response ($\ln\rho_a \approx 4.6$) wherever R2 goes lower, with a few spurious spikes. It cannot produce $\rho_a$ below about 85 Ω·m, the bottom of its training outputs.
Ten members of each kind are still few, but the mean error is 53 (lenses) and 63 (fields) times the box members' mean (0.007), and even the best out-of-distribution member is 14 times it, so more members would not change the conclusion.
So a surrogate may only be used inside its training distribution: here, the box prior with its ranges, enforced by the transform. A surrogate prior wider than its training distribution is a rule broken, not a modelling choice.

### 2.5 When the assumption is wrong: two boxes, inverted with the one-box prior

The data now come from **two** boxes (R2, the same 3 % noise draw as §3). The inversion uses the one-box prior, with the surrogate as the forward model and its error in $\mathbf{R}$ (as in §4; cheap, and every member is a single box inside the training ranges, so the surrogate is valid for every member it sees).
ES-MDA can only answer with one box. What do the diagnostics say?
""")

code(r"""
u_two = notebook05.two_box_unit()
d_two_true = notebook05.two_box_r2(cfg, N_WORKERS)(u_two[:, None])[:, 0]
d_two = notebook05.add_noise(d_two_true)
result_wrong = notebook05.run_box_esmda(surrogate_model, U0, d_two, R_noise + C)
Y_wrong_final = surrogate_model(result_wrong.X_history[-1])
chi2_wrong = [chi2_per_m(Y, d_two) for Y in result_wrong.Y_history] + [chi2_per_m(Y_wrong_final, d_two)]   # surrogate predictions
print("chi2/m: prior, then after each update:", np.round(chi2_wrong, 1))
print(f"chi2/m of the two-box truth itself (R2):  {chi2_per_m(d_two_true[:, None], d_two):.2f}")
final_wrong = box_quantities(result_wrong.X_history[-1])
for name, values in final_wrong.items():
    print(f"  {name:<20} posterior {values.mean():7.2f} ± {values.std():5.2f}")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
for j in range(notebook05.N_E):
    ax.plot(*plots.box_outline(result_wrong.X_history[-1][:, j]), color="C1", lw=0.6, alpha=0.6,
            label="posterior members (one-box prior)" if j == 0 else None)
for k in range(2):
    ax.plot(*plots.box_outline(u_two[5 * k:5 * k + 5]), "k", lw=2, label="the two-box truth" if k == 0 else None)
ax.set(xlim=(0, 200), ylim=(-36, 0), xlabel="x (m)", ylabel="z (m)", title="Posterior of the wrong prior")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
residual = plots.pseudosection_grid((d_two - Y_wrong_final.mean(axis=1)) / NOISE_SIGMA, mask)
shown = ax.imshow(residual, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
fig.colorbar(shown, ax=ax, label="(d_obs - mean prediction) / sigma")
ax.set(xlabel="pseudosection column (folded grid)", ylabel="pseudo-depth level", title="Normalised residuals of the final ensemble")
ax.grid(False)
plt.tight_layout()
""")

md(r"""
**What to notice.**
- **The ensemble settles on one box that is neither true box**: at $x \approx 55$-80 m, between the two but much nearer the first, with its top pinned at 2 m and its height at 10 m. Those are the **bounds of the prior**: like the width in §2.1, the posterior piles up where the prior stops, because the one-box model would need something it is not allowed to be.
  Depth and height are tight ($\pm 0.05$ and $\pm 0.2$ m), so the spread does not warn you.
- **The misfit does not fall at all.** $\chi^2/m$ is about 6 for the prior and still about 6 after four updates, while the two-box truth itself has $\chi^2/m \approx 1$. The correct-prior runs of §3-§4 reach about 1.
- **The residuals have structure**: strong, coherent patches in the shallow levels above both true boxes. Independent noise would look like salt and pepper, as in the deep levels.

These two checks, **final misfit against the noise level** and **residual patterns**, are what tell you the prior is wrong. A narrow posterior is not one of them.
The same lesson as notebook 04's biased stand-in: a model that cannot represent the truth gives a tight, wrong answer.
""")

# =====================================================================================  section 3
md(r"""
## 3. Box with R2

The truth is a box drawn from the prior (seed 7). The data are its R2 response plus 3 % Gaussian noise on $\rho_a$, i.e. $\sigma = 0.03$ in $\ln\rho_a$ on each of the 1034 data, and $\mathbf{R} = \sigma^2\mathbf{I}$.
ES-MDA runs $N_e = 40$ members for $N = 4$ iterations ($\alpha_i = 4$, constant), with the logit transform on $\mathbf{u}$ and **no localisation**: the five box parameters have no position, so a distance between a parameter and a datum means nothing.
""")

code(r"""
d_true = r2_truths(u_true[:, None])[:, 0]
d_obs = notebook05.add_noise(d_true)
for name, values in box_quantities(u_true[:, None]).items():
    print(f"truth {name:<20} {values[0]:8.2f}")
print(f"chi2/m of the truth's own R2 data against d_obs: {chi2_per_m(d_true[:, None], d_obs):.2f} (the noise alone)")

start = time.perf_counter()
result_r2 = notebook05.run_box_esmda(notebook05.box_r2(cfg, "box ES-MDA (R2)", N_WORKERS), U0, d_obs, R_noise)
seconds_r2_here = time.perf_counter() - start
X_r2 = result_r2.X_history[-1]
Y_r2_final = notebook05.box_r2(cfg, "final R2 ensemble through R2", N_WORKERS)(X_r2)      # the posterior's own R2 runs
chi2_r2 = [chi2_per_m(Y, d_obs) for Y in result_r2.Y_history] + [chi2_per_m(Y_r2_final, d_obs)]
print(f"\nalpha_i: {result_r2.alphas};  {notebook05.N_E * (notebook05.N_ITER + 1)} R2 runs, read from the cache in {seconds_r2_here:.0f} s")
print("chi2/m: prior, then after each update:", np.round(chi2_r2, 2))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
for j in range(notebook05.N_E):
    ax.plot(*plots.box_outline(U0[:, j]), color="0.75", lw=0.5, label="prior" if j == 0 else None)
for j in range(notebook05.N_E):
    ax.plot(*plots.box_outline(X_r2[:, j]), color="C0", lw=0.6, alpha=0.6, label="posterior (R2)" if j == 0 else None)
ax.plot(*plots.box_outline(u_true), "k", lw=2, label="truth")
ax.plot(on_line, np.zeros_like(on_line), "kv", ms=3)
ax.set(xlim=(0, 200), ylim=(-36, 1), xlabel="x (m)", ylabel="z (m)", title="Box with R2: 40 prior and 40 posterior boxes")
ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
ax.plot(range(len(chi2_r2)), chi2_r2, "o-")
ax.axhline(1, color="k", ls="--", label="noise level")
ax.set(xlabel="update (0 = prior)", ylabel="chi2/m of the mean prediction", title="Misfit of the ensemble after each update", xticks=range(len(chi2_r2)))
ax.legend()
plt.tight_layout()
""")

code(r"""
prior_q, posterior_q, truth_q = box_quantities(U0), box_quantities(X_r2), box_quantities(u_true[:, None])
fig, axes = plt.subplots(1, 5, figsize=(15, 2.8))
for ax, name in zip(axes, prior_q):
    bins = np.linspace(min(prior_q[name].min(), posterior_q[name].min()), max(prior_q[name].max(), posterior_q[name].max()), 25)
    ax.hist(prior_q[name], bins, color="0.75", label="prior")
    ax.hist(posterior_q[name], bins, color="C0", alpha=0.7, label="posterior (R2)")
    ax.axvline(truth_q[name][0], color="k", lw=2, label="truth")
    ax.set(xlabel=name)
axes[0].set_ylabel("members")
axes[0].legend(fontsize=7)
plt.tight_layout()
for name in posterior_q:
    print(f"{name:<20} truth {truth_q[name][0]:7.2f}   posterior {posterior_q[name].mean():7.2f} ± {posterior_q[name].std():5.2f}   "
          f"truth in the 5-95 % band: {in_band(posterior_q[name], truth_q[name][0])}")
""")

md(r"""
**What to notice.**
- **This box is a weak target.** The prior's misfit is only $\chi^2/m = 1.5$: the box's top is 7 m down and it is only 6.5 times the background (650 Ω·m), so the prior mean already predicts the data to within about $0.7\sigma$ RMS. The information is in the 1034 data together.
  ES-MDA brings the misfit to the noise level (0.99 for the final ensemble's own R2 runs) and places the posterior boxes at the right $x$ (149.9 ± 1.9 m against 151.6 m).
- **But this posterior is overconfident.** For 4 of the 5 quantities the truth lies outside the 5-95 % band. The posterior box is smaller (10.7 × 8.0 m against 12.9 × 9.1 m) and much more resistive ($\log_{10}\rho$ = 3.61 against 2.81, about 4000 against 650 Ω·m).
  That is the trade-off of a resistive body, a smaller, more resistive box looking much like a larger, less resistive one, and the data cannot separate them: the posterior predicts the data as well as the truth does ($\chi^2/m$ 0.99 for both).
  An honest posterior would spread along that trade-off; this 40-member ensemble has collapsed onto one part of it. §4 tests that cheaply with the surrogate: with the same $\mathbf{R}$ (noise only), a 200-member ensemble is far wider ($x$ ± 13 m against ± 2 m).
- The last point of the misfit plot is the final ensemble run through R2: 40 more runs, about 34 minutes of R2, made when the cache was filled.
""")

# =====================================================================================  section 4
md(r"""
## 4. Box with the surrogate, and its error in $\mathbf{R}$

The same data, with DNN_Tuned as the forward model: 160 predictions take seconds instead of hours. Notebook 04 (§7b) showed the rule: **a forward model's error must be small compared with the noise in $\mathbf{R}$, or be added to $\mathbf{R}$**; otherwise the posterior is tight and wrong.
So first measure the error, on the 750 held-out test samples (inputs from the training distribution, which is also our prior): its **bias** (mean error) and its **covariance** $\mathbf{C}$.
""")

code(r"""
bias = errors.mean(axis=0)
error_std = np.sqrt(np.diag(C))
eigenvalues = np.linalg.eigvalsh(C)[::-1]
print(f"surrogate error on the test set: RMS {np.sqrt(np.mean(errors ** 2)):.4f} ln(ohm.m); noise sigma {NOISE_SIGMA}")
print(f"bias:      RMS {np.sqrt(np.mean(bias ** 2)):.4f}, largest {np.abs(bias).max():.4f}  ->  "
      f"{np.sqrt(np.mean(bias ** 2)) / NOISE_SIGMA:.0%} (largest {np.abs(bias).max() / NOISE_SIGMA:.0%}) of sigma")
print(f"error std: mean {error_std.mean():.4f}, largest {error_std.max():.4f}  ->  the variance in R grows by "
      f"{np.mean(error_std ** 2) / NOISE_SIGMA ** 2:.0%} on average")
print(f"C: rank {np.sum(eigenvalues > 1e-12 * eigenvalues[0])} of {m} (it comes from 750 samples), so C alone is singular; "
      f"R = sigma^2 I + C is not")
print(f"the 10 largest of C's {m} eigenvalues hold {eigenvalues[:10].sum() / eigenvalues.sum():.0%} of its variance: the error is smooth and correlated across cells")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, (title, values) in zip(axes, [("bias (mean error)", bias), ("error standard deviation", error_std)]):
    shown = ax.imshow(plots.pseudosection_grid(values, mask), cmap="RdBu_r" if "bias" in title else "viridis", aspect="auto",
                      vmin=-NOISE_SIGMA if "bias" in title else 0, vmax=NOISE_SIGMA)
    fig.colorbar(shown, ax=ax, label="ln(ohm.m); colour limit = noise sigma")
    ax.set(title=f"Surrogate {title}", xlabel="pseudosection column (folded grid)", ylabel="pseudo-depth level")
    ax.grid(False)
plt.tight_layout()
""")

md(r"""
**What to notice.** Shown against the noise level (the colour limits are $\pm\sigma$), the bias is small: a few percent of $\sigma$, so no bias correction is needed (in notebook 04 the stand-in's error was 10-60 times the noise; here it is a fraction of it).
The error's spread is larger, a quarter of $\sigma$ or so, and it is **correlated**: a few smooth patterns hold most of it. That matters more than its size suggests. Independent noise on 1034 data averages out when five parameters are fitted;
an error pattern shared by neighbouring cells does not, and can pull the parameters by more than the posterior's spread. Whether it does is tested next, with and without $\mathbf{C}$ in $\mathbf{R}$.
""")

code(r"""
start = time.perf_counter()
result_surrogate = notebook05.run_box_esmda(surrogate_model, U0, d_obs, R_noise + C)    # with the model-error term
seconds_surrogate = time.perf_counter() - start
result_noise_only = notebook05.run_box_esmda(surrogate_model, U0, d_obs, R_noise)       # without it
X_surrogate, X_noise_only = result_surrogate.X_history[-1], result_noise_only.X_history[-1]

U0_large = np.random.default_rng(SEED + 5).uniform(size=(5, BOX_N_E_LARGE))           # a larger prior ensemble


def run_large(R):
    '''AI GENERATED FUNCTION - The box ES-MDA with the surrogate and BOX_N_E_LARGE members; returns the final ensemble.'''
    result = run_esmda(surrogate_model, U0_large, d_obs, R, n_iter=notebook05.N_ITER,
                       transform=box.box_transform(), rng=np.random.default_rng(SEED + 6))
    return result.X_history[-1]


X_large = run_large(R_noise + C)
X_large_noise_only = run_large(R_noise)

# The surrogate's posterior (with C), re-run through R2: 40 runs, cached by 05b
Y_check = notebook05.box_r2(cfg, "final surrogate ensemble through R2", N_WORKERS)(X_surrogate)
print(f"surrogate ES-MDA (160 predictions): {seconds_surrogate:.0f} s")
print(f"posterior with C, re-run with R2: chi2/m = {chi2_per_m(Y_check, d_obs):.2f}; the surrogate's own prediction gave "
      f"{chi2_per_m(surrogate_model(X_surrogate), d_obs):.2f}")
""")

code(r"""
runs = {"R2 (noise only)": X_r2, "surrogate, R = noise + C": X_surrogate, "surrogate, R = noise only": X_noise_only,
        f"surrogate, R = noise + C, N_e = {BOX_N_E_LARGE}": X_large,
        f"surrogate, R = noise only, N_e = {BOX_N_E_LARGE}": X_large_noise_only}
quantities_of = {label: box_quantities(X) for label, X in runs.items()}
fig, axes = plt.subplots(1, 5, figsize=(15, 2.9))
for ax, name in zip(axes, truth_q):
    values = np.concatenate([q[name] for q in quantities_of.values()])
    bins = np.linspace(values.min(), values.max(), 25)
    for k, (label, q) in enumerate(quantities_of.items()):
        ax.hist(q[name], bins, density=True, histtype="step", lw=1.5, color=f"C{k}", label=label)
    ax.axvline(truth_q[name][0], color="k", lw=2, label="truth")
    ax.set(xlabel=name)
axes[0].set_ylabel("density")
axes[0].legend(fontsize=7)
fig.suptitle("Posterior marginals: R2 against the surrogate, with and without its error in R, with 40 and 200 members")
plt.tight_layout()

print(f"{'':<40}" + "".join(f"{name:>20}" for name in truth_q) + "   truth in band")
for label, q in quantities_of.items():
    inside = sum(in_band(q[name], truth_q[name][0]) for name in truth_q)
    print(f"{label:<40}" + "".join(f"{q[name].mean():12.2f} ± {q[name].std():5.2f}" for name in truth_q) + f"   {inside} of 5")
print(f"{'truth':<40}" + "".join(f"{truth_q[name][0]:20.2f}" for name in truth_q))
""")

md(r"""
**What to notice.**
- **Speed.** The surrogate inversion takes seconds; the R2 inversion took over two and a half hours of R2 (§7 lists the times recorded when the cache was filled).
- **The surrogate's posterior passes the R2 check.** Re-run through R2, the 40 final members of the run with $\mathbf{C}$ fit the data at $\chi^2/m \approx 1.07$, as the surrogate predicted (1.10). This is the check to make whenever a surrogate does the inversion: run the final members, or a handful of them, through the real solver.
- **$\mathbf{C}$ matters more than its size.** Adding it raised the variance in $\mathbf{R}$ by only 7 % on average, yet it widened the posterior several-fold in $x$ (± 12 m against ± 4 m without it), and the truth falls in 5 of 5 bands, against 3 of 5 without it.
  A correlated error does not average out over 1034 data; telling ES-MDA about it stops it from treating the surrogate's error patterns as information. (Its smaller parameter error in §7 is partly luck: one seed.)
- **Forty members are too few here.** Compare like with like: the R2 run uses $\mathbf{R}$ = noise only, so its surrogate counterpart is the run with noise only. At 40 members that run is narrow ($x$ ± 3.9 m, truth in 3 of 5 bands), like R2 ($x$ ± 1.9 m, 1 of 5). With the same $\mathbf{R}$ and 200 members, which cost seconds with the surrogate, the spread is three times wider ($x$ ± 12.9 m) and the truth is in 5 of 5 bands.
  Adding $\mathbf{C}$ at 200 members widens it further ($x$ ± 22 m, 4 of 5): ensemble size and $\mathbf{C}$ each widen the posterior, and the like-for-like pair separates the two.
  The one it misses is the resistivity, which **every** run puts above the truth ($\log_{10}\rho$ = 3.1-3.6 against 2.81): with this noise draw the data seem to favour a smaller, more resistive box, so that is a property of the data, not of a forward model.
  The 200-member runs' misfits (1.10 with noise only, 1.24 with $\mathbf{C}$, predicted by the surrogate) also show that four iterations have not quite converged for them.
  So the narrow R2 posterior of §3 is most likely an ensemble-size effect (one seed each, so not proof), not a property of R2. With a surrogate you can afford the larger ensemble; with R2, 200 members × 4 iterations would cost about 12 hours on this laptop.
- The surrogate inversion is only legitimate because every member is a box inside the training ranges (§2): the transform guarantees it.
""")

# =====================================================================================  section 5
md(r"""
## 5. Lens with R2 (50 m survey)

A clay lens: a superellipse $|x'/(L/2)|^p + |z'/(T/2)|^p \le 1$ in a uniform background, with 8 parameters: centre $x_c$, $z_c$, length $L$, thickness $T$, roundness $p$ (2 = ellipse, large = rectangle), dip, and $\log_{10}\rho$ of the lens and the background.
The box is a special case (very large $p$, no dip, background fixed at 100 Ω·m). No surrogate was trained on lenses (§2.4 showed what happens), so the forward model is R2, on the smaller survey: 50 m line, 22 electrodes on it every 2 m from 0 to 42 m, two remotes,
0.5 m cells, 12.5 m deep, pole-pole, 231 measurements. Each R2 run takes 1-2 s. The prior is uniform within the bounds of `lens.LensPrior` (printed below); any part of a lens above $z = 0$ is cut off by the surface (an outcrop).
As for the box, no localisation: the parameters have no position.
""")

code(r"""
lens_prior = lens.LensPrior()
small_r2, lens_truth_forward = notebook05.small_survey_r2(lens.render_forward_model, "lens", "lens truth (50 m survey)", N_WORKERS)
d_lens_true = lens_truth_forward(LENS_TRUTH[:, None])[:, 0]
d_lens = d_lens_true + np.random.default_rng(SEED).normal(0.0, NOISE_SIGMA, len(d_lens_true))
R_small = NOISE_SIGMA ** 2 * np.eye(len(d_lens))
print(f"{len(d_lens)} data; prior bounds and truth:")
for name, (low, high), true_value in zip(lens.PARAMETER_NAMES, lens_prior.bounds(), LENS_TRUTH):
    print(f"  {name:<16} [{low:6.1f}, {high:6.1f}]   truth {true_value:6.1f}")

L0 = lens_prior.sample(LENS_N_E, np.random.default_rng(SEED + 1))
_, lens_forward = notebook05.small_survey_r2(lens.render_forward_model, "lens", "lens ES-MDA (50 m survey)", N_WORKERS)
start = time.perf_counter()
result_lens = run_esmda(lens_forward, L0, d_lens, R_small, n_iter=LENS_N_ITER, transform=lens_prior.transform(),
                        rng=np.random.default_rng(SEED + 2))
L_post = result_lens.X_history[-1]
_, lens_check = notebook05.small_survey_r2(lens.render_forward_model, "lens", "lens final ensemble (50 m survey)", N_WORKERS)
Y_lens_final = lens_check(L_post)
seconds_lens_here = time.perf_counter() - start
chi2_lens = [chi2_per_m(Y, d_lens) for Y in result_lens.Y_history] + [chi2_per_m(Y_lens_final, d_lens)]
print(f"\n{LENS_N_E * (LENS_N_ITER + 1)} R2 runs (including the final ensemble), {seconds_lens_here:.0f} s in this run")
print("chi2/m: prior, then after each update:", np.round(chi2_lens, 2))
""")

code(r"""
small_electrodes = small_r2.electrode_x[(small_r2.electrode_x >= 0) & (small_r2.electrode_x <= 50)]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.8, 1, 1]})
ax = axes[0]
for j in range(LENS_N_E):
    ax.plot(*plots.lens_outline(L0[:, j]), color="0.8", lw=0.5, label="prior" if j == 0 else None)
for j in range(LENS_N_E):
    ax.plot(*plots.lens_outline(L_post[:, j]), color="C0", lw=0.6, alpha=0.6, label="posterior" if j == 0 else None)
ax.plot(*plots.lens_outline(LENS_TRUTH), "k", lw=2, label="truth")
ax.plot(small_electrodes, np.zeros_like(small_electrodes), "kv", ms=4)
ax.set(xlim=(0, 50), ylim=(-12.5, 0), xlabel="x (m)", ylabel="z (m)", title="Lens outlines")
ax.legend(fontsize=8, loc="lower right")
pairs = [("length", "dip_deg", "length (m)", "dip (degrees)"), ("thickness", "log10_rho_lens", "thickness (m)", "log10 rho of the lens (ohm.m)")]
for ax, (a, b, label_a, label_b) in zip(axes[1:], pairs):
    i, k = lens.PARAMETER_NAMES.index(a), lens.PARAMETER_NAMES.index(b)
    ax.plot(L0[i], L0[k], ".", color="0.7", label="prior")
    ax.plot(L_post[i], L_post[k], "o", color="C0", ms=4, label="posterior")
    ax.plot(LENS_TRUTH[i], LENS_TRUTH[k], "k*", ms=14, label="truth")
    ax.set(xlabel=label_a, ylabel=label_b, title=f"r = {np.corrcoef(L_post[i], L_post[k])[0, 1]:+.2f} in the posterior")
axes[1].legend(fontsize=8)
plt.tight_layout()

print(f"{'':<16}{'truth':>8}{'posterior':>18}   in 5-95 % band")
for i, name in enumerate(lens.PARAMETER_NAMES):
    print(f"{name:<16}{LENS_TRUTH[i]:8.2f}{L_post[i].mean():10.2f} ± {L_post[i].std():5.2f}   {in_band(L_post[i], LENS_TRUTH[i])}")
""")

md(r"""
**What to notice.**
- The lens case works well: the misfit falls from 56 to 0.86, which is the noise level. With $m = 231$ data, $\chi^2/m$ of a correct fit scatters by about $\pm\sqrt{2/m} \approx \pm 0.09$ around 1, so 0.86 (1.5 of those below 1) is no evidence of over-fitting. The posterior outlines hug the true one, and all eight true values lie inside their 5-95 % bands (one seed). The data are 231 measurements over a shallow, strongly conductive body, a much stronger signal than the deep box of §3.
- Position is pinned down best ($x_c$ ± 0.2 m, $z_c$ ± 0.2 m); the background resistivity too, because every measurement sees it. Shape is weakest: roundness comes out at 3.0 ± 0.6 against a true 4 (still inside its band, but at its edge).
- **Trade-offs.** Thickness and lens resistivity are strongly correlated in the posterior ($r = +0.90$): a thinner, more conductive lens carries about the same current as a thicker, less conductive one (what matters is roughly thickness / $\rho$). That is the classic non-uniqueness of a conductive layer. Length and dip, by contrast, are almost uncorrelated here ($r = -0.14$): the lens is shallow enough that its ends are well seen, so the trade-off between them that one might expect does not appear for this truth.
- An ensemble can only represent trade-offs as straight-line correlations, because ES-MDA's update is linear in the ensemble. If the posterior were **multimodal** (two separate positions fitting equally well), the ensemble mean would lie between the modes, where neither fits. The check is the one shown: plot posterior members against each other and look for clusters or curved bands. None appear here.
""")

# =====================================================================================  section 6
md(r"""
## 6. Pixel grid with R2, with and without localisation

Now the most flexible parameterisation: $\log_{10}\rho$ in each of 25 × 100 blocks of 0.5 m (they coincide with the mesh cells of the survey area; padding cells take the nearest block). $N_p = 2500$, far more than $N_e = 100$.
The prior is a Gaussian random field: mean $\log_{10}\rho = 2$ (100 Ω·m), standard deviation 0.4, exponential correlation with lengths 8 m horizontally and 2 m vertically. The data are **the same lens data as §5**: same survey, same truth, same noise.
So the only change is the prior, and it says "a smooth random field", not "one lens".

**Why localisation.** The update moves each block by its estimated correlation with each datum, $\mathbf{C}_{XY}$, computed from 100 members. A true correlation of zero is estimated as about $\pm 1/\sqrt{N_e} = \pm 0.1$ by chance (notebook 01),
and with 2500 blocks and 231 data there are half a million such chance correlations. They move blocks that the data cannot see and shrink their spread for no reason. Gaspari-Cohn localisation (Eq. 13) multiplies $\mathbf{C}_{XY}$ and $\mathbf{C}_{YY}$
by a weight that is 1 at distance 0 and 0 beyond $2b$, so only nearby block-datum pairs can interact. Three lengths are compared: $b$ = 6 m (the brief's value), 12 m and 24 m. A datum's position is its pseudosection point: the midpoint of electrodes A and N, at a pseudo-depth $0.35\,|x_A - x_N|$ (the median depth of investigation of a pole-pole pair).

Rory's 50 × 100 grid is the config value `PIXEL_NZ = 50`; on this 12.5 m deep mesh its 0.25 m blocks would be thinner than the 0.5 m cells, so half of them would contain no cell. Use it with a finer mesh.
""")

code(r"""
small_background = small_r2.background
grid = pixel.GridMap(PIXEL_NZ, PIXEL_NX, small_background["x"], small_background["z"], SMALL_SURVEY.length_m, -SMALL_SURVEY.depth_m)
model_name = f"pixel_{PIXEL_NZ}x{PIXEL_NX}"

block_xz = pixel.block_positions(grid)
truth_blocks = np.log10(lens.render(LENS_TRUTH, block_xz[:, 0], block_xz[:, 1]))     # the lens truth, block by block
X0_pixel = pixel.grf_prior(PIXEL_NZ, PIXEL_NX, grid.dx, grid.dz, N_e=PIXEL_N_E, rng=np.random.default_rng(SEED + 3), **GRF)
observation_xz = small_r2.observation_positions()
localisations = {"no localisation": None}
for b in LOCALISATION_LENGTHS:
    rho_xy, rho_yy = localisation_matrices(block_xz, observation_xz, b)
    localisations[f"localisation, b = {b:g} m"] = (rho_xy, rho_yy)
    print(f"b = {b:g} m keeps {np.mean(rho_xy > 0):.0%} of the block-datum pairs")
print(f"N_p = {X0_pixel.shape[0]}, N_e = {PIXEL_N_E}, m = {len(d_lens)}")


def pixel_r2(stage):
    '''AI GENERATED FUNCTION - The cached R2 forward model of the pixel grid; stage names its entry in the R2 time ledger.'''
    _, forward = notebook05.small_survey_r2(grid.render_forward_model, model_name, stage, N_WORKERS)
    return forward


pixel_results, pixel_final_Y, pixel_chi2 = {}, {}, {}
for label, rho in localisations.items():
    result = run_esmda(pixel_r2(f"pixel ES-MDA, {label}"), X0_pixel, d_lens, R_small, n_iter=PIXEL_N_ITER, rho=rho,
                       rng=np.random.default_rng(SEED + 4))
    Y_final = pixel_r2(f"pixel final ensemble, {label}")(result.X_history[-1])
    pixel_results[label] = result
    pixel_final_Y[label] = Y_final
    pixel_chi2[label] = [chi2_per_m(Y, d_lens) for Y in result.Y_history] + [chi2_per_m(Y_final, d_lens)]
    print(f"{label:<28} chi2/m: prior, then after each update: {np.round(pixel_chi2[label], 2)}")
print("(all runs start from the same prior ensemble, so its R2 runs are made once)")
""")

code(r"""
def block_image(values):
    '''AI GENERATED FUNCTION - Reshape (nz*nx,) block values into an image whose rows are depth.'''
    return np.reshape(values, (PIXEL_NZ, PIXEL_NX))


means = {"truth (the lens of section 5)": truth_blocks}
stds = {"prior standard deviation": X0_pixel.std(axis=1)}
for label, result in pixel_results.items():
    means[f"mean, {label}"] = result.X_history[-1].mean(axis=1)
    stds[f"std, {label}"] = result.X_history[-1].std(axis=1)

extent = [0, SMALL_SURVEY.length_m, SMALL_SURVEY.depth_m, 0]
n_columns = len(means)
fig, axes = plt.subplots(2, n_columns, figsize=(4.4 * n_columns, 5.0), sharex=True, sharey=True)
rows_to_draw = [(means, "viridis", (0.8, 2.6), "log10 rho (ohm.m)"), (stds, "magma", (0, 0.45), "std of log10 rho")]
for row, (panels, cmap, limits, colour_label) in enumerate(rows_to_draw):
    for ax, (title, values) in zip(axes[row], panels.items()):
        shown = ax.imshow(block_image(values), extent=extent, cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
        ax.plot(*plots.lens_outline(LENS_TRUTH), "w--", lw=1)
        ax.axvline(42, color="w", ls=":", lw=1)
        ax.set(title=title, xlabel="x (m)" if row == 1 else "")
        ax.grid(False)
    axes[row, 0].set_ylabel("z (m)")
    fig.colorbar(shown, ax=axes[row], label=colour_label, fraction=0.02)
""")

md(r"""
Three numbers per run: the error of the posterior mean over all blocks and over the window the data see best ($x \le 42$ m, top 6 m), and the mean spread beyond the last electrode, where only the prior speaks.
""")

code(r"""
sensitive = (block_xz[:, 0] <= 42) & (block_xz[:, 1] >= -6)          # blocks the data see best
beyond_electrodes = block_xz[:, 0] > 42                               # blocks the data cannot see
ensembles = {label: result.X_history[-1] for label, result in pixel_results.items()}
ensembles["prior"] = X0_pixel

print(f"{'':<28}{'final chi2/m':>14}{'RMSE, all blocks':>18}{'RMSE, x<=42 m, top 6 m':>24}{'std, x > 42 m':>16}")
for label, X in ensembles.items():
    error = X.mean(axis=1) - truth_blocks
    rmse_all = np.sqrt(np.mean(error ** 2))
    rmse_window = np.sqrt(np.mean(error[sensitive] ** 2))
    spread_beyond = X.std(axis=1)[beyond_electrodes].mean()
    misfit = f"{pixel_chi2[label][-1]:.2f}" if label in pixel_chi2 else "-"
    print(f"{label:<28}{misfit:>14}{rmse_all:18.3f}{rmse_window:24.3f}{spread_beyond:16.3f}")
""")

md(r"""
**What to notice.** (The white dotted line is the last electrode, $x = 42$ m; the dashed outline is the true lens.)
- Every posterior mean shows a **conductive body where the lens is**, but blurred: smoother, weaker and larger than the truth. That is the random-field prior speaking: it believes in smooth variations of about $\pm 0.4$ in $\log_{10}\rho$, and the lens is a sharp $-1$. Same data as §5, different prior, different answer.
- **Without localisation the ensemble collapses.** Its spread shrinks everywhere, to 0.17 even beyond the last electrode ($x > 42$ m) where the data see nothing, and its mean is speckled with structure the truth does not have: its error over all blocks (0.25) is *worse than the prior mean's* (0.23).
  The evidence of over-fitting is that collapse of the spread where there are no data, not the misfit: its $\chi^2/m = 0.81$ is about 2 of the $\pm 0.09$ scatter below 1 (as for the lens of §5, 0.86), suggestive at most. This is the chance-correlation problem of $N_p \gg N_e$.
- **With localisation the spread stays nearer the prior's where the data cannot see** (beyond $x = 42$ m: 0.36 with $b$ = 6 m, 0.32 with 12 m, 0.27 with 24 m; prior 0.40).
- **But $b = 6$ m does not fit the data** ($\chi^2/m = 11$ after four updates). A pole-pole measurement is sensitive over the whole span between its two electrodes, up to 42 m, while $2b = 12$ m cuts every block-datum pair further apart than that (it keeps 42 % of the pairs).
  Its error over all blocks is the lowest (0.15), but that mostly rewards staying near the prior mean, which is already close to the truth almost everywhere outside the lens. In the window the data see best ($x \le 42$ m, top 6 m) all three localised runs are alike (0.22-0.23) and better than no localisation (0.27) and the prior (0.37).
- **Widening $b$ trades fit against spread.** $b$ = 12 m (81 % of pairs kept) reaches $\chi^2/m$ = 3.0; $b$ = 24 m reaches 1.16, close to the noise level, while still keeping more spread beyond the electrodes than no localisation (0.27 against 0.17).
  On this 50 m survey $2b = 48$ m exceeds every block-datum distance, so $b$ = 24 m keeps every pair and only tapers the distant ones; that taper alone is enough to slow the collapse. So the choice of $b$ is a trade: too small and the data cannot be fitted, none at all and the spread collapses. Check both the misfit and the spread where there are no data.
""")

# =====================================================================================  section 7
md(r"""
## 7. Summary, and carrying this over to ML_for_ERT_R2

The table collects the runs. **Parameter error** is measured in each parameterisation's own units: for the box and the lens, the RMS over the parameters of |posterior mean − truth| divided by the width of the prior range (so 0.1 = a tenth of the range); for the pixel grid, the RMSE of the posterior-mean $\log_{10}\rho$ over all blocks (the prior mean scores 0.23 on it, so it mostly measures the lens region).
**R2 time** is the R2 time recorded in the ledger (`.cache/ert/notebook05/r2_time_ledger.json`) when the runs were made, which is what a run without a cache costs on this laptop (the three pixel runs share their prior ensemble, whose R2 runs are counted in the first only). The surrogate times are measured in this run.
""")

code(r"""
ledger = json.loads(notebook05.LEDGER.read_text())


def r2_minutes(*stages):
    '''AI GENERATED FUNCTION - R2 time recorded in the ledger for the given stages, in minutes.'''
    return sum(ledger[stage]["seconds"] for stage in stages if stage in ledger) / 60


def unit_error(X, truth, low, high):
    '''AI GENERATED FUNCTION - RMS over the parameters of |posterior mean - truth| / (high - low).'''
    return float(np.sqrt(np.mean(((X.mean(axis=1) - truth) / (high - low)) ** 2)))


lens_low, lens_high = lens_prior.bounds().T
n_box = notebook05.N_E * notebook05.N_ITER
surrogate_chi2 = {"noise only": chi2_per_m(surrogate_model(X_noise_only), d_obs),
                  "large": chi2_per_m(surrogate_model(X_large), d_obs),
                  "large, noise only": chi2_per_m(surrogate_model(X_large_noise_only), d_obs)}
box_r2_minutes = r2_minutes("box ES-MDA (R2)", "final R2 ensemble through R2")
check_minutes = r2_minutes("final surrogate ensemble through R2")
lens_minutes = r2_minutes("lens truth (50 m survey)", "lens ES-MDA (50 m survey)", "lens final ensemble (50 m survey)")

rows = [
    ("box, R2", f"{n_box} + 40 R2", f"{box_r2_minutes:.0f} min R2", unit_error(X_r2, u_true, 0, 1), f"{chi2_r2[-1]:.2f}"),
    ("box, surrogate, R = noise + C", f"{n_box} surrogate + 40 R2", f"{seconds_surrogate:.0f} s + {check_minutes:.0f} min R2 check",
     unit_error(X_surrogate, u_true, 0, 1), f"{chi2_per_m(Y_check, d_obs):.2f} (R2 check)"),
    ("box, surrogate, R = noise only", f"{n_box} surrogate", "seconds", unit_error(X_noise_only, u_true, 0, 1),
     f"{surrogate_chi2['noise only']:.2f} (surrogate)"),
    (f"box, surrogate, noise + C, N_e = {BOX_N_E_LARGE}", f"{5 * n_box} surrogate", "seconds", unit_error(X_large, u_true, 0, 1),
     f"{surrogate_chi2['large']:.2f} (surrogate)"),
    (f"box, surrogate, noise only, N_e = {BOX_N_E_LARGE}", f"{5 * n_box} surrogate", "seconds", unit_error(X_large_noise_only, u_true, 0, 1),
     f"{surrogate_chi2['large, noise only']:.2f} (surrogate)"),
    ("lens, R2 (50 m survey)", f"{LENS_N_E * LENS_N_ITER} + {LENS_N_E} R2", f"{lens_minutes:.1f} min R2",
     unit_error(L_post, LENS_TRUTH, lens_low, lens_high), f"{chi2_lens[-1]:.2f}"),
]
for label, result in pixel_results.items():
    stages = [f"pixel ES-MDA, {label}", f"pixel final ensemble, {label}"]
    new_runs = sum(ledger[stage]["runs"] for stage in stages if stage in ledger)
    error = float(np.sqrt(np.mean((result.X_history[-1].mean(axis=1) - truth_blocks) ** 2)))
    rows.append((f"pixel, R2, {label}", f"{PIXEL_N_E * PIXEL_N_ITER} + {PIXEL_N_E} R2",
                 f"{r2_minutes(*stages):.1f} min R2 ({new_runs} new runs)", error, f"{pixel_chi2[label][-1]:.2f}"))

print(f"{'method':<44}{'forward runs':<30}{'time':<38}{'parameter error':>16}   final chi2/m")
for label, runs_text, time_text, error, chi2_text in rows:
    print(f"{label:<44}{runs_text:<30}{time_text:<38}{error:>16.3f}   {chi2_text}")
print("(parameter error: box and lens in fractions of the prior range, pixel in log10 ohm.m over all blocks;")
print(" the pixel runs after the first reuse its cached R2 runs of the shared prior ensemble, hence fewer new runs)")
print("\nR2 time ledger (all stages, as recorded when the runs were made):")
for stage, entry in ledger.items():
    print(f"  {stage:<42}{entry['runs']:>5} runs {entry['seconds'] / 60:8.1f} min")
""")

md(r"""
**What to notice.** The lens inversion is the clean success: few parameters, a strong signal, the data fitted to the noise level and every true value inside its band. The box case's truth is a weak target, and its 40-member posteriors are narrower than they should be (§3, §4).
The pixel inversion gives a blurred picture whose quality depends on the localisation. The parameter errors are not comparable across rows (different parameterisations, different units), but the misfits are: all are of the final ensembles, run through R2 unless marked (surrogate).
The surrogate gives nearly the R2 answer at a tiny fraction of the cost, on the box only, and allows ensembles that R2 cannot afford. R2 on the 200 m survey is the expensive part of everything here: about 1 minute per run alone, 224 s for four at once on this laptop.

### Carrying this over to ML_for_ERT_R2

What to change for your own survey or model, in the order you will meet it:
1. **Survey and mesh.** Write the survey as a `run12_config.Survey` and, if a surrogate is involved, read every setting from its training run (as `run12_config.load` does) and check them against its sample table. If the training data were made with an older mesh layout, rebuild that exact layout (`mesh.make_mesh`, Run 10 columns and padding) and **repeat check 2 of §1** (R2 reproduces stored targets to about $10^{-7}$) before anything else.
2. **One data vector, one chain.** Observed data, R2 predictions and surrogate predictions must go through the same processing (here: `ln`, gridding, fold, valid cells). Write the chain once and use it for all three.
3. **Prior = training distribution** whenever the surrogate is the forward model. Use the generator's own parameters ($\mathbf{u}$ here) and a bounded transform so that no member ever leaves the training ranges. A wider prior needs R2 or a retrained surrogate.
4. **Surrogate error.** Estimate its bias and covariance on held-out test samples, compare them with the noise, and add the covariance to $\mathbf{R}$ (never use it alone: it is singular). Re-run a few final members through R2.
5. **Noise.** Replace the 3 % assumption with the real data errors (for example from reciprocal measurements). If they are correlated, $\mathbf{R}$ is not diagonal.
6. **Cost.** R2 time per run × $N_e$ × ($N$ + 1). Cache every run (`cache.cached_forward`), run members in parallel (`n_workers`), and put long batches in a script that can run on HEX.
7. **Ensemble size.** Few parameters do not mean few members: a weakly constrained, nonlinear problem can collapse a 40-member ensemble (§3-§4). With the same $\mathbf{R}$, going from 40 to 200 members widened the surrogate posterior three-fold. Repeat a run with a larger ensemble or another seed (cheap with a surrogate) before trusting a posterior spread, and change one thing at a time.
8. **Pixel grids** need localisation; set $b$ from the span over which a datum is sensitive (for pole-pole, up to the A-N distance; here $b$ = 24 m, not 6 m), then check that the misfit reaches the noise level and that the spread outside the data coverage stays near the prior's (§6).
9. **Diagnostics after every run:** final $\chi^2/m$ against 1, normalised residual maps (structure means a wrong prior or forward model), posterior members against each other (trade-offs, multimodality), and the R2 re-run of a surrogate posterior.
""")

code(r"""
minutes = (time.perf_counter() - NOTEBOOK_START) / 60
print(f"Notebook 05 ran in {minutes:.1f} min (box-case R2 runs read from the cache"
      f"{'' if notebook05.cache_is_filled() else ', which this run filled'}).")
""")

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "esmda-learn", "language": "python", "name": "esmda-learn"},
               "language_info": {"name": "python"}}
nbformat.write(nb, REPO / "notebooks" / "05_ERT_ESMDA_Pixel_and_Lens.ipynb")
print(f"{len(cells)} cells written")

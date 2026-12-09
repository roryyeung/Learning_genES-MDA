# ES-MDA Learning Notebooks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Five teaching notebooks, plus a small tested library, that take a geophysicist from no Kalman background to running ES-MDA on ERT data, with R2 as a separate program or a TF surrogate as the forward model.

**Architecture:** `src/esmda_lib.py` holds the ES-MDA update, the transforms and localisation, and two forward-model adapters. The update and the adapters don't know which problem they're solving. Stand-in physics models for the three paper cases live in `src/paper_models/`. The ERT parameterisations, the R2 runner and the surrogate adapter live in `src/ert/`. Notebooks import these modules and contain the teaching. The ES-MDA loop sees only `forward(X) -> Y`.

**Tech Stack:** Python 3.12, numpy, scipy, matplotlib, pandas, TensorFlow 2.21 / Keras 3.15 (CPU), flopy (optional cells), pytest, nbclient (to execute notebooks), conda env `esmda-learn`.

**Spec:** `docs/superpowers/specs/2026-12-09-esmda-learning-notebooks-design.md`

## Global Constraints

- Conda env `esmda-learn` from `environment.yml`; Jupyter kernel name `esmda-learn`. Laptop CPU only, no GPU.
- Matrix convention: the ensemble `X` has shape `(N_p, N_e)` (one column per member); predictions `Y` have shape `(m, N_e)`. This matches genES-MDA and the paper.
- Every function Claude writes has a docstring starting `AI GENERATED FUNCTION - `. Every test Claude writes has `# AI-generated test function.` on the line above it.
- Notebooks: no absolute paths. One config cell near the top. The first Markdown cell states objective, inputs, assumptions and expected outputs. Figures have axis labels with units. Seeds are fixed. Each notebook must run start to finish with "Run All" on the laptop.
- The path to ML_for_ERT_R2 is `os.environ.get("ERT_R2_REPO", "../../../260804_ML_for_ERT_R2")`, resolved relative to `notebooks/`. Nothing is copied out of its `data/` folder: the model, the normalisation file and the test arrays are read in place, and large arrays use `mmap_mode="r"`.
- R2 runs succeed only if `run_r2` passes: R2.out says "ended normally" and the row count is right. A failed member raises; it is never dropped silently.
- Paper numbers are quoted only from the PDF (`1-s2.0-S0098300422001601-main.pdf`), with their table or figure number. Where the paper and the repo files disagree, the repo values are used and the paper value is noted.
- Do not modify genES-MDA's own files (`genESMDA/`, `Examples/`). Read them only.
- Work on branch `esmda-learning-notebooks`, not `main`.
- **Readability and simplicity come first (Rory, 2026-12-09).** These are teaching notebooks for a reader new to Kalman methods. Where possible:
  - prefer the plainest correct code;
  - keep cells short, doing one idea per cell;
  - use descriptive variable names that match the paper's symbols (X, Y, C_XY, alpha), with a symbol table;
  - no clever one-liners, no unnecessary abstraction, no premature optimisation;
  - Markdown explains why before each code cell;
  - push plumbing (file I/O, adapters, caching) into `src/` modules, so each notebook shows the method, not the machinery;
  - in `src/`, prefer simple functions over class hierarchies, and use a class only where state is needed (the adapters).

  Reviewers should reject code that is correct but hard to follow.

## Review Focus

1. **A member's parameters leave the surrogate's training domain mid-run.** The expected behaviour is that it cannot happen: the box-case transform keeps every member inside the generator's ranges. Task 7 tests extreme latent values (±50).
2. **Two R2 members run at the same time and overwrite each other's files.** Each member gets its own directory. Task 2 tests parallel runs whose outputs depend on the member index.
3. **The surrogate data vector and the R2 data vector don't line up cell for cell.** The expected behaviour is that both come from the same `data_vector_from_*` code path. Task 7 tests R2 against the stored Run 10 test sample.
4. **Run on an old version of the run, the notebook silently uses stale cached R2 results.** The cache key includes a hash of the parameter vector and the survey settings. Task 8 tests that a changed parameter misses the cache.
5. **N_e is larger than m, or R is singular.** The update must still solve. It uses `np.linalg.solve` on `C_YY + alpha R`, or SVD-truncated inversion when R is singular. Task 1 tests R = 0 with N_e < m.

---

### Task 0: Branch, commit the design, plan and set-up (Rory asked for this commit before any build work)

**Files:** existing `environment.yml`, `src/R2_library/`, `src/__init__.py`, `solver_binaries/R2/`, `tests/`, `pytest.ini`, `docs/superpowers/`

- [ ] **Step 1:** Add `nbformat`, `nbclient` and `matplotlib-inline` to `environment.yml`, then run `conda env update -n esmda-learn -f environment.yml`.
- [ ] **Step 2:** Run `~/anaconda3/envs/esmda-learn/bin/python -m pytest -q`. Expected: `91 passed, 1 xfailed`.
- [ ] **Step 3:** Create the branch and commit.

```bash
git checkout -b esmda-learning-notebooks
git add environment.yml pytest.ini src tests solver_binaries docs
git commit -m "Set up ES-MDA learning project: env, copied R2 library, design and plan"
```

---

### Task 1: ES-MDA core (`src/esmda_lib.py`, part 1)

**Files:**
- Create: `src/esmda_lib.py`
- Test: `tests/test_esmda_core.py`

**Interfaces (produces):**
- `alpha_schedule(n_iter: int, alpha_geo: float = 1.0) -> np.ndarray`: shape `(n_iter,)`, with `sum(1/alpha) == 1`. Uses genES-MDA's ordering (`ES_MDA.py` lines 72-77), so the largest alpha comes first when `alpha_geo > 1`.
- `gaspari_cohn(d: np.ndarray, b: float) -> np.ndarray`: Eq. 13, vectorised.
- `localisation_matrices(pos_par: (N_p,k), pos_obs: (m,k), b: float) -> (rho_xy (N_p,m), rho_yy (m,m))`: NaN coordinates give rho = 1, as in genES-MDA.
- Transforms are classes with `.forward(x)` and `.backward(z)`: `Identity`, `Log`, `LogitBounded(lo, hi)` (Eqs. 18-19), `SqrtBounded(lo, hi)` (Eqs. 20-21), and `PerRow(list_of_transforms)`.
- `esmda_update(X, Y, d_obs, R, alpha, eps, rho_xy=None, rho_yy=None) -> X_new`: Eq. 5 plus Eqs. 9-10. `X`, `Y` and `eps` are in the ensemble shapes above, `d_obs` has shape `(m,)` and `R` has shape `(m, m)`.
- `run_esmda(forward, X0, d_obs, R, n_iter, alpha_geo=1.0, transform=Identity(), rho=None, inflation=1.0, relaxation=0.0, eps=None, rng=None, callback=None) -> EsmdaResult`.
  - The order within each iteration is the same as genES-MDA (`ES_MDA.py` lines 85-125): forward → transform → update → relax (Eq. 8) → back-transform → inflate (Eq. 14).
  - `eps` is drawn once as `N(0, R)` of shape `(m, N_e)` if not given, and reused every iteration with a `sqrt(alpha_i)` factor, as genES-MDA does.
  - `EsmdaResult` is a dataclass with fields `X_history` (list of `(N_p,N_e)`, length n_iter+1), `Y_history` (list of `(m,N_e)`, length n_iter), `alphas`, `metrics` (dict of lists).
- `rmse(a, b)`, `nse(sim, obs)` (Eq. 24, in percent), `aes(X)` (Eq. 23). Each returns a `float`.

- [ ] **Step 1: Write the failing tests**

```python
# AI-generated test function.
def test_alpha_schedule_sums_to_one_and_decreases():
    a = alpha_schedule(6, alpha_geo=3)
    assert np.isclose(np.sum(1 / a), 1.0)
    assert np.all(np.diff(a) < 0)            # genES-MDA order: largest first
    assert np.allclose(alpha_schedule(4), 4.0)

# AI-generated test function.
def test_gaspari_cohn_matches_genesmda():
    # values from genESMDA/Tools/Localization.py formula at d/b = 0, 0.5, 1, 1.5, 2, 3
    d = np.array([0, 0.5, 1, 1.5, 2, 3.0]); r = gaspari_cohn(d, 1.0)
    assert r[0] == 1.0 and r[-1] == 0.0 and r[-2] == 0.0
    assert np.isclose(r[2], 1/12 - 1/2 + 5/8 + 5/3 - 5 + 4 - 2/3)   # branch 2 at d=b (=0.2083)
    assert np.all(np.diff(r) <= 1e-12)

# AI-generated test function.
@pytest.mark.parametrize("n_iter", [1, 4])
def test_linear_gaussian_matches_exact_posterior(n_iter):
    # d = G m + e, prior N(m0, Cm), R = 0.1^2 I. N_e = 4000, seed 0.
    # exact: Cpost = (G^T R^-1 G + Cm^-1)^-1; mpost = Cpost (G^T R^-1 d + Cm^-1 m0)
    res = run_esmda(lambda X: G @ X, X0, d, R, n_iter=n_iter, rng=np.random.default_rng(0))
    Xf = res.X_history[-1]
    assert np.allclose(Xf.mean(1), mpost, atol=0.05)
    assert np.allclose(np.cov(Xf), Cpost, atol=0.05)

# AI-generated test function.
def test_update_matches_genesmda_formula():
    # Re-type ES_MDA.py lines 105-115 inline (Qxy, Qyy, Gain, Xnew) for a random 5x7 problem
    # and compare with esmda_update to 1e-12.

# AI-generated test function.
def test_transforms_round_trip_and_bounds():
    t = LogitBounded(2.0, 5.0); x = np.array([2.001, 3.5, 4.999])
    assert np.allclose(t.backward(t.forward(x)), x)
    assert np.all((t.backward(np.array([-50., 50.])) >= 2.0) & (t.backward(np.array([-50., 50.])) <= 5.0))

# AI-generated test function.
def test_update_solves_when_R_zero_and_ne_lt_m():
    # m=30 observations, N_e=10, R=0 -> no LinAlgError, finite output
```

- [ ] **Step 2:** Run `pytest tests/test_esmda_core.py -v`. Expected: FAIL (`ModuleNotFoundError: esmda_lib`).
- [ ] **Step 3:** Implement the interfaces above in `src/esmda_lib.py`. Use `np.linalg.solve`, and fall back to `np.linalg.pinv` with `rcond=1e-10` when `solve` raises `LinAlgError`. Compute the metrics each iteration as `rmse_obs` (mean prediction against `d_obs`) and `aes`.
- [ ] **Step 4:** Run `pytest tests/test_esmda_core.py -v`. Expected: all PASS.
- [ ] **Step 5:** `git commit -m "Add ES-MDA core: update, alpha schedule, localisation, transforms, metrics"`

---

### Task 2: Forward-model adapters (`src/esmda_lib.py`, part 2)

**Files:**
- Modify: `src/esmda_lib.py`
- Test: `tests/test_forward_adapters.py`

**Interfaces (produces):**
- `ExternalProgramModel(template_dir: Path, write_input: Callable[[Path, np.ndarray], None], cmd: list[str], read_output: Callable[[Path], np.ndarray], work_root: Path, n_workers: int = os.cpu_count(), cmd_prefix: list[str] | None = None, check: Callable[[Path, subprocess.CompletedProcess], None] | None = None, timeout_s: float | None = None)`.
  - Calling it with `X` of shape `(N_p, N_e)` returns `Y` of shape `(m, N_e)`.
  - Each member `j` uses `work_root/member_{j:04d}`, copied from `template_dir` on the first call and reused afterwards.
  - Members run in a `ThreadPoolExecutor`. Calls go through `subprocess.run(cmd_prefix + cmd, cwd=member_dir)`.
  - Any failed member raises `ForwardModelError`, which lists every failed member index and the tail of its stderr.
  - `cmd_prefix=["wine"]` is how Windows executables run on Linux.
- `BatchedModel(predict_fn: Callable[[np.ndarray], np.ndarray], to_input: Callable[[np.ndarray], np.ndarray], from_output: Callable[[np.ndarray], np.ndarray], batch_size: int = 256)`.
  - Calling it with `X` of shape `(N_p, N_e)` returns `Y` of shape `(m, N_e)`.
  - `to_input` maps `X.T` (shape `(N_e, N_p)`) to the model's input batch. `from_output` maps a model output batch to shape `(N_e, m)`.
- `class ForwardModelError(RuntimeError)`.

- [ ] **Step 1: Write the failing tests.** Use `tests/fixtures/fake_program.py`, a 5-line script that reads `in.txt` (a vector), sleeps 0.05 s, and writes `out.txt` containing `2*x + member-specific offset`, where the offset is read from the file name of its own cwd.

```python
# AI-generated test function.
def test_external_runs_in_parallel_without_clobbering(tmp_path): ...  # N_e=16, n_workers=8; Y[:, j] == 2*X[:, j] + j
# AI-generated test function.
def test_external_failure_lists_members(tmp_path): ...  # program exits 1 for j in {3, 7}; ForwardModelError message contains "3" and "7"
# AI-generated test function.
def test_external_cmd_prefix_is_prepended(tmp_path): ...  # cmd_prefix=[sys.executable], cmd=["fake_program.py"]
# AI-generated test function.
def test_batched_model_splits_batches_and_preserves_order(): ...  # N_e=10, batch_size=3, predict_fn counts calls == 4; Y == expected
```

- [ ] **Step 2:** Run `pytest tests/test_forward_adapters.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement both adapters.
- [ ] **Step 4:** Run `pytest tests/test_forward_adapters.py -v`. Expected: PASS.
- [ ] **Step 5:** `git commit -m "Add external-program and batched forward-model adapters"`

---

### Task 3: Notebook 01, Foundations

**Files:**
- Create: `notebooks/01_ESMDA_Foundations.ipynb`
- Create: `tests/test_notebooks.py` (shared by Tasks 3-6, 9)

**Interfaces (consumes):** everything in Task 1.

Content and order (spec §"01 Foundations"). Each section has theory in Markdown, with equations in LaTeX and paper equation numbers, then runnable code, a figure, and a 2-3 line "what to notice":

1. **Bayes for inversion.** Prior, likelihood and posterior. Side by side, show the Tikhonov objective `||d - Gm||²_R⁻¹ + ||m - m0||²_Cm⁻¹` and the Gaussian posterior: it is the same minimiser.
2. **Scalar Kalman update.** Prior N(10, 2²) and one observation of 12 ± 1. Plot the prior, likelihood and posterior. Write K = σ²_m / (σ²_m + σ²_d).
3. **Line fit (2 parameters, 20 observations).** Exact posterior compared with ES (`run_esmda`, n_iter=1) for N_e ∈ {10, 50, 500}. Show error ellipses, and explain why observations are perturbed (run ES with eps = 0 and the spread collapses).
4. **ES-MDA.** Eq. 1, and Eqs. 2-3 for alpha. On the line fit, ES and ES-MDA give the same posterior (because the problem is linear). Write ES-MDA's update and genES-MDA's `ES_MDA.py` lines 102-115 side by side.
5. **Nonlinear.** Theis drawdown s(t) = Q/(4πT) W(r²S/(4Tt)), with 2 parameters (log T, log S) and 15 noisy observations. Compute a grid posterior (200×200) as the truth. Compare ES (n=1) with ES-MDA (n=4, alpha_geo=1 and 3), showing ensembles on the posterior contours.
6. **Transforms.** The same Theis problem in physical (not log) space: count the members that go negative, then fix it with `Log`.
7. **Many parameters, small ensemble.** A 1D density profile (100 cells), with 40 gravity stations over it (linear kernel), N_e = 30.
   - Show the spurious correlation map, then compare four settings: no localisation; Gaspari-Cohn localisation with b = 15 cells; inflation 1.01; relaxation 0.3.
   - Plot the true profile against the posterior mean ± 2σ for each setting.
8. **Diagnostics.** Plot RMSE_obs, AES and normalised data misfit χ²/m against iteration. Explain how to tell ensemble collapse from convergence: AES drops while misfit stays above noise.
9. **Map to genES-MDA.** A table: each `InputSettings.py` variable and its `run_esmda` argument.

- [ ] **Step 1:** Write `tests/test_notebooks.py::test_notebook_runs[01_ESMDA_Foundations]`. It executes the notebook with `nbclient` (kernel `esmda-learn`, timeout 600 s per cell) and asserts there is no error.
- [ ] **Step 2:** Run it. Expected: FAIL (the file does not exist).
- [ ] **Step 3:** Write the notebook. Include assert cells: the line-fit ES mean is within 0.05 of exact; the localised gravity run has a lower parameter RMSE than the unlocalised run.
- [ ] **Step 4:** Run `pytest tests/test_notebooks.py -k 01 -v`. Expected: PASS in under 5 min.
- [ ] **Step 5:** `git commit -m "Add notebook 01: ES-MDA foundations"`

---

### Task 4: Case 1, reverse flow routing (stand-in + notebook 02)

**Files:**
- Create: `src/paper_models/__init__.py`, `src/paper_models/routing.py`
- Create: `notebooks/02_Case1_Reverse_Flow_Routing.ipynb`
- Test: `tests/test_paper_models.py`

**Interfaces (produces):** `route_and_stage(q_in: (73,) m³/s, dt_s=3600, K_s, x_musk, q_tributary: (73,), rating: (a, b, h0)) -> stage (73,) m`. This is Muskingum routing of the Butte Creek inflow, plus the known Fall River flow at the junction, plus a second Muskingum reach, then the stage h = h0 + a·Q^b. It works in batch form: `q_in` of shape `(73, N_e)` gives `(73, N_e)`.

Data from `Examples/Examples_paper_Todaro_et_al_2022/Case1/`:
- `Par.txt` column 5 is the true inflow; `Obs.txt` column 5 is the observed stage; `Ens.txt` is the prior (35 members); `Errors.txt` and `R.txt` are the errors.
- Settings from its `InputSettings.py`: N_iter=6, alpha_geo=3, inflation 1.01, time localisation a_time=36000 s, log transform.
- The stand-in's constants (K, x, rating, tributary) are calibrated in the notebook. Choose them so the true inflow produces a stage series with the same range as `Obs.txt`. The notebook then generates its own synthetic observations by running the stand-in on the true inflow and adding noise with variance 1e-4 m². The Obs.txt stages come from HEC-RAS, so the stand-in cannot reproduce them exactly, and the notebook says so.

- [ ] **Step 1: Tests.** (1) Mass balance: ∑ outflow ≈ ∑ inflow + ∑ tributary within 2% once the hydrograph has passed. (2) A constant inflow gives a constant steady stage. (3) Batch output equals the per-member output column by column.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `route_and_stage`.
- [ ] **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Write the notebook.
  - Sections: physics; the paper's settings table (repo values, with the paper's Case 1 prior-range mismatch noted); the stand-in; the ES-MDA run with time localisation; a Fig. 3/Fig. 4-style plot of the median and 5-95% band; metrics (RMSE_obs, RMSE_par, NSE_par, AES), with the paper's values quoted (RMSE_obs 3e-3 m, RMSE_par 0.10 m³/s, NSE 99.99%, AES 0.55 m³/s); sensitivity runs without localisation and with N_e=15.
  - Then a walk-through of genES-MDA's `Case1/Mod.py`: the HEC-RAS controller and DSS reading, and why it is Windows-only.
- [ ] **Step 6:** Run `pytest tests/test_notebooks.py -k 02`. Expected: PASS. Then `git commit -m "Add Case 1 stand-in routing model and notebook 02"`.

---

### Task 5: Case 2, five-zone conductivity (FD stand-in, optional MODFLOW, notebook 03)

**Files:**
- Create: `src/paper_models/groundwater.py`
- Create: `notebooks/03_Case2_Hydraulic_Conductivity.ipynb`
- Test: `tests/test_paper_models.py` (append)

**Interfaces (produces):**
- `AyvazGrid.from_case_dir(case_dir: Path) -> AyvazGrid`. It reads `Model/Kfield_indices.txt` (zone ids; 0 = inactive), the cell size, the constant-head cells and values, and the well cell and rate. The geometry is read from `Model/ModelFiles/Ayvaz_flow.{dis,bas,chd,wel}` with plain-text parsing, so this works without flopy.
- `steady_heads(grid: AyvazGrid, K_zone: (5,), thickness_m=30.0) -> heads (nrow, ncol)`. A 5-point finite-volume solve with harmonic-mean interface conductance, using `scipy.sparse.linalg.spsolve`.
- `heads_at(grid, heads, xy: (m,2)) -> (m,)`. Uses the same cell mapping as `Case2/Mod.py::read_output`.
- `ModflowCase2(case_dir, exe: Path, cmd_prefix)`. Builds an `ExternalProgramModel` from flopy. Optional: only used when `flopy` imports and `exe` exists.

- [ ] **Step 1: Tests.**
  1. A uniform K with no well gives a head field that is linear between the constant-head boundaries along the flow line (within 1e-6).
  2. Mass balance: the net constant-head inflow equals the well rate within 1e-6 relative.
  3. **True K from `Par.txt` reproduces `Obs.txt` heads within 0.05 m.** This is the stand-in validity check. If it fails, record the residual in the notebook and widen the tolerance only with the reason stated.
- [ ] **Step 2:** Run them. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Write the notebook.
  - Sections: problem (Fig. 5 description); repo settings (N_e=30 from `Ens.txt`, N_iter=5, alpha_geo=3, inflation 1.01, log transform, no localisation); the run with the stand-in using the repo's `Obs.txt`, `Ens.txt`, `Errors.txt` and `R.txt`.
  - A Table 1-style comparison: median and 5-95% range against the paper.
  - Ensemble evolution of the five K values against iteration.
  - Sensitivity runs with N_e=10 and with alpha_geo=1.
  - An **optional cell**: if `flopy` imports, get MODFLOW. Use `wine` with `Model/mf2005dbl.exe` if `shutil.which("wine")`, or else run `get-modflow` into `~/.local/bin` after asking in a Markdown note. Run the same inversion through `ModflowCase2` and compare with the stand-in. If skipped, print why.
- [ ] **Step 6:** Run `pytest tests/test_notebooks.py -k 03`. Expected: PASS. Then `git commit -m "Add Case 2 FD groundwater stand-in and notebook 03"`.

---

### Task 6: Case 3, contaminant release history (transport stand-in, optional MT3D, notebook 04)

**Files:**
- Create: `src/paper_models/transport.py`
- Create: `notebooks/04_Case3_Contaminant_Release.ipynb`
- Test: `tests/test_paper_models.py` (append)

**Interfaces (produces):**
- `unit_responses(grid: AyvazGrid, K_true, sources_rc: [(row,col)×2], obs_xyt: (m,3), n_periods=10, period_days=180, porosity=0.3, alpha_L=40, alpha_T=4) -> G (m, 8)`.
  - Each column is the concentration at every observation from a 1 kg/day release from one source during one of the first four stress periods.
  - It uses an explicit upwind advection plus central dispersion finite-volume scheme on the Case 2 flow field. The time step obeys both the Courant and diffusion limits.
- `forward_case3(G, fluxes: (8, N_e)) -> (m, N_e)` returns `G @ fluxes`. The problem is linear by construction, and the notebook states this.
- Source cells come from `Case3/Mod.py` (`S1_loc=[4,4,1]`, `S2_loc=[4,7,1]`, given as row/col 1-based in that file's `write_input`). Observations come from `Case3/Obs.txt` (35 rows).

- [ ] **Step 1: Tests.**
  1. Non-negativity: G ≥ 0.
  2. Mass conservation in a closed-box variant within 1%.
  3. Linearity: superposition of two flux vectors gives the sum of the two outputs (1e-10).
  4. **True fluxes from `Par.txt` give concentrations whose correlation with `Obs.txt` is above 0.9.** This is the validity check; record the real number in the notebook.
- [ ] **Step 2-4:** Make the tests fail, implement, then make them pass.
- [ ] **Step 5:** Write the notebook.
  - Repo settings: N_e=40 (`Ens.txt`), N_iter=6, alpha_geo=2, space and time localisation with a_space=2500 and a_time=18000, PercNormalError 2%, log transform.
  - The paper-vs-repo mismatch box: the paper says N_e=50, N=5, m=28, b_t=5 yr; the repo has 40, 6, 35, 18000.
  - A Table 3-style comparison.
  - Why linear problems are easy for ES-MDA.
  - A sensitivity run without localisation.
  - An optional MT3D cell, following the same pattern as Task 5 and using `Model/mt3d-usgs_1.1.0_64.exe`.
- [ ] **Step 6:** Run `pytest tests/test_notebooks.py -k 04`. Expected: PASS. Then `git commit -m "Add Case 3 transport stand-in and notebook 04"`.

---

### Task 7: ERT box chain: parameterisation, R2 runner, surrogate adapter

**Files:**
- Create: `src/ML_library/__init__.py`, and `src/ML_library/processing_run12.py`. The functions below are copied verbatim from ML_for_ERT_R2 branch `Claude-Assisted-Mixup-PCA-and-model-fixes`, each with a header comment naming the source file and commit:
  - `tablular_coords_to_grid` and `data_to_arrays` from `func_processing.py`;
  - `normalize_array_log` from `func_normalize_deprecated.py`;
  - `denormalize_log_minmax` from `func_evaluation.py`;
  - any helpers they call.
- Create: `src/ert/__init__.py`, `src/ert/box.py`, `src/ert/r2_member.py`, `src/ert/surrogate.py`, `src/ert/run12_config.py`
- Test: `tests/test_ert_box.py`

**Interfaces (produces):**
- `run12_config.load(ert_repo: Path) -> Run12Config`. It holds:
  - `survey` (length 200, depth -25, cells 0.25, 48 electrodes, `"plpl"`, background 100);
  - `prior` (width 1-20, height 1-10, top depth 2 to 15+height, log10 rho log10(200) to 4.0);
  - `model_path` (`data/261203_Training_Run_12/ml_models/DNN_Tuned/20261203_182738_DNN_Tuned.keras`);
  - `norm` (from `data/261103_Training_Run_10/training_data_processing/normalization_params.npz`);
  - `x_test_path` and `Y_test_path` (Run 12 `training_data_processing/*_test_normalized_gridded.npy`);
  - `box_csv`.

  The prior values are the constants in the branch's `notebooks/002_R2_PLPL_Generate_Buried_Box_HPC.py`. Assert that they agree with the min/max of `box_csv`.
- `box.unit_to_box(u: (5, N_e) in (0,1)) -> dict of arrays`, with keys `x_start, x_end, z_start, z_end, log10_rho`. It reproduces the generator's sampling exactly:
  - `w = 1 + 19 u0`, `h = 1 + 9 u1`;
  - `x_start = u2 (200 - w)`;
  - `z_start = -2 + u3 (-15 - h + 2)`, `z_end = z_start - h`;
  - `log10_rho = log10(200) + u4 (4 - log10(200))`.
- `box.box_transform() -> PerRow([LogitBounded(0,1)]*5)`. ES-MDA works on logit(u), so every member stays in the training domain.
- `r2_member.BoxR2(cfg, work_root, n_workers, cmd_prefix=None) -> ExternalProgramModel`.
  - The template dir holds `R2.e`, `protocol.dat` from `create_protocol_file(48, "plpl")`, and `R2.in` from `generate2DSurvey(...)` with `import_res_file("res.dat")`. That matches the generator's per-sample set-up (`src/R2_library/box_model.py` lines 300-330).
  - The isotropic `forward_model.dat` comes from one 100 Ω·m run, cached.
  - `write_input` applies `create_buried_box` to that template and writes `res.dat` in the generator's exact format (`"   {x:.5E}   {z:.5E}   {resis:.5E}   {log10:.5E}\n"`).
  - `read_output` returns `data_vector_from_r2(member_dir)`.
- `surrogate.data_vector_from_r2(member_dir) -> (1034,)`: ln rho_a on the valid cells. It goes through `data_to_arrays`-equivalent reading, then `tablular_coords_to_grid(round_left=True, flip_vertically=True)`, then the valid-cell mask.
- `surrogate.valid_mask(cfg) -> (45,44) bool`, from `~isnan(Y_test[0,...,0])`.
- `surrogate.BoxSurrogate(cfg, batch_size=128) -> BatchedModel`.
  - `to_input`: params → box on the template forward model → `tablular_coords_to_grid` → ln, min-max with `norm.input_*` → shape `(N_e, 107, 827, 1)`, float32.
  - `from_output`: `y * (out_max - out_min) + out_min` (ln rho_a) on the valid mask → `(N_e, 1034)`.
  - Load with `keras.models.load_model(path, compile=False)`.
- `surrogate.surrogate_error_cov(cfg) -> (1034,1034)`. The covariance of (prediction − target) in ln rho_a, over the 750 test samples, memory-mapped. Also return its diagonal-only version.

- [ ] **Step 1: Tests.** Tests marked `r2` are skipped if R2 can't run; tests needing ML_for_ERT_R2 data are skipped if `ERT_R2_REPO` doesn't resolve.

```python
# AI-generated test function.
def test_unit_to_box_reproduces_generator_ranges():
    # 100k uniform draws -> width in [1,20], height in [1,10], x_end <= 200, z_start in [-2, -25], z_end >= -35, log10_rho in [2.301, 4]
    # empirical min/max within 1% of box_parameters.csv min/max
# AI-generated test function.
def test_box_transform_never_leaves_domain():
    # latent values of +-50 back-transform to u in [0,1], and unit_to_box gives valid boxes
# AI-generated test function.
@pytest.mark.r2
def test_r2_member_reproduces_stored_run10_test_sample(tmp_path):
    # Take 3 rows of box_parameters.csv, render each with to_input, and find the matching x_test sample
    # by exact match of the normalised input (atol 1e-6).
    # Run BoxR2 on those boxes; data_vector_from_r2 must equal the matching Y_test row
    # (denormalised to ln rho_a) on valid cells, atol 1e-4.
# AI-generated test function.
def test_surrogate_reproduces_stored_prediction():
    # BoxSurrogate.predict_fn on x_test[:5] equals DNN_Tuned_predictions.npy[:5] within 1e-5 (if that file exists on disk)
```

- [ ] **Step 2:** Run `pytest tests/test_ert_box.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Run `pytest tests/test_ert_box.py -v`. Expected: PASS, including the `r2` test. If the stored-sample test fails, stop and report: the chain is wrong, and the surrogate-vs-R2 comparison would be invalid.
- [ ] **Step 5:** `git commit -m "Add ERT box parameterisation, R2 member runner and DNN_Tuned surrogate adapter"`

---

### Task 8: ERT lens, pixel prior and R2 cache

**Files:**
- Create: `src/ert/lens.py`, `src/ert/pixel.py`, `src/ert/cache.py`
- Test: `tests/test_ert_lens_pixel.py`

**Interfaces (produces):**
- `lens.LensPrior`, a dataclass of bounds for 8 parameters: `xc` [8,42] m, `zc` [-9,-1.5] m, `length` [3,20] m, `thickness` [0.5,4] m (sized for the 50 m interactive survey), `roundness` p in [2,10] (superellipse exponent: 2 is an ellipse, large is near-rectangular), `dip_deg` [-30,30], `log10_rho_lens` [0.5,1.7] (clay, 3-50 Ω·m), `log10_rho_bg` [1.7,2.5].
  - `.transform()` returns `PerRow` of `LogitBounded`.
  - `.sample(N_e, rng)`.
- `lens.render(params: (8,), cell_x: (n,), cell_z: (n,)) -> rho (n,)`. A cell is inside the lens when `|x'/(L/2)|^p + |z'/(T/2)|^p <= 1`, in coordinates rotated by the dip.
- `pixel.GridMap(nz, nx, survey_cells_x, survey_cells_z)`, with `.to_mesh(log10_rho_blocks: (nz*nx,)) -> rho per mesh cell`. The default is nz=25, nx=100: 0.5 m blocks over the 50 m × 12.5 m interactive survey. Rory's 50 × 100 is a config option. Cells outside the survey area take the nearest block.
- `pixel.grf_prior(nz, nx, dx, dz, corr_len_x=8, corr_len_z=2, mean_log10=2.0, std_log10=0.4, N_e, rng) -> (nz*nx, N_e)`. An exponential-covariance Gaussian random field via FFT circulant embedding.
- `pixel.block_positions(grid) -> (nz*nx, 2)` block centres, used for localisation. Observation positions are the pseudosection midpoint x and pseudo-depth.
- `cache.cached_forward(forward, cache_dir, key_extra: str) -> forward`. Each member's output is stored in `cache_dir/<sha1(params.tobytes()+key_extra)>.npy`.
- Generalise `BoxR2` to `MeshR2(survey, render_fn, ...)` so the lens and pixel cases reuse the Task 7 runner. `survey` is either the Run 12 survey or `SMALL_SURVEY` (50 m, 24 electrodes, 0.5 m cells, -12.5 m, plpl, defined in `src/ert/run12_config.py`). Measure and record the seconds per R2 run on `SMALL_SURVEY` in the test output.

- [ ] **Step 1: Tests.**
  1. At dip 0 and p=2, the rendered lens area is π·L·T/4 within 3%. At p=20, it is ≈ L·T within 5%.
  2. Rendering at dip=+θ mirrors dip=−θ about x=xc.
  3. The GRF sample covariance at lag 0 and at lag corr_len_x matches the target within 10% (N_e=2000).
  4. A changed parameter misses the cache; the same parameter hits it.
- [ ] **Step 2-4:** Make the tests fail, implement, then make them pass.
- [ ] **Step 5:** `git commit -m "Add lens and pixel parameterisations and R2 result cache"`

---

### Task 9: Notebook 05, ERT with R2 and the DNN_Tuned surrogate

**Files:**
- Create: `notebooks/05_ERT_ESMDA_Pixel_and_Lens.ipynb`
- Create: `notebooks/05b_run_r2_box_ensembles.py` (the box R2 ensembles, filling the cache; it runs `--dry-run` first to print the time estimate)

**Interfaces (consumes):** Tasks 1, 2, 7 and 8.

R2 budget (measured 2026-12-09 on the laptop: 4 cores, 15 GB RAM):
- One R2 run on the Run 10 survey took 65-130 s (200 m line, 48 electrodes, 107 × 827 grid, 116 MB RAM). The 128 s was measured while a second R2 run was going at the same time. The generator's row-by-row `res.dat` write adds more; `write_input` must write `res.dat` in one call (`np.savetxt` with the same format string).
- With `n_workers=4`, that is roughly 2-4 runs per minute.

Defaults:
- **Box R2 runs** (they must use the training survey) go in `notebooks/05b_run_r2_box_ensembles.py`. It is a script that fills the cache, with N_e=40 and N_iter=4, so 160 runs plus 40 checks, about 1-1.5 h on the laptop, run once. It can also run on HEX.
- The notebook reads the cache. If the cache is missing, it runs the script's function inline, with a printed time estimate.
- **Lens and pixel R2 runs** use a smaller survey, so they run interactively: a 50 m line, 24 electrodes, 0.5 m cells, 12.5 m deep, pole-pole. Expected to be a few seconds per run; Task 8 measures and records the real figure. Defaults: lens N_e=60, N_iter=4; pixel N_e=100, N_iter=4, with a 25 × 100 parameter grid of 0.5 m blocks. The pixel grid's dimensions are config values.
- Everything is cached, and the notebook (cache warm) must run in under 15 min.

Sections (spec §"05 ERT"):
1. **Set-up.** Config cell; Run 12 settings loaded and printed; sanity checks: shapes, prior against `box_parameters.csv`, and the stored-sample reproduction (rerun the Task 7 check on 1 sample inline).
2. **"The prior is part of the model."** The five points from the spec, each with a figure:
   - Bayes support;
   - ensemble-subspace blending: the pixel-space average of 2 boxes is no longer a box;
   - surrogate validity;
   - the out-of-distribution demo: surrogate error against R2 for 10 lens members and 10 GRF members, compared with 10 box members;
   - wrong-prior demo: a two-box truth inverted with the one-box prior.
3. **Box with R2.** Truth: a box drawn from the prior (seed 7). Data: R2 plus 3% Gaussian noise on rho_a, i.e. σ = 0.03 in ln rho_a. ES-MDA with `box_transform`, no localisation (parameters have no location). Show the posterior boxes overlaid, marginal histograms against the truth, and misfit against iteration.
4. **Box with the surrogate.** The same data, with R = noise covariance + `surrogate_error_cov`. Show both with and without the model-error term. Re-run the final surrogate ensemble through R2 and report the misfit. Also report wall times.
5. **Lens with R2.** A truth lens and the same pattern as section 3. Show posterior lens outlines, and the dip/length trade-off (a pairwise scatter).
6. **Pixel with R2.** GRF prior, N_e=100, with and without Gaspari-Cohn localisation (b = 6 m, using block and pseudo-position distances). Show posterior mean and std maps against the truth.
7. **Summary table.** Method, N runs, wall time, parameter error and final χ²/m. Then "carry-over to ML_for_ERT_R2": what to change for a different survey or model.

- [ ] **Step 1:** Add the `05` case to `tests/test_notebooks.py`, with a 3600 s total timeout and the `r2` and `slow` markers.
- [ ] **Step 2:** Write the notebook.
- [ ] **Step 3:** Run `pytest tests/test_notebooks.py -k 05 -m "r2"` and record the wall time in the notebook's last cell. Expected: PASS.
- [ ] **Step 4:** `git commit -m "Add notebook 05: ES-MDA for ERT with R2 and DNN_Tuned surrogate"`

---

### Task 10: README and full run

**Files:**
- Create: `notebooks/README.md` (reading order, environment set-up, `ERT_R2_REPO`, expected runtimes, the optional wine/MODFLOW cells)

- [ ] **Step 1:** Run `pytest -q`. Expected: all pass (R2 and notebook tests included; record the counts).
- [ ] **Step 2:** `git commit -m "Add notebooks README"`

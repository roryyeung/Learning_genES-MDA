"""Settings, seeds and R2 runs of notebook 05's box case, shared by the notebook and by 05b_run_r2_box_ensembles.py.

R2 on the surrogate's training mesh (Run 10) takes 1-2 minutes per run, so the script
notebooks/05b_run_r2_box_ensembles.py runs every one of these R2 runs once (fill_cache), and
each result is stored on disk by cache.cached_forward. The notebook then makes the very same
calls with the same seeds. An ES-MDA run is deterministic given its seeds and its forward outputs,
so the notebook asks R2 for exactly the members the script ran, and each is read from the cache.
The surrogate is deterministic too, as long as it predicts the same batches (it does: same calls).

Run 12 R2 runs (planned_runs): the stored test sample check, the truth, the two-box truth, the
box ES-MDA (N_E x N_ITER), R2 re-runs of the final surrogate and final R2 ensembles, and the
out-of-distribution members (lens and Gaussian random field). On the 2-core laptop four parallel
runs take 224 s, so the 251 runs take about 4 hours. small_survey_r2 is the same for the 50 m
survey of the lens and pixel cases, whose runs take seconds and are made by the notebook itself.
If the cache has been filled and a box-case forward still has to run R2 (a cache miss, e.g. from a
non-reproducible ES-MDA step), it warns, so that a slow miss is never silent.
Every R2 call adds its run count and seconds to a ledger (cache.timed_forward), so the
notebook can report the time the runs took even when it reads them from the cache.
"""
import time
import warnings

import numpy as np
import pandas as pd

from esmda_lib import run_esmda
from ert import box, lens, mesh, pixel
from ert.cache import cached_forward, timed_forward
from ert.r2_member import BoxR2, MeshR2
from ert.run12_config import SMALL_SURVEY
from ert.surrogate import BoxSurrogate, data_vector_from_r2, surrogate_error_cov, surrogate_errors, valid_mask

# ------------------------------------------------------------- settings ----
N_E = 40                    # ensemble size
N_ITER = 4                  # ES-MDA iterations (alpha_i = 4 each)
NOISE_SIGMA = 0.03          # ln(ohm.m): 3 % Gaussian noise on rho_a is sigma = 0.03 in ln(rho_a)
TRUTH_SEED = 7              # the truth is a box drawn from the prior with this seed
PRIOR_SEED = 42             # the N_E prior members
NOISE_SEED = 43             # the noise added to the truth's data
ESMDA_SEED = 44             # ES-MDA's observation perturbations
OOD_SEED = 45               # the out-of-distribution lens and random-field members
N_OOD = 10                  # out-of-distribution members of each kind
STORED_TEST_SAMPLE = 0      # the Run 10 test sample that R2 must reproduce (section 1)
N_WORKERS = 4               # parallel R2 runs (one core each)
SECONDS_PER_RUN = 225       # s: wall time of one Run 12 R2 run when 4 run at once (measured 224 s on the laptop)

CACHE_DIR = mesh.CACHE_DIR / "notebook05"               # <repo>/.cache/ert/notebook05 (git-ignored)
WORK_DIR = CACHE_DIR / "work"                           # scratch folders of the R2 runs
LEDGER = CACHE_DIR / "r2_time_ledger.json"              # R2 runs and seconds, per stage
DONE_FILE = CACHE_DIR / "fill_cache_done.txt"           # written when fill_cache has finished

# A lens prior scaled to the 200 m line (the lens.LensPrior defaults are for the 50 m survey).
# Resistivities are those of a clay lens: far below the 200-10000 ohm.m of the training boxes.
LENS_PRIOR_200M = lens.LensPrior(xc=(25.0, 175.0), zc=(-15.0, -4.0), length=(12.0, 80.0), thickness=(2.0, 12.0))
# A Gaussian random field on 1 m blocks over the 200 m x 25 m survey (correlation lengths 4 x those of the 50 m case).
GRF_GRID = dict(nz=25, nx=200, length_m=200.0, depth_m=25.0)
GRF_PRIOR = dict(corr_len_x=32.0, corr_len_z=8.0, mean_log10=2.0, std_log10=0.4)
# The two-box truth of the wrong-prior demonstration: two resistive boxes inside the training ranges.
TWO_BOXES = [dict(x_start=40.0, x_end=55.0, z_start=-3.0, z_end=-9.0, log10_rho=3.0),
             dict(x_start=120.0, x_end=135.0, z_start=-4.0, z_end=-10.0, log10_rho=3.3)]


# --------------------------------------------------------------- set-up ----
def truth_and_prior():
    """AI GENERATED FUNCTION - The true box u_true (5,) and the prior ensemble U0 (5, N_E), all in (0, 1).

    Both are uniform draws, which is exactly the generator's (training) distribution of boxes.
    """
    u_true = np.random.default_rng(TRUTH_SEED).uniform(size=5)
    U0 = np.random.default_rng(PRIOR_SEED).uniform(size=(5, N_E))
    return u_true, U0


def add_noise(d_true):
    """AI GENERATED FUNCTION - d_obs = d_true + Gaussian noise with standard deviation NOISE_SIGMA (seed NOISE_SEED)."""
    noise = np.random.default_rng(NOISE_SEED).normal(0.0, NOISE_SIGMA, size=len(d_true))
    return d_true + noise


def noise_covariance(m):
    """AI GENERATED FUNCTION - R of the noise alone: NOISE_SIGMA**2 times the (m, m) identity."""
    return NOISE_SIGMA ** 2 * np.eye(m)


def run_box_esmda(forward, U0, d_obs, R):
    """AI GENERATED FUNCTION - The box-case ES-MDA: N_ITER iterations, logit transform on u, seed ESMDA_SEED.

    No localisation: the five box parameters have no position. Returns esmda_lib.EsmdaResult.
    """
    return run_esmda(forward, U0, d_obs, R, n_iter=N_ITER, transform=box.box_transform(),
                     rng=np.random.default_rng(ESMDA_SEED))


def two_box_unit():
    """AI GENERATED FUNCTION - The two boxes of TWO_BOXES as one (10,) vector: u of box 1, then u of box 2."""
    return np.concatenate([box.box_to_unit(b)[:, 0] for b in TWO_BOXES])


def render_two_boxes(background, u_two):
    """AI GENERATED FUNCTION - Forward-model table with both boxes of u_two (10,) drawn on the background."""
    return box.render_box(box.render_box(background, u_two[:5]), u_two[5:])


def ood_members():
    """AI GENERATED FUNCTION - Out-of-distribution members: lenses (8, N_OOD) and random fields (5000, N_OOD), seed OOD_SEED.

    Lenses follow LENS_PRIOR_200M; random fields are log10(rho) on GRF_GRID's 1 m blocks.
    """
    rng = np.random.default_rng(OOD_SEED)
    lenses = LENS_PRIOR_200M.sample(N_OOD, rng)
    fields = pixel.grf_prior(GRF_GRID["nz"], GRF_GRID["nx"], 1.0, 1.0, N_e=N_OOD, rng=rng, **GRF_PRIOR)
    return lenses, fields


def grf_grid_map(background):
    """AI GENERATED FUNCTION - pixel.GridMap of GRF_GRID on the cells of the Run 10 mesh (background table)."""
    return pixel.GridMap(GRF_GRID["nz"], GRF_GRID["nx"], background["x"], background["z"],
                         GRF_GRID["length_m"], GRF_GRID["depth_m"])


def stored_test_sample_box(cfg, surrogate_model, i):
    """AI GENERATED FUNCTION - Unit parameters u (5,) of Run 10 test sample i, found by exact input match.

    The candidates are the rows of box_parameters.csv whose box resistivity equals the
    largest resistivity of x_test[i] (to 1e-4 in log10). Each is rendered with the
    surrogate's to_input; exactly one must equal x_test[i] within 1e-6 (else ValueError).
    """
    x_test = np.load(cfg.x_test_path, mmap_mode="r")
    boxes = pd.read_csv(cfg.box_csv)
    norm = cfg.norm
    log10_rho_max = (x_test[i].max() * (norm.input_max - norm.input_min) + norm.input_min) / np.log(10)
    candidates = boxes[np.abs(boxes["log10_box_resistivity"] - log10_rho_max) < 1e-4]
    matches = []
    for _, row in candidates.iterrows():
        u = box.box_to_unit({"x_start": row["x_start"], "x_end": row["x_end"], "z_start": row["z_start"],
                             "z_end": row["z_end"], "log10_rho": row["log10_box_resistivity"]})
        if np.allclose(surrogate_model.to_input(u.T)[0], x_test[i], rtol=0, atol=1e-6):
            matches.append(u[:, 0])
    if len(matches) != 1:
        raise ValueError(f"x_test[{i}]: {len(matches)} matching rows among {len(candidates)} candidates")
    return matches[0]


# ----------------------------------------------------- forward models ----
def warn_on_cache_miss(forward, stage):
    """AI GENERATED FUNCTION - Wrap forward (placed under cached_forward, so it only sees uncached members) to warn
    when it runs although the cache has been filled: the run will be slow and suggests a determinism miss."""

    def run(X):
        """AI GENERATED FUNCTION - Warn if cache_is_filled(), then forward(X)."""
        if cache_is_filled():
            warnings.warn(f"{stage}: {X.shape[1]} members are not in the filled R2 cache; running R2 now "
                          f"(about {estimated_hours(X.shape[1]) * 60:.0f} min)")
        return forward(X)

    return run


def box_r2(cfg, stage, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - Cached R2 forward model of the box case: u (5, N_e) -> ln rho_a (1034, N_e).

    BoxR2 on the Run 10 mesh. stage names the ledger entry for the R2 time. Uncached members
    run in chunks of n_workers, each cached as soon as it finishes.
    """
    r2 = BoxR2(cfg, WORK_DIR / "box", n_workers=n_workers)
    return cached_forward(warn_on_cache_miss(timed_forward(r2, LEDGER, stage), stage), CACHE_DIR / "run12_box",
                          key_extra=f"{cfg.survey}|box|data_vector_from_r2", chunk_size=n_workers)


def run12_mesh_r2(cfg, render_fn, model_name, stage, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - Cached R2 forward model of any parameterisation on the Run 10 mesh -> ln rho_a (1034, N_e).

    render_fn(background, params) draws one member; model_name ("lens", "grf", "two_boxes") keeps
    each parameterisation's cache apart. The data vector is the box case's (same 1034 cells).
    """
    mask = valid_mask(cfg)
    r2 = MeshR2(cfg.survey, render_fn, WORK_DIR / model_name,
                read_data=lambda member_dir: data_vector_from_r2(member_dir, mask), n_workers=n_workers)
    return cached_forward(warn_on_cache_miss(timed_forward(r2, LEDGER, stage), stage), CACHE_DIR / f"run12_{model_name}",
                          key_extra=f"{cfg.survey}|{model_name}|data_vector_from_r2", chunk_size=n_workers)


def lens_r2(cfg, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - Cached R2 of lens members (8, N_e) on the Run 10 mesh."""
    return run12_mesh_r2(cfg, lens.render_forward_model, "lens", "out-of-distribution lenses", n_workers)


def grf_r2(cfg, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - Cached R2 of random-field members (5000, N_e) on the Run 10 mesh."""
    return run12_mesh_r2(cfg, lambda background, blocks: grf_grid_map(background).render_forward_model(background, blocks),
                         "grf", "out-of-distribution random fields", n_workers)


def two_box_r2(cfg, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - Cached R2 of two-box members (10, N_e) on the Run 10 mesh."""
    return run12_mesh_r2(cfg, render_two_boxes, "two_boxes", "two-box truth", n_workers)


def small_survey_r2(render_fn, model_name, stage, n_workers=N_WORKERS):
    """AI GENERATED FUNCTION - R2 on the 50 m survey (SMALL_SURVEY) for the lens and pixel cases: (r2, forward).

    r2 is the MeshR2 (for its background cells and observation_positions); forward is its cached,
    timed version: params (N_p, N_e) -> ln rho_a of the 231 measurements (231, N_e).
    """
    r2 = MeshR2(SMALL_SURVEY, render_fn, WORK_DIR / f"small_{model_name}", n_workers=n_workers)
    forward = cached_forward(timed_forward(r2, LEDGER, stage), CACHE_DIR / f"small_{model_name}",
                             key_extra=f"{SMALL_SURVEY}|{model_name}|ln_apparent_resistivity")
    return r2, forward


def surrogate_and_error(cfg):
    """AI GENERATED FUNCTION - (BoxSurrogate, errors (750, 1034), C (1034, 1034)): the surrogate and its test-set error."""
    surrogate_model = BoxSurrogate(cfg)
    errors = surrogate_errors(cfg)
    C, _ = surrogate_error_cov(cfg, errors)
    return surrogate_model, errors, C


# ----------------------------------------------------------- the runs ----
def planned_runs():
    """AI GENERATED FUNCTION - List of (stage, number of Run 12 R2 runs) that fill_cache makes, in order."""
    return [("stored test sample and truth", 2), ("two-box truth", 1),
            ("box ES-MDA (R2)", N_E * N_ITER), ("final surrogate ensemble through R2", N_E),
            ("out-of-distribution lenses", N_OOD), ("out-of-distribution random fields", N_OOD),
            ("final R2 ensemble through R2", N_E)]


def cache_is_filled():
    """AI GENERATED FUNCTION - True once fill_cache has finished (DONE_FILE exists)."""
    return DONE_FILE.exists()


def estimated_hours(n_runs, n_workers=N_WORKERS, seconds_per_run=SECONDS_PER_RUN):
    """AI GENERATED FUNCTION - Rough wall time (h) of n_runs R2 runs, n_workers at a time."""
    return np.ceil(n_runs / n_workers) * seconds_per_run / 3600


def fill_cache(cfg, n_workers=N_WORKERS, log=print):
    """AI GENERATED FUNCTION - Make every Run 12 R2 run of notebook 05 (planned_runs), skipping those already cached.

    The calls, their order and their seeds are exactly the notebook's, so the notebook later finds
    every member in the cache. Each stage's R2 time goes to the ledger.
    """
    DONE_FILE.unlink(missing_ok=True)                  # filling: R2 runs are expected, no cache-miss warnings
    u_true, U0 = truth_and_prior()
    surrogate_model, errors, C = surrogate_and_error(cfg)

    log("stage 1: the stored test sample and the truth")
    u_stored = stored_test_sample_box(cfg, surrogate_model, STORED_TEST_SAMPLE)
    Y = box_r2(cfg, "stored test sample and truth", n_workers)(np.column_stack([u_stored, u_true]))
    d_obs = add_noise(Y[:, 1])
    R_noise = noise_covariance(len(d_obs))

    log("stage 2: the two-box truth")
    two_box_r2(cfg, n_workers)(two_box_unit()[:, None])

    log("stage 3: box ES-MDA with R2")
    result_r2 = run_box_esmda(box_r2(cfg, "box ES-MDA (R2)", n_workers), U0, d_obs, R_noise)

    log("stage 4: the final surrogate ensemble through R2")
    result_surrogate = run_box_esmda(surrogate_model, U0, d_obs, R_noise + C)
    box_r2(cfg, "final surrogate ensemble through R2", n_workers)(result_surrogate.X_history[-1])

    log("stage 5: out-of-distribution members")
    lenses, fields = ood_members()
    lens_r2(cfg, n_workers)(lenses)
    grf_r2(cfg, n_workers)(fields)

    log("stage 6: the final R2 ensemble through R2")
    box_r2(cfg, "final R2 ensemble through R2", n_workers)(result_r2.X_history[-1])
    DONE_FILE.write_text(f"fill_cache finished {time.strftime('%Y-%m-%d %H:%M')}\n")
    log("done")

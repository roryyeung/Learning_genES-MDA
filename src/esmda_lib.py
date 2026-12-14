"""Small ES-MDA library for the learning notebooks (Todaro et al. 2022, genES-MDA).

Symbols follow the paper:
    X      (N_p, N_e)  parameter ensemble, one column per member
    Y      (m,   N_e)  predictions g(X), one column per member
    d_obs  (m,)        observations
    R      (m,   m)    observation-error covariance
    eps    (m,   N_e)  observation perturbations, N(0, R)
    alpha  float       inflation coefficient of one iteration (Eq. 3)
    rho                Gaspari-Cohn localisation weights (Eq. 13)
"""
import os
import shutil
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- alpha ----
def alpha_schedule(n_iter, alpha_geo=1.0):
    """AI GENERATED FUNCTION - Inflation coefficients alpha_i with sum(1/alpha_i) = 1.

    Geometric schedule as in genESMDA/ES_MDA.py lines 72-77: alpha_i is
    proportional to 1/alpha_geo**i, so the largest alpha comes first when
    alpha_geo > 1. With alpha_geo = 1 every alpha equals n_iter.
    """
    raw = alpha_geo ** -np.arange(n_iter, dtype=float)   # alpha_1' ... alpha_n'
    return raw * np.sum(1.0 / raw)


# --------------------------------------------------------- localisation ----
def gaspari_cohn(d, b):
    """AI GENERATED FUNCTION - Gaspari-Cohn weights rho(d) for distances d (Eq. 13).

    Equals 1 at d = 0, falls smoothly, and is exactly 0 for d >= 2b.
    """
    d = np.asarray(d, dtype=float)
    r = d / b
    near = -r**5 / 4 + r**4 / 2 + 5 * r**3 / 8 - 5 * r**2 / 3 + 1
    # the far branch divides by r, so use a safe r where it is not selected
    r_far = np.where(r > 1, r, 1.0)
    far = (r_far**5 / 12 - r_far**4 / 2 + 5 * r_far**3 / 8 + 5 * r_far**2 / 3
           - 5 * r_far + 4 - 2 / (3 * r_far))
    return np.where(r <= 1, near, np.where(r < 2, far, 0.0))


def _distances(pos_a, pos_b):
    """AI GENERATED FUNCTION - Euclidean distances between two sets of points, shape (len(a), len(b))."""
    diff = pos_a[:, None, :] - pos_b[None, :, :]
    return np.sqrt(np.sum(diff**2, axis=2))


def localisation_matrices(pos_par, pos_obs, b):
    """AI GENERATED FUNCTION - Localisation weights (rho_xy, rho_yy) for Eqs. 9-10.

    pos_par: (N_p, k) parameter coordinates; pos_obs: (m, k) observation
    coordinates; b: localisation length. A NaN coordinate means "no position",
    and its weight is 1 (no localisation), as in genES-MDA.
    """
    pos_par = np.asarray(pos_par, dtype=float)
    pos_obs = np.asarray(pos_obs, dtype=float)
    d_xy = _distances(pos_par, pos_obs)
    d_yy = _distances(pos_obs, pos_obs)
    rho_xy = np.where(np.isnan(d_xy), 1.0, gaspari_cohn(d_xy, b))
    rho_yy = np.where(np.isnan(d_yy), 1.0, gaspari_cohn(d_yy, b))
    return rho_xy, rho_yy


# ----------------------------------------------------------- transforms ----
class Identity:
    """AI GENERATED FUNCTION - No transform (z = x)."""

    def forward(self, x):
        """AI GENERATED FUNCTION - Physical space to transformed space."""
        return x

    def backward(self, z):
        """AI GENERATED FUNCTION - Transformed space back to physical space."""
        return z


class Log:
    """AI GENERATED FUNCTION - z = ln(x), for positive parameters."""

    def forward(self, x):
        """AI GENERATED FUNCTION - Physical space to transformed space."""
        return np.log(x)

    def backward(self, z):
        """AI GENERATED FUNCTION - Transformed space back to physical space."""
        return np.exp(z)


class LogitBounded:
    """AI GENERATED FUNCTION - Keeps x inside (lo, hi): z = ln((x-lo)/(hi-x)) (Eqs. 18-19)."""

    def __init__(self, lo, hi):
        """AI GENERATED FUNCTION - Store the bounds."""
        self.lo, self.hi = lo, hi

    def forward(self, x):
        """AI GENERATED FUNCTION - Physical space to transformed space."""
        return np.log((x - self.lo) / (self.hi - x))

    def backward(self, z):
        """AI GENERATED FUNCTION - Transformed space back to physical space."""
        e = np.exp(z)
        return (self.lo + self.hi * e) / (1 + e)


class SqrtBounded:
    """AI GENERATED FUNCTION - Keeps x inside (lo, hi): z = sqrt((x-lo)/(hi-x)) (Eqs. 20-21)."""

    def __init__(self, lo, hi):
        """AI GENERATED FUNCTION - Store the bounds."""
        self.lo, self.hi = lo, hi

    def forward(self, x):
        """AI GENERATED FUNCTION - Physical space to transformed space."""
        return np.sqrt((x - self.lo) / (self.hi - x))

    def backward(self, z):
        """AI GENERATED FUNCTION - Transformed space back to physical space."""
        return self.lo + (self.hi - self.lo) * z**2 / (1 + z**2)


class PerRow:
    """AI GENERATED FUNCTION - Applies transforms[k] to row k of an (N_p, N_e) ensemble."""

    def __init__(self, transforms):
        """AI GENERATED FUNCTION - Store one transform per parameter row."""
        self.transforms = list(transforms)

    def forward(self, x):
        """AI GENERATED FUNCTION - Physical space to transformed space."""
        return np.array([t.forward(row) for t, row in zip(self.transforms, x)])

    def backward(self, z):
        """AI GENERATED FUNCTION - Transformed space back to physical space."""
        return np.array([t.backward(row) for t, row in zip(self.transforms, z)])


# --------------------------------------------------------------- metrics ----
def rmse(a, b):
    """AI GENERATED FUNCTION - Root-mean-square difference between a and b."""
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def nse(sim, obs):
    """AI GENERATED FUNCTION - Nash-Sutcliffe efficiency in percent (Eq. 24). 100 is a perfect fit."""
    sim, obs = np.asarray(sim), np.asarray(obs)
    return float((1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)) * 100)


def aes(X):
    """AI GENERATED FUNCTION - Average ensemble spread of X (N_p, N_e) (Eq. 23)."""
    return float(np.sqrt(np.mean(np.var(X, axis=1))))


# ---------------------------------------------------------------- update ----
def _solve_right(A, B):
    """AI GENERATED FUNCTION - Returns B @ inv(A) for symmetric A.

    Uses np.linalg.solve. Only if solve raises LinAlgError (exactly singular A)
    does it fall back to the pseudo-inverse with rcond = 1e-10, and then it
    warns. Note R = 0 with N_e < m is ill-posed: C_YY has rank at most N_e - 1,
    so solve may return a finite but meaningless result without raising.
    """
    try:
        return np.linalg.solve(A, B.T).T
    except np.linalg.LinAlgError:
        warnings.warn("C_YY + alpha R is singular; used pseudo-inverse (rcond=1e-10).")
        return B @ np.linalg.pinv(A, rcond=1e-10)


def esmda_update(X, Y, d_obs, R, alpha, eps, rho_xy=None, rho_yy=None):
    """AI GENERATED FUNCTION - One ES-MDA update of the ensemble X (Eq. 5, with Eqs. 9-10).

        K     = C_XY (C_YY + alpha R)^-1
        X_new = X + K (d_obs + sqrt(alpha) eps - Y)

    rho_xy (N_p, m) and rho_yy (m, m), if given, multiply C_XY and C_YY
    element by element (localisation).
    """
    N_e = X.shape[1]
    dX = X - X.mean(axis=1, keepdims=True)
    dY = Y - Y.mean(axis=1, keepdims=True)
    C_XY = dX @ dY.T / (N_e - 1)
    C_YY = dY @ dY.T / (N_e - 1)
    if rho_xy is not None:
        C_XY = rho_xy * C_XY
    if rho_yy is not None:
        C_YY = rho_yy * C_YY
    K = _solve_right(C_YY + alpha * R, C_XY)
    d_perturbed = d_obs[:, None] + np.sqrt(alpha) * eps
    return X + K @ (d_perturbed - Y)


@dataclass
class EsmdaResult:
    """AI GENERATED FUNCTION - Output of run_esmda (a plain container).

    X_history: n_iter+1 arrays (N_p, N_e), prior first.
    Y_history: n_iter arrays (m, N_e), predictions made from each iteration's input X.
    alphas:    (n_iter,) coefficients used.
    metrics:   dict of per-iteration lists. "rmse_obs"[i] is the misfit of the
               ensemble going into update i (mean of the pre-update predictions
               vs d_obs); "aes"[i] is the spread after update i.
    """
    X_history: list
    Y_history: list
    alphas: np.ndarray
    metrics: dict = field(default_factory=dict)


def run_esmda(forward, X0, d_obs, R, n_iter, alpha_geo=1.0, transform=Identity(),
              rho=None, inflation=1.0, relaxation=0.0, eps=None, rng=None,
              callback=None, resample_eps=True):
    """AI GENERATED FUNCTION - Run ES-MDA for n_iter iterations (same order as genESMDA/ES_MDA.py).

    forward(X) maps (N_p, N_e) parameters to (m, N_e) predictions.
    Each iteration: forward -> transform -> update (Eq. 5) -> relax (Eq. 8)
    -> back-transform -> inflate (Eq. 14).
    rho: optional (rho_xy, rho_yy) from localisation_matrices.
    inflation: factor on the spread around the mean (1 = off). It is applied in physical space, after
        transform.backward, so with a bounded transform and inflation > 1 a member can leave (lo, hi).
    relaxation: w in Eq. 8; X_new = (1-w) X_new + w X_old (0 = off).
    eps: optional (m, N_e) perturbations from N(0, R), scaled by sqrt(alpha_i)
    in the update. If None, they are drawn with rng.
    resample_eps=True (default): a fresh eps is drawn every iteration, as in
    Emerick & Reynolds (2013); for a linear-Gaussian problem this gives the
    exact posterior in the large-ensemble limit. A user-supplied eps is used
    for the first iteration only.
    resample_eps=False: one eps (the supplied one, or one draw) is reused every
    iteration, exactly as genESMDA/ES_MDA.py line 119; this widens the
    posterior spread (about 2x for N = 4 on a linear problem).
    callback(i, X, Y): optional, called after each iteration with the new X.
    """
    rng = np.random.default_rng() if rng is None else rng
    d_obs = np.asarray(d_obs, dtype=float)
    N_e = X0.shape[1]

    def draw_eps():
        """AI GENERATED FUNCTION - One (m, N_e) draw of observation perturbations from N(0, R)."""
        return rng.multivariate_normal(np.zeros(len(d_obs)), R, size=N_e).T

    if eps is None:
        eps = draw_eps()
    rho_xy, rho_yy = rho if rho is not None else (None, None)

    alphas = alpha_schedule(n_iter, alpha_geo)
    X = X0
    result = EsmdaResult([X0], [], alphas, {"rmse_obs": [], "aes": []})
    for i, alpha in enumerate(alphas):
        if resample_eps and i > 0:
            eps = draw_eps()
        Y = forward(X)
        Z = transform.forward(X)
        Z_new = esmda_update(Z, Y, d_obs, R, alpha, eps, rho_xy, rho_yy)
        Z_new = (1 - relaxation) * Z_new + relaxation * Z
        X = transform.backward(Z_new)
        mean = X.mean(axis=1, keepdims=True)
        X = mean + inflation * (X - mean)

        result.X_history.append(X)
        result.Y_history.append(Y)
        result.metrics["rmse_obs"].append(rmse(Y.mean(axis=1), d_obs))
        result.metrics["aes"].append(aes(X))
        if callback is not None:
            callback(i, X, Y)
    return result


# ------------------------------------------------- forward-model adapters ----
# Both adapters are callables X (N_p, N_e) -> Y (m, N_e), so they plug straight
# into run_esmda as `forward`.
class ForwardModelError(RuntimeError):
    """AI GENERATED FUNCTION - Raised when one or more ensemble members fail."""


class ExternalProgramModel:
    """AI GENERATED FUNCTION - Forward model that runs an external program per member.

    Member j runs in work_root/member_{j:04d}, copied once from template_dir and
    reused on later calls. For each member we call write_input(member_dir, params),
    run cmd_prefix + cmd in that directory, optionally check(member_dir, completed)
    (it should raise if the run is bad), then read_output(member_dir) -> 1-D vector.
    cmd_prefix=["wine"] runs Windows executables on Linux.
    clear_before_run lists file names (e.g. outputs, logs) deleted from the member
    directory before each run, so a stale file from the previous call is never read.
    Members run in n_workers threads; every failure is reported together.
    """

    def __init__(self, template_dir, write_input, cmd, read_output, work_root,
                 n_workers=os.cpu_count(), cmd_prefix=None, check=None,
                 timeout_s=None, clear_before_run=()):
        """AI GENERATED FUNCTION - Store the run settings (template folder, input writer, command, output reader, workers)."""
        self.template_dir = Path(template_dir)
        self.write_input = write_input
        self.cmd = list(cmd)
        self.read_output = read_output
        self.work_root = Path(work_root)
        self.n_workers = n_workers
        self.cmd_prefix = list(cmd_prefix or [])
        self.check = check
        self.timeout_s = timeout_s
        self.clear_before_run = list(clear_before_run)

    def run_member(self, j, params):
        """AI GENERATED FUNCTION - Run member j and return its output vector."""
        member_dir = self.work_root / f"member_{j:04d}"
        if not member_dir.exists():
            shutil.copytree(self.template_dir, member_dir)
        for name in self.clear_before_run:
            (member_dir / name).unlink(missing_ok=True)
        self.write_input(member_dir, params)
        completed = subprocess.run(self.cmd_prefix + self.cmd, cwd=member_dir,
                                   capture_output=True, text=True,
                                   timeout=self.timeout_s)
        if completed.returncode != 0:
            raise ForwardModelError(f"exit status {completed.returncode}\n"
                                    f"{completed.stderr[-500:]}")
        if self.check is not None:
            self.check(member_dir, completed)
        return np.asarray(self.read_output(member_dir), dtype=float)

    def __call__(self, X):
        """AI GENERATED FUNCTION - Run every member of X (N_p, N_e); return Y (m, N_e)."""
        N_e = X.shape[1]
        with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
            futures = [pool.submit(self.run_member, j, X[:, j]) for j in range(N_e)]
            outputs, failures = [], []
            for j, future in enumerate(futures):
                try:
                    outputs.append(future.result())
                except Exception as error:
                    failures.append(f"member {j}: {type(error).__name__}: {error}")
        if failures:
            raise ForwardModelError(
                f"{len(failures)} of {N_e} members failed:\n" + "\n".join(failures))
        return np.column_stack(outputs)


class BatchedModel:
    """AI GENERATED FUNCTION - Forward model that calls a vectorised predict_fn in batches.

    to_input maps X.T (N_e, N_p) to the model's input batch; from_output maps the
    model's output batch to (N_e, m). Returns Y (m, N_e).
    """

    def __init__(self, predict_fn, to_input, from_output, batch_size=256):
        """AI GENERATED FUNCTION - Store the prediction function and the input/output converters."""
        self.predict_fn = predict_fn
        self.to_input = to_input
        self.from_output = from_output
        self.batch_size = batch_size

    def __call__(self, X):
        """AI GENERATED FUNCTION - Predict all members of X (N_p, N_e) batch by batch."""
        inputs = self.to_input(X.T)
        pieces = []
        for start in range(0, len(inputs), self.batch_size):
            batch = inputs[start:start + self.batch_size]
            pieces.append(self.from_output(self.predict_fn(batch)))
        return np.concatenate(pieces, axis=0).T

import numpy as np
import pytest

from esmda_lib import (LogitBounded, alpha_schedule, esmda_update,
                       gaspari_cohn, run_esmda)


# AI-generated test function.
def test_alpha_schedule_sums_to_one_and_decreases():
    a = alpha_schedule(6, alpha_geo=3)
    assert np.isclose(np.sum(1 / a), 1.0)
    assert np.all(np.diff(a) < 0)            # genES-MDA order: largest first
    assert np.allclose(alpha_schedule(4), 4.0)


# AI-generated test function.
def test_gaspari_cohn_matches_genesmda():
    # genESMDA/Tools/Localization.py formula at d/b = 0, 0.5, 1, 1.5, 2, 3
    d = np.array([0, 0.5, 1, 1.5, 2, 3.0])
    r = gaspari_cohn(d, 1.0)
    assert r[0] == 1.0 and r[-1] == 0.0 and r[-2] == 0.0
    assert np.isclose(r[2], 1/12 - 1/2 + 5/8 + 5/3 - 5 + 4 - 2/3)   # branch 2 at d=b
    assert np.all(np.diff(r) <= 1e-12)


# AI-generated test function.
def test_gaspari_cohn_branches_are_continuous_at_d_equals_b():
    b = 2.0
    branch_1 = (-1/4 + 1/2 + 5/8 - 5/3 + 1)            # Eq. 13, d <= b, at d = b
    branch_2 = (1/12 - 1/2 + 5/8 + 5/3 - 5 + 4 - 2/3)  # Eq. 13, b < d <= 2b, at d = b
    assert np.isclose(branch_1, branch_2)
    just_below = gaspari_cohn(np.array([b - 1e-9]), b)[0]
    just_above = gaspari_cohn(np.array([b + 1e-9]), b)[0]
    assert np.isclose(just_below, just_above, atol=1e-6)


# AI-generated test function.
@pytest.mark.parametrize("n_iter", [1, 4])
def test_linear_gaussian_matches_exact_posterior(n_iter):
    rng = np.random.default_rng(0)
    N_p, m, N_e = 3, 10, 4000
    G = rng.normal(size=(m, N_p))
    m0 = np.array([1.0, -1.0, 0.5])
    Cm = np.diag([1.0, 0.5, 2.0])
    R = 0.1**2 * np.eye(m)
    m_true = rng.multivariate_normal(m0, Cm)
    d = G @ m_true + rng.multivariate_normal(np.zeros(m), R)
    X0 = rng.multivariate_normal(m0, Cm, size=N_e).T

    R_inv, Cm_inv = np.linalg.inv(R), np.linalg.inv(Cm)
    Cpost = np.linalg.inv(G.T @ R_inv @ G + Cm_inv)
    mpost = Cpost @ (G.T @ R_inv @ d + Cm_inv @ m0)

    res = run_esmda(lambda X: G @ X, X0, d, R, n_iter=n_iter,
                    rng=np.random.default_rng(1))
    Xf = res.X_history[-1]
    assert np.allclose(Xf.mean(1), mpost, atol=0.05)
    assert np.allclose(np.cov(Xf), Cpost, atol=0.05)
    assert len(res.X_history) == n_iter + 1 and len(res.Y_history) == n_iter


# AI-generated test function.
def test_update_matches_genesmda_formula():
    rng = np.random.default_rng(3)
    N_p, N_e, m = 5, 7, 4
    X = rng.normal(size=(N_p, N_e))
    Y = rng.normal(size=(m, N_e))
    d_obs = rng.normal(size=m)
    A = rng.normal(size=(m, m))
    R = A @ A.T + np.eye(m)
    eps = rng.normal(size=(m, N_e))
    alpha = 2.5

    # ES_MDA.py lines 105-115, typed inline
    Obs = d_obs.reshape(-1, 1)
    pred, Xprev, ens = Y, X, N_e
    R_corr = alpha * R
    xm = np.atleast_2d(Xprev.mean(1)).T
    ym = np.atleast_2d(pred.mean(1)).T
    Qx = Xprev - xm * np.ones((1, ens))
    Qy = pred - ym * np.ones((1, ens))
    Qxy = Qx @ Qy.T / (ens - 1)
    Qyy = Qy @ Qy.T / (ens - 1)
    Gain = Qxy @ np.linalg.inv(Qyy + R_corr)
    Xnew = Xprev + Gain @ (Obs @ np.ones((1, ens)) + alpha ** (1 / 2) * eps - pred)

    assert np.allclose(esmda_update(X, Y, d_obs, R, alpha, eps), Xnew, atol=1e-12, rtol=0)


# AI-generated test function.
def test_transforms_round_trip_and_bounds():
    t = LogitBounded(2.0, 5.0)
    x = np.array([2.001, 3.5, 4.999])
    assert np.allclose(t.backward(t.forward(x)), x)
    extreme = t.backward(np.array([-50., 50.]))
    assert np.all((extreme >= 2.0) & (extreme <= 5.0))


# AI-generated test function.
def test_update_solves_when_R_zero_and_ne_lt_m():
    # R = 0 with N_e < m is ill-posed; we only require a finite result (no crash)
    rng = np.random.default_rng(4)
    N_p, N_e, m = 4, 10, 30
    X = rng.normal(size=(N_p, N_e))
    Y = rng.normal(size=(m, N_e))
    X_new = esmda_update(X, Y, rng.normal(size=m), np.zeros((m, m)), 1.0,
                         np.zeros((m, N_e)))
    assert X_new.shape == X.shape and np.all(np.isfinite(X_new))


# AI-generated test function.
def test_localisation_nan_gives_one_and_far_gives_zero():
    from esmda_lib import localisation_matrices
    pos_par = np.array([[0.0], [np.nan], [10.0]])
    pos_obs = np.array([[0.0], [1.0]])
    rho_xy, rho_yy = localisation_matrices(pos_par, pos_obs, b=1.0)
    assert rho_xy.shape == (3, 2) and rho_yy.shape == (2, 2)
    assert rho_xy[0, 0] == 1.0 and np.all(rho_xy[1] == 1.0) and np.all(rho_xy[2] == 0.0)

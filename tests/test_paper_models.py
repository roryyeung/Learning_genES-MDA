"""Tests for the Case 1 stand-in routing model."""
import numpy as np

from paper_models.routing import route_and_stage, muskingum

DT = 3600.0
K_S = (3 * 3600.0, 1.5 * 3600.0)
X_MUSK = (0.15, 0.2)
RATING = (0.5, 0.5, 20.0)


def _hydrograph(n_t=200):
    """AI GENERATED FUNCTION - A flood wave on zero base flow that has fully passed by the end."""
    t = np.arange(n_t)
    return 25.0 * np.exp(-((t - 40) / 12.0) ** 2)


# AI-generated test function.
def test_mass_balance_after_the_wave_has_passed():
    q_in = _hydrograph()
    q_trib = np.full(q_in.size, 5.0)
    linear_rating = (1.0, 1.0, 0.0)          # stage = Q, so the output is the discharge itself
    q_out = route_and_stage(q_in, DT, K_S, X_MUSK, q_trib, linear_rating)
    assert abs(q_out.sum() / (q_in.sum() + q_trib.sum()) - 1) < 1e-3


# AI-generated test function.
def test_pulse_peak_comes_later_and_lower():
    q_in = np.zeros(60)
    q_in[10] = 30.0
    q_out = muskingum(q_in, DT, K_S[0], X_MUSK[0])
    assert q_out.argmax() > q_in.argmax()
    assert q_out.max() < q_in.max()


# AI-generated test function.
def test_constant_inflow_gives_constant_stage():
    q_in = np.full(73, 12.0)
    q_trib = np.full(73, 5.0)
    stage = route_and_stage(q_in, DT, K_S, X_MUSK, q_trib, RATING)
    assert np.allclose(stage, stage[0])
    assert np.isclose(stage[0], RATING[2] + RATING[0] * 17.0 ** RATING[1])


# AI-generated test function.
def test_batch_equals_member_by_member():
    rng = np.random.default_rng(0)
    q_batch = 5.0 + 30.0 * rng.random((73, 4))
    q_trib = np.full(73, 5.0)
    batch = route_and_stage(q_batch, DT, K_S, X_MUSK, q_trib, RATING)
    assert batch.shape == (73, 4)
    for j in range(4):
        single = route_and_stage(q_batch[:, j], DT, K_S, X_MUSK, q_trib, RATING)
        assert np.allclose(batch[:, j], single)

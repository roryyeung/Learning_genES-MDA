"""Stand-in for the HEC-RAS model of Case 1 (reverse flow routing), Todaro et al. (2022) Sec. 4.1.

The real model needs HEC-RAS on Windows. This stand-in keeps the same chain of ideas
and is cheap enough to run for every ensemble member:

    Butte Creek inflow -> reach 1 -> + Fall River flow at the junction -> reach 2 -> stage

Each reach is a Muskingum routing (a delay plus some smoothing of the hydrograph).
The stage at the gauge comes from a power-law rating curve h = h0 + a Q^b.
Arrays have one row per hour and, in batch form, one column per ensemble member.
"""
import numpy as np


def muskingum(q_in, dt_s, K_s, x_musk):
    """AI GENERATED FUNCTION - Route a hydrograph through one Muskingum reach.

    q_in: (n_t,) or (n_t, N_e) inflow in m3/s. K_s: storage time of the reach (s).
    x_musk: weighting factor, 0 to 0.5 (0 = pure storage, 0.5 = pure delay).
    Each outflow value is c0 * inflow_now + c1 * inflow_before + c2 * outflow_before,
    with c0 + c1 + c2 = 1. All three are non-negative when K_s * x_musk <= dt_s / 2 and
    K_s * (1 - x_musk) >= dt_s / 2; the outflow is then a weighted average of past values, so it
    stays within the range of the inflow. It still lags the inflow: below it while the inflow rises,
    above it while it falls. The reach starts at steady state (outflow = first inflow).
    """
    denominator = K_s * (1 - x_musk) + 0.5 * dt_s
    c0 = (0.5 * dt_s - K_s * x_musk) / denominator
    c1 = (0.5 * dt_s + K_s * x_musk) / denominator
    c2 = (K_s * (1 - x_musk) - 0.5 * dt_s) / denominator

    q_out = np.zeros_like(q_in, dtype=float)
    q_out[0] = q_in[0]
    for t in range(1, q_in.shape[0]):
        q_out[t] = c0 * q_in[t] + c1 * q_in[t - 1] + c2 * q_out[t - 1]
    return q_out


def route_and_stage(q_in, dt_s, K_s, x_musk, q_tributary, rating):
    """AI GENERATED FUNCTION - Butte Creek inflow to stage at the downstream gauge.

    q_in: (n_t,) or (n_t, N_e) Butte Creek inflow (m3/s).
    K_s, x_musk: pairs (reach 1, reach 2) of Muskingum parameters.
    q_tributary: (n_t,) known Fall River flow added at the junction (m3/s).
    rating: (a, b, h0) with stage h = h0 + a * Q**b, in metres for Q in m3/s.
    Returns the stage with the same shape as q_in (m).
    """
    a, b, h0 = rating
    tributary = q_tributary if q_in.ndim == 1 else q_tributary[:, None]

    q_reach_1 = muskingum(q_in, dt_s, K_s[0], x_musk[0])
    q_total = q_reach_1 + tributary
    q_reach_2 = muskingum(q_total, dt_s, K_s[1], x_musk[1])
    return h0 + a * q_reach_2 ** b

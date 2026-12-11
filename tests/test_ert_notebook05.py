"""Tests of notebook 05's shared set-up (src/ert/notebook05.py), the R2 time ledger and the surrogate on any model.

AI-generated test module. Tests that need the ML_for_ERT_R2 data skip if run12_config.load()
cannot find it (set ERT_R2_REPO).
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from ert import box, mesh, notebook05, run12_config
from ert.cache import cached_forward, timed_forward


class CountingForward:
    """AI GENERATED FUNCTION - A smooth nonlinear forward model u (5, N_e) -> (30, N_e); counts the members it is given."""

    def __init__(self):
        self.members = 0

    def __call__(self, U):
        """AI GENERATED FUNCTION - Count the columns and return a deterministic nonlinear response."""
        self.members += U.shape[1]
        weights = np.linspace(0.5, 2.0, 30)[:, None] * np.arange(1, 6)[None, :] / 5
        return np.sin(weights @ U) + 0.1 * (weights @ U) ** 2


# AI-generated test function.
def test_truth_prior_and_noise_are_fixed_and_inside_the_unit_box():
    u_true, U0 = notebook05.truth_and_prior()
    again_true, again_U0 = notebook05.truth_and_prior()
    assert u_true.shape == (5,) and U0.shape == (5, notebook05.N_E)
    assert np.array_equal(u_true, again_true) and np.array_equal(U0, again_U0)
    assert np.array_equal(u_true, np.random.default_rng(7).uniform(size=5))         # the brief's seed 7
    assert np.all((U0 > 0) & (U0 < 1))
    d = np.zeros(1034)
    noise = notebook05.add_noise(d)
    assert np.array_equal(noise, notebook05.add_noise(d))
    assert abs(noise.std() - notebook05.NOISE_SIGMA) < 0.003
    assert np.array_equal(notebook05.noise_covariance(3), 0.03 ** 2 * np.eye(3))


# AI-generated test function.
def test_replayed_esmda_finds_every_member_in_the_cache(tmp_path):
    # The notebook relies on this: the same calls with the same seeds ask for the very same members.
    _, U0 = notebook05.truth_and_prior()
    forward = CountingForward()
    d_obs = forward(np.full((5, 1), 0.3))[:, 0] + 0.01
    forward.members = 0
    R = 0.01 ** 2 * np.eye(30)
    first = notebook05.run_box_esmda(cached_forward(forward, tmp_path, "toy", chunk_size=4), U0, d_obs, R)
    assert forward.members == notebook05.N_E * notebook05.N_ITER
    replay = notebook05.run_box_esmda(cached_forward(forward, tmp_path, "toy", chunk_size=4), U0, d_obs, R)
    assert forward.members == notebook05.N_E * notebook05.N_ITER                    # nothing ran again
    for X_first, X_replay in zip(first.X_history, replay.X_history):
        assert np.array_equal(X_first, X_replay)
    assert np.all((first.X_history[-1] > 0) & (first.X_history[-1] < 1))           # the logit keeps u in (0, 1)


# AI-generated test function.
def test_timed_forward_adds_runs_and_seconds_to_the_ledger(tmp_path):
    ledger = tmp_path / "ledger.json"
    forward = CountingForward()
    timed = timed_forward(forward, ledger, "stage A")
    cached = cached_forward(timed, tmp_path / "cache", "toy")
    U = np.full((5, 3), 0.5) + np.arange(3) * 0.1
    cached(U)
    cached(U)                                                  # all cached: the ledger must not change
    timed_forward(forward, ledger, "stage B")(U[:, :1])
    entries = json.loads(ledger.read_text())
    assert entries["stage A"]["runs"] == 3 and entries["stage A"]["seconds"] >= 0
    assert entries["stage B"]["runs"] == 1
    assert set(entries) == {"stage A", "stage B"}


# AI-generated test function.
def test_two_box_truth_and_out_of_distribution_members():
    u_two = notebook05.two_box_unit()
    assert u_two.shape == (10,) and np.all((u_two > 0) & (u_two < 1))
    for k, expected in enumerate(notebook05.TWO_BOXES):
        geometry = box.unit_to_box(u_two[5 * k:5 * k + 5, None])
        for key, value in expected.items():
            assert geometry[key][0] == pytest.approx(value)
    x, z = np.meshgrid(np.arange(0.125, 200, 0.25), -np.arange(0.125, 25, 0.25))
    background = pd.DataFrame({"x": x.ravel(), "z": z.ravel(), "resis": 100.0, "log10(resis)": 2.0})
    drawn = notebook05.render_two_boxes(background, u_two)
    assert sorted(np.unique(np.round(drawn["log10(resis)"], 6))) == [2.0, 3.0, 3.3]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                         # the random field must not need clipping
        lenses, fields = notebook05.ood_members()
    assert lenses.shape == (8, notebook05.N_OOD) and fields.shape == (25 * 200, notebook05.N_OOD)
    low, high = notebook05.LENS_PRIOR_200M.bounds().T
    assert np.all((lenses >= low[:, None]) & (lenses <= high[:, None]))
    assert np.array_equal(fields, notebook05.ood_members()[1])


# AI-generated test function.
def test_planned_runs_and_estimate():
    runs = dict(notebook05.planned_runs())
    assert runs["box ES-MDA (R2)"] == 160 and runs["final surrogate ensemble through R2"] == 40
    assert notebook05.estimated_hours(8, n_workers=4, seconds_per_run=1800) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def cfg():
    """AI GENERATED FUNCTION - The Run 12 settings; skips the test if ML_for_ERT_R2's data is not found."""
    try:
        return run12_config.load()
    except FileNotFoundError as error:
        pytest.skip(f"ML_for_ERT_R2 Run 12 data not found ({error}). Set ERT_R2_REPO.")


# AI-generated test function.
def test_surrogate_predicts_any_forward_model_as_it_predicts_boxes(cfg):
    from ert.surrogate import BoxSurrogate
    surrogate_model = BoxSurrogate(cfg)
    _, U0 = notebook05.truth_and_prior()
    U = U0[:, :3]
    background = mesh.background_forward_model(cfg.survey)
    models = [box.render_box(background, U[:, j]) for j in range(3)]
    assert np.array_equal(surrogate_model.predict_forward_models(models), surrogate_model(U))
    # The stored test sample is found again from box_parameters.csv.
    u_stored = notebook05.stored_test_sample_box(cfg, surrogate_model, notebook05.STORED_TEST_SAMPLE)
    assert u_stored.shape == (5,) and np.all((u_stored >= 0) & (u_stored <= 1))


# AI-generated test function.
def test_plot_helpers_place_cells_and_outlines_correctly():
    from ert import lens, plots
    x, z = np.meshgrid(np.arange(0.25, 10, 0.5), -np.arange(0.25, 5, 0.5))       # 10 rows x 20 columns of 0.5 m
    values = x + 100 * z
    image, extent = plots.cell_image(np.append(x.ravel(), 99.0), np.append(z.ravel(), -1.0), np.append(values.ravel(), 7.0),
                                     (0, 10), (0, -5), 0.5)
    assert image.shape == (10, 20) and extent == [0, 10, -5, 0]
    assert np.array_equal(image, values)                         # the cell outside the window is dropped
    params = np.array([20.0, -5.0, 12.0, 3.0, 4.0, 20.0, 1.0, 2.0])
    outline_x, outline_z = plots.lens_outline(params)
    centre_x, centre_z = params[0], params[1]
    just_inside = lens.render(params, centre_x + 0.99 * (outline_x - centre_x), centre_z + 0.99 * (outline_z - centre_z))
    just_outside = lens.render(params, centre_x + 1.01 * (outline_x - centre_x), centre_z + 1.01 * (outline_z - centre_z))
    assert np.all(just_inside == 10.0) and np.all(just_outside == 100.0)
    box_x, box_z = plots.box_outline(np.full(5, 0.5))
    assert box_x.min() == pytest.approx(box.unit_to_box(np.full((5, 1), 0.5))["x_start"][0])
    mask = np.array([[True, False], [True, True]])
    grid = plots.pseudosection_grid(np.array([1.0, 2.0, 3.0]), mask)
    assert np.isnan(grid[0, 1]) and grid[1, 1] == 3.0


# AI-generated test function.
def test_cache_miss_after_filling_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook05, "DONE_FILE", tmp_path / "done.txt")
    forward = notebook05.warn_on_cache_miss(CountingForward(), "stage A")
    U = np.full((5, 2), 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forward(U)                                          # cache not filled yet: R2 runs are expected
    (tmp_path / "done.txt").write_text("filled")
    with pytest.warns(UserWarning, match="stage A: 2 members are not in the filled R2 cache"):
        forward(U)

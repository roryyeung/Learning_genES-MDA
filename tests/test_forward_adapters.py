import sys
from pathlib import Path

import numpy as np
import pytest

from esmda_lib import BatchedModel, ExternalProgramModel, ForwardModelError

FAKE_PROGRAM = Path(__file__).parent / "fixtures" / "fake_program.py"


def write_input(member_dir, params):
    """AI GENERATED FUNCTION - Write the parameter vector to in.txt."""
    (member_dir / "in.txt").write_text(" ".join(str(v) for v in params))


def read_output(member_dir):
    """AI GENERATED FUNCTION - Read the output vector from out.txt."""
    return np.loadtxt(member_dir / "out.txt", ndmin=1)


def make_model(tmp_path, **kwargs):
    """AI GENERATED FUNCTION - Build an ExternalProgramModel around the fake program."""
    template = tmp_path / "template"
    template.mkdir(exist_ok=True)
    return ExternalProgramModel(
        template_dir=template, write_input=write_input,
        cmd=[sys.executable, str(FAKE_PROGRAM)], read_output=read_output,
        work_root=tmp_path / "work", **kwargs)


# AI-generated test function.
def test_external_runs_in_parallel_without_clobbering(tmp_path):
    X = np.random.default_rng(0).normal(size=(4, 16))
    Y = make_model(tmp_path, n_workers=8)(X)
    assert Y.shape == (4, 16)
    assert np.allclose(Y, 2 * X + np.arange(16))


# AI-generated test function.
def test_external_failure_lists_members(tmp_path, monkeypatch):
    monkeypatch.setenv("FAIL_MEMBERS", "3,7")
    X = np.ones((2, 10))
    with pytest.raises(ForwardModelError) as err:
        make_model(tmp_path)(X)
    message = str(err.value)
    assert "member 3" in message and "member 7" in message
    assert "member 5" not in message
    assert "fake failure for member 3" in message


# AI-generated test function.
def test_external_cmd_prefix_is_prepended(tmp_path):
    template = tmp_path / "template"
    template.mkdir()
    model = ExternalProgramModel(
        template_dir=template, write_input=write_input,
        cmd=[str(FAKE_PROGRAM)], read_output=read_output,
        work_root=tmp_path / "work", cmd_prefix=[sys.executable])
    X = np.ones((2, 3))
    assert np.allclose(model(X), 2 * X + np.arange(3))


# AI-generated test function.
def test_external_check_failure_counts_as_member_failure(tmp_path):
    def check(member_dir, completed):
        """AI GENERATED FUNCTION - Reject member 2."""
        if member_dir.name.endswith("0002"):
            raise ValueError("did not end normally")
    with pytest.raises(ForwardModelError, match="member 2"):
        make_model(tmp_path, check=check)(np.ones((2, 4)))


# AI-generated test function.
def test_external_reuses_member_dirs_and_reflects_new_X(tmp_path):
    model = make_model(tmp_path)
    X1, X2 = np.ones((2, 4)), np.full((2, 4), 5.0)
    assert np.allclose(model(X1), 2 * X1 + np.arange(4))
    assert np.allclose(model(X2), 2 * X2 + np.arange(4))


# AI-generated test function.
def test_external_stale_output_is_cleared(tmp_path, monkeypatch):
    model = make_model(tmp_path, clear_before_run=["out.txt"])
    X = np.ones((2, 4))
    model(X)                                       # first call leaves out.txt behind
    monkeypatch.setenv("SKIP_WRITE_MEMBERS", "2")  # member 2 now exits 0, writes nothing
    with pytest.raises(ForwardModelError, match="member 2"):
        model(X)


# AI-generated test function.
def test_batched_model_splits_batches_and_preserves_order():
    calls = []

    def predict_fn(batch):
        """AI GENERATED FUNCTION - Count calls and scale the batch by 10."""
        calls.append(len(batch))
        return batch * 10

    model = BatchedModel(predict_fn, to_input=lambda XT: XT,
                         from_output=lambda out: out, batch_size=3)
    X = np.arange(30, dtype=float).reshape(3, 10)
    Y = model(X)
    assert len(calls) == 4
    assert np.allclose(Y, X * 10)

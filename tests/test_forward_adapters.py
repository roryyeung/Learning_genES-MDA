import sys
from pathlib import Path

import numpy as np
import pytest

from esmda_lib import BatchedModel, ExternalProgramModel, ForwardModelError

FAKE_PROGRAM = Path(__file__).parent / "fixtures" / "fake_program.py"


def write_input(member_dir, params):
    (member_dir / "in.txt").write_text(" ".join(str(v) for v in params))


def read_output(member_dir):
    return np.loadtxt(member_dir / "out.txt", ndmin=1)


def make_model(tmp_path, **kwargs):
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
        if member_dir.name.endswith("0002"):
            raise ValueError("did not end normally")
    with pytest.raises(ForwardModelError, match="member 2"):
        make_model(tmp_path, check=check)(np.ones((2, 4)))


# AI-generated test function.
def test_batched_model_splits_batches_and_preserves_order():
    calls = []

    def predict_fn(batch):
        calls.append(len(batch))
        return batch * 10

    model = BatchedModel(predict_fn, to_input=lambda XT: XT,
                         from_output=lambda out: out, batch_size=3)
    X = np.arange(30, dtype=float).reshape(3, 10)
    Y = model(X)
    assert len(calls) == 4
    assert np.allclose(Y, X * 10)

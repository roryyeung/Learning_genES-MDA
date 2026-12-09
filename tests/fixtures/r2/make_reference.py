"""AI-generated script that regenerates the stored R2 reference case in plpl_small/.

REVIEW: This whole file is AI generated.

Run from the repository root:

    python tests/fixtures/r2/make_reference.py

Only regenerate when the mesh geometry, electrode placement or R2 binary is changed
on purpose (for example after fixing the pole-pole electrode off-by-one). Record why
in the commit message, because test_r2_solver.py compares new runs against these files.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]

from R2_library.utilities import run_r2  # noqa: E402
from r2_test_utils import REFERENCE_DIR, REFERENCE_FILES, build_reference_case  # noqa: E402


def main() -> None:
    """AI GENERATED FUNCTION - Build the reference case, run R2 and copy inputs and R2_forward.dat."""
    with tempfile.TemporaryDirectory() as tmp:
        _, protocol = build_reference_case(tmp)
        run_r2(tmp, expected_measurements=len(protocol))
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        for name in (*REFERENCE_FILES, "R2_forward.dat"):
            shutil.copy(Path(tmp) / name, REFERENCE_DIR / name)
    print(f"Reference case written to {REFERENCE_DIR}")


if __name__ == "__main__":
    main()

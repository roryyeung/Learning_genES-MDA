"""A disk cache for forward-model runs: one .npy file per ensemble member.

R2 runs take seconds to minutes each, so a member that has been run before is read back instead
of run again. The file name is the SHA-1 of the member's parameters (as float64 bytes) and
key_extra, a string naming everything else the output depends on (survey, mesh, data vector).

timed_forward keeps a small JSON ledger of how many runs a forward model really made and how long
they took, so a notebook that reads its runs from the cache can still report what they cost.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def write_atomically(path, array):
    """AI GENERATED FUNCTION - np.save to a temporary name, then rename; the temporary file is removed on failure."""
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as file:
            np.save(file, array)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cached_forward(forward, cache_dir, key_extra, chunk_size=None):
    """AI GENERATED FUNCTION - Wrap forward(X (N_p, N_e)) -> Y (m, N_e) so each member is run only once.

    cache_dir/<sha1(params.tobytes() + key_extra)>.npy holds one member's output. key_extra must
    identify the forward model (e.g. "small_survey|lens|ln_rho_a"), so two forward models never
    share an entry. Only the uncached members are passed to forward, in one call; outputs come
    back in the original column order. Each file is written to a temporary name and renamed, so an
    interrupted run never leaves a half-written entry.

    chunk_size: if set, forward is called on the uncached members in chunks of this size and each
    chunk is cached as soon as it returns, so a failure loses at most one chunk. A failing chunk
    caches nothing and its error propagates; a re-run then only runs the members not yet cached.
    A chunk whose output is not a finite (m, chunk) array raises ValueError and caches nothing.
    """
    cache_dir = Path(cache_dir)

    def run(X):
        """AI GENERATED FUNCTION - Y (m, N_e) for X (N_p, N_e), running forward only on new members."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        paths = [cache_dir / (hashlib.sha1(np.ascontiguousarray(X[:, j], dtype=np.float64).tobytes()
                                           + key_extra.encode()).hexdigest() + ".npy")
                 for j in range(X.shape[1])]
        new = [j for j, path in enumerate(paths) if not path.exists()]
        outputs = {}
        step = chunk_size or max(len(new), 1)
        for start in range(0, len(new), step):
            chunk = new[start:start + step]
            Y_new = np.asarray(forward(X[:, chunk]), dtype=float)
            if Y_new.ndim != 2 or Y_new.shape[1] != len(chunk) or not np.all(np.isfinite(Y_new)):
                raise ValueError(f"forward returned a non-finite or mis-shaped output {Y_new.shape} for members {chunk}; "
                                 "nothing cached for this chunk")
            for k, j in enumerate(chunk):
                write_atomically(paths[j], Y_new[:, k])
                outputs[j] = Y_new[:, k]
        return np.column_stack([outputs[j] if j in outputs else np.load(paths[j]) for j in range(X.shape[1])])

    return run


def timed_forward(forward, ledger_path, name):
    """AI GENERATED FUNCTION - Wrap forward so each call adds its member count and wall time to a JSON ledger.

    ledger_path holds {name: {"runs": ..., "seconds": ...}}; entries accumulate over calls and
    sessions. Put it inside cached_forward (cached_forward(timed_forward(r2, ...), ...)), so only
    the members that really run are counted.
    """
    ledger_path = Path(ledger_path)

    def run(X):
        """AI GENERATED FUNCTION - forward(X), then add X.shape[1] runs and the seconds taken to entry `name`."""
        start = time.perf_counter()
        Y = forward(X)
        seconds = time.perf_counter() - start
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        entry = ledger.setdefault(name, {"runs": 0, "seconds": 0.0})
        entry["runs"] += X.shape[1]
        entry["seconds"] += seconds
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(ledger, indent=1))
        return Y

    return run

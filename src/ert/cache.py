"""A disk cache for forward-model runs: one .npy file per ensemble member.

R2 runs take seconds to minutes each, so a member that has been run before is read back instead
of run again. The file name is the SHA-1 of the member's parameters (as float64 bytes) and
key_extra, a string naming everything else the output depends on (survey, mesh, data vector).
"""
import hashlib
import os
from pathlib import Path

import numpy as np


def cached_forward(forward, cache_dir, key_extra):
    """AI GENERATED FUNCTION - Wrap forward(X (N_p, N_e)) -> Y (m, N_e) so each member is run only once.

    cache_dir/<sha1(params.tobytes() + key_extra)>.npy holds one member's output. key_extra must
    identify the forward model (e.g. "small_survey|lens|ln_rho_a"), so two forward models never
    share an entry. Only the uncached members are passed to forward, in one call; outputs come
    back in the original column order. Each file is written to a temporary name and renamed, so an
    interrupted run never leaves a half-written entry.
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
        if new:
            Y_new = forward(X[:, new])
            for k, j in enumerate(new):
                temporary = paths[j].with_name(f"{paths[j].stem}.{os.getpid()}.tmp")
                with open(temporary, "wb") as file:
                    np.save(file, Y_new[:, k])
                os.replace(temporary, paths[j])
                outputs[j] = Y_new[:, k]
        return np.column_stack([outputs[j] if j in outputs else np.load(paths[j]) for j in range(X.shape[1])])

    return run

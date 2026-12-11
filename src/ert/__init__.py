"""ERT with R2 and the DNN_Tuned surrogate: parameterisations, the R2 member runner and the surrogate adapter.

Modules:
    run12_config  settings and file paths of the surrogate's training run (ML_for_ERT_R2, Run 12)
    box           the buried-box parameters u (5, N_e) in (0, 1) and how a box is drawn on the mesh
    mesh          the Run 10 R2 mesh and its 100 ohm.m forward model (one R2 run, cached)
    lens          the clay-lens parameters (8) and how a lens is drawn on the mesh
    pixel         the pixel grid, its Gaussian-random-field prior and block positions
    r2_member     MeshR2 (any parameterisation) and BoxR2: one R2 run per ensemble member
    cache         cached_forward: each member's output stored on disk, run once
    surrogate     the data vector (ln rho_a on 1034 cells) and BoxSurrogate (DNN_Tuned)
    notebook05    notebook 05's settings, seeds and cached R2 runs (shared with notebooks/05b_run_r2_box_ensembles.py)
    plots         small plotting helpers of notebook 05
"""

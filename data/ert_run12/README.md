# data/ert_run12: the DNN_Tuned surrogate (Training Run 12) and its test data

Copied from the ML_for_ERT_R2 repo so that this repo runs without it. Files were copied on 2026-12-11 by
`copy_from_ml_for_ert_r2.py` (this folder), which can repeat the copy. Source branch for all files:
`Claude-Assisted-Mixup-PCA-and-model-fixes` (commit af29c2e3fb423cebf4f37efec42bab8a62104b83, the commit the
Run 10 / Run 12 processing code in `src/ML_library/processing_run12.py` was copied from). Paths below are
relative to the ML_for_ERT_R2 repo root.

Run 12 trained on the data of Training Run 10, copied unchanged into the Run 12 folder, so the normalisation
file is Run 10's.

| file here | source path | sha256 of the file here |
|---|---|---|
| `normalization_params.npz` | `data/261103_Training_Run_10/training_data_processing/normalization_params.npz` | `3e0b3989de5e8484223acc5b402fa25bdf04f77ad1a4f0036884ea21572dc4c8` |
| `20261203_182738_DNN_Tuned.keras` (74 MB) | `data/261203_Training_Run_12/ml_models/DNN_Tuned/20261203_182738_DNN_Tuned.keras` | `1974aa71ffa09444e7a99099abf1c718eaef4fb72331fb3619a3e826d92d6633` |
| `box_parameters.csv` | `data/261203_Training_Run_12/training_data/box_parameters.csv` | `01850f3f822db14636e5586ac70ee8032d218b4dcdc17d244f6f1ddb46a6c875` |
| `mesh_positions.npy` | `data/261203_Training_Run_12/training_data_processing/mesh_positions.npy` | `96ee37663559584f62fb86fb10b7f6c6e8b2e92a257335ecc4b401a7afbf7dfb` |
| `DNN_Tuned_predictions.npy` | `data/261203_Training_Run_12/ml_models/DNN_Tuned/DNN_Tuned_predictions/DNN_Tuned_predictions.npy` (tracked on the branch, not in the working tree; taken with `git show`, blob 11cef19a) | `470be60bbb6bbb5d02d8e7c30ff4f91491257be3eedc49c23967d4d74dc6c7dc` |
| `x_test_normalized_gridded.npz` | `data/261203_Training_Run_12/training_data_processing/x_test_normalized_gridded.npy` (531 MB) | `e68dc9f4415263083b68e14f05c298d2eebee12af1db4f82b2bde63936578588` |
| `Y_test_normalized_gridded.npz` | `data/261203_Training_Run_12/training_data_processing/Y_test_normalized_gridded.npy` (12 MB) | `e7c9202b8ae52f8539e6de2019e28b3f9b5943a58c38f66f3876acc2ce4dde3f` |

The two `.npz` files are a lossless re-save of the source `.npy` arrays with `np.savez_compressed` (keys `x_test`
and `Y_test`; float64, shapes (750, 107, 827, 1) and (750, 45, 44, 1)). The copy script asserts that dtype and
values equal the source. All other files are byte-for-byte copies.

The `.keras` file is 74 MB: under GitHub's 100 MB limit, but GitHub warns about files over 50 MB.

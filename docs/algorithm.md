# CAST-LP Algorithm Map


## Stage 1: Initialization

Implemented by `CAST_LP_Clustering._stage1_initialization`.

Inputs:

- feature matrix `X`
- full labels `y_full`, used only to sample a small labeled subset and generate constraints
- optional precomputed kernel matrix and squared-distance matrix

Outputs:

- base RBF kernel `K`
- sparse constraint indicator matrix `Z`
- initial medoid indices

Supported constraint types:

- `means`
- `demeans`
- `medoids`
- `pairwise`

## Stage 2: Kernel Learning

Implemented by `CAST_LP_Clustering._stage2_kernel_update_implicit`.

The implementation computes:

```text
G = Z^T K Z
```

Then it decomposes `G`, solves a linear program over the active eigenspace, and returns low-rank update components:

```text
K' = K + B D B^T
```

The full updated kernel is not materialized during clustering.

## Stage 3: Kernel K-means

Implemented by `CAST_LP_Clustering._stage3_clustering_implicit`.

Distances to medoids or centroids are computed using the implicit kernel update. This avoids storing the full `K'` matrix and makes the code easier to profile.

## Reproducibility Checklist

- Set `random_state`.
- Record `constraint_type`, `proportion`, `gamma`, `soft_margin_C`, and `active_r`.
- Save `execution_times_`, `n_ml_`, `n_cl_`, `r_`, and `lp_obj_val_`.
- Use `scripts/run_openml.py` for command-line runs.

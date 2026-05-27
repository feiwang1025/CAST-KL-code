# CAST-LP Clustering

Research code for the CAST-LP clustering implementation.

CAST-LP is a semi-supervised kernel clustering algorithm. It uses a small labeled subset to build constraint indicators, learns a kernel update through linear programming, and then performs kernel k-means with implicit low-rank distance computation.

## Repository Layout

```text
KL-3-paper-code/
├── configs/                 # Reproducible experiment settings
├── data/                    # Local datasets or cached OpenML data
├── docs/                    # Algorithm notes and release documentation
├── examples/                # Minimal runnable examples
├── legacy/                  # Original submitted files, unchanged
├── notebooks/               # Original experiment notebook
├── results/                 # Experiment outputs
├── scripts/                 # Command-line experiment runners
├── src/cast_lp_clustering/  # Reusable Python package
└── tests/                   # Smoke tests
```

## Installation

```bash
cd KL-3-paper-code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Quick Start

```python
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from cast_lp_clustering import CAST_LP_Clustering


X, y = make_blobs(n_samples=500, centers=3, random_state=42)

model = CAST_LP_Clustering(
    proportion=0.1,
    constraint_type="means",
    n_clusters=3,
    random_state=42,
)

labels = model.fit_predict(X, y)
print("ARI:", adjusted_rand_score(y, labels))
print(model.execution_times_)
```

Run the packaged example:

```bash
python examples/quickstart.py
```

## Reproducing OpenML-style Experiments

The runner expects datasets available from OpenML and writes CSV summaries to `results/`.

```bash
python scripts/run_openml.py --dataset iris --n-clusters 3 --proportion 0.1 --constraint-type means
```

Useful options:

- `--constraint-type`: `means`, `demeans`, `medoids`, or `pairwise`
- `--normalize`: `standard`, `minmax`, or `none`
- `--active-r`: optional low-rank active subspace dimension
- `--soft-margin-c`: optional soft-margin value for cannot-link relaxation
- `--gamma`: the default value is used if not specified, but it often needs dataset-specific tuning. Reference settings for some datasets are available in `notebooks/Experiments.ipynb`.

## Algorithm Stages

1. **Initialization**: sample labeled points, build constraint indicator matrix `Z`, compute the RBF kernel, and initialize class medoids.
2. **Kernel learning**: compute `G = Z^T K Z`, decompose the constraint subspace, and solve a linear program for kernel update weights.
3. **Clustering**: run kernel k-means using the implicit updated kernel `K' = K + B D B^T`.

See [docs/algorithm.md](docs/algorithm.md) for a more detailed implementation map.

## Citation

Fei Wang, Le Li, and Pasi Fränti. 2026. Constraint-Aligned Subspace Transformation for Scalable Kernel Metric Learning in Clustering. In *Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '26), August 09--13, 2026, Jeju Island, Republic of Korea*. ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3770855.3818171

The code is released under the MIT License.



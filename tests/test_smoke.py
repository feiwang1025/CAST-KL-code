from sklearn.datasets import make_blobs

from cast_lp_clustering import CAST_LP_Clustering


def test_cast_lp_smoke():
    X, y = make_blobs(n_samples=60, centers=3, random_state=0)
    model = CAST_LP_Clustering(
        proportion=0.2,
        constraint_type="means",
        n_clusters=3,
        max_iter=5,
        random_state=0,
    )
    labels = model.fit_predict(X, y)
    assert labels.shape == (60,)
    assert len(set(labels.tolist())) <= 3

from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from cast_lp_clustering import CAST_LP_Clustering, cluster_accuracy


def main():
    X, y = make_blobs(
        n_samples=500,
        centers=3,
        cluster_std=1.6,
        random_state=42,
    )

    model = CAST_LP_Clustering(
        proportion=0.1,
        constraint_type="means",
        n_clusters=3,
        max_iter=50,
        random_state=42,
    )
    labels = model.fit_predict(X, y)

    print(f"ACC: {cluster_accuracy(labels, y):.4f}")
    print(f"ARI: {adjusted_rand_score(y, labels):.4f}")
    print(f"NMI: {normalized_mutual_info_score(y, labels):.4f}")
    print("Execution times:", model.execution_times_)


if __name__ == "__main__":
    main()

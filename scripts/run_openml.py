import argparse
import csv
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from cast_lp_clustering import CAST_LP_Clustering, cluster_accuracy, load_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Run CAST-LP clustering on an OpenML dataset.")
    parser.add_argument("--dataset", default="iris", help="OpenML dataset name.")
    parser.add_argument("--normalize", default="standard", choices=["standard", "minmax", "none"])
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--proportion", type=float, default=0.1)
    parser.add_argument(
        "--constraint-type",
        default="means",
        choices=["means", "demeans", "medoids", "pairwise"],
    )
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--soft-margin-c", type=float, default=None)
    parser.add_argument("--active-r", type=int, default=None)
    parser.add_argument("--output", default="results/openml_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    X, y = load_dataset(args.dataset, normalize_type=args.normalize)

    model = CAST_LP_Clustering(
        proportion=args.proportion,
        constraint_type=args.constraint_type,
        gamma=args.gamma,
        n_clusters=args.n_clusters,
        max_iter=args.max_iter,
        random_state=args.random_state,
        soft_margin_C=args.soft_margin_c,
        active_r=args.active_r,
    )
    labels = model.fit_predict(X, y)

    row = {
        "dataset": args.dataset,
        "normalize": args.normalize,
        "n_clusters": args.n_clusters,
        "proportion": args.proportion,
        "constraint_type": args.constraint_type,
        "random_state": args.random_state,
        "acc": cluster_accuracy(labels, y),
        "ari": adjusted_rand_score(y, labels),
        "nmi": normalized_mutual_info_score(y, labels),
        "n_ml": getattr(model, "n_ml_", None),
        "n_cl": getattr(model, "n_cl_", None),
        "rank": getattr(model, "r_", None),
        "lp_obj_val": getattr(model, "lp_obj_val_", None),
        **{f"time_{k}": v for k, v in model.execution_times_.items()},
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(row)
    print(f"Saved result to {output}")


if __name__ == "__main__":
    main()

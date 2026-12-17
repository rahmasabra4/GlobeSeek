
from evaluate import (
    QUERIES,
    load_data,
    bm25_search,
    calculate_metrics
)


def run_optimization():

    documents, inverted_index, vectors = load_data()

    settings = [
        {"name": "Setting 1", "k1": 1.2, "b": 0.75},
        {"name": "Setting 2", "k1": 1.5, "b": 0.75},
        {"name": "Setting 3", "k1": 2.0, "b": 0.50}
    ]

    print("\nBM25 OPTIMIZATION RESULTS")
    print("=" * 55)

    for setting in settings:

        all_metrics = []

        print(
            f"\n{setting['name']} "
            f"(k1={setting['k1']}, b={setting['b']})"
        )

        for query, relevant_ids in QUERIES.items():

            results = bm25_search(
                query,
                documents,
                inverted_index,
                k1=setting["k1"],
                b=setting["b"]
            )

            metrics = calculate_metrics(
                results,
                relevant_ids
            )

            all_metrics.append(metrics)

        for metric in [
            "Precision@10",
            "Recall@10",
            "P@5",
            "AP",
            "RR"
        ]:

            average = sum(
                result[metric] for result in all_metrics
            ) / len(all_metrics)

            print(f"{metric}: {average:.4f}")


if __name__ == "__main__":
    run_optimization()

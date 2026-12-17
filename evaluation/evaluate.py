
import json
import math
import sys

from pathlib import Path
from collections import Counter

sys.path.append(str(Path(__file__).resolve().parent.parent))

from preprocessing.preprocess import preprocess_text


DATA_DIR = Path("data")

# Relevant document IDs for each query
QUERIES = {
    "Paris attractions": [
        0, 3, 6, 7, 23, 25, 28, 30, 32, 46,
        52, 61, 65, 69, 85, 86, 92, 93, 101, 117, 121
    ],

    "UNESCO World Heritage sites": [
        1, 90, 131, 132, 133, 134, 135, 136, 137,
        138, 139, 140, 142, 143, 144, 145, 146,
        148, 149, 150, 151, 152, 153, 154, 156,
        157, 158, 159, 160
    ],

    "Germany travel destinations": [
        4, 9, 10, 11, 12, 14, 42, 70, 71, 74, 91, 96, 102, 122
    ],

    "France travel destinations": [
        0, 3, 6, 7, 8, 13, 17, 18, 19, 20, 22,
        23, 24, 25, 26, 28, 29, 30, 32, 34, 35,
        36, 38, 41, 44, 45, 46, 48, 49, 52, 53,
        54, 56, 57, 60, 61, 64, 65, 67, 69, 76,
        77, 78, 81, 82, 85, 86, 92, 93, 94, 97,
        101, 103, 104, 105, 107, 109, 112, 113,
        115, 117, 118, 121, 123, 124, 125, 127, 128, 129
    ],

    "Rail travel in Europe": [33, 88, 100, 108, 120],

    "Tokyo Japan travel": [31],

    "Mexico tourist attractions": [2, 134, 138, 150],

    "Spain travel heritage": [16, 131],

    "Switzerland travel destinations": [40, 55, 58, 66, 72, 75],

    "Italy historic attractions": [21, 110, 132, 136, 157]
}


def load_data():
    with open(DATA_DIR / "documents.json", encoding="utf-8") as f:
        documents = json.load(f)

    with open(DATA_DIR / "inverted_index.json", encoding="utf-8") as f:
        inverted_index = json.load(f)

    with open(DATA_DIR / "tfidf_vectors.json", encoding="utf-8") as f:
        tfidf_vectors = json.load(f)

    return documents, inverted_index, tfidf_vectors


def cosine_similarity(query_vector, document_vector):

    dot_product = sum(
        query_vector.get(word, 0) * document_vector.get(word, 0)
        for word in query_vector
    )

    query_norm = math.sqrt(
        sum(value ** 2 for value in query_vector.values())
    )

    document_norm = math.sqrt(
        sum(value ** 2 for value in document_vector.values())
    )

    if query_norm == 0 or document_norm == 0:
        return 0

    return dot_product / (query_norm * document_norm)


def tfidf_search(query, documents, inverted_index, vectors):

    total_documents = len(documents)
    query_tokens = preprocess_text(query)
    query_counts = Counter(query_tokens)

    query_vector = {}

    for word, tf in query_counts.items():

        if word not in inverted_index:
            continue

        df = len(inverted_index[word])
        idf = math.log10(total_documents / df)

        query_vector[word] = (1 + math.log10(tf)) * idf

    results = []

    for doc_id in range(total_documents):

        document_vector = vectors.get(str(doc_id), {})

        score = cosine_similarity(
            query_vector,
            document_vector
        )

        if score > 0:
            results.append((doc_id, score))

    return sorted(results, key=lambda x: x[1], reverse=True)


def bm25_search(query, documents, inverted_index, k1=1.5, b=0.75):
    total_documents = len(documents)
    query_tokens = preprocess_text(query)

    document_tokens = [
        doc.get("tokens", [])
        for doc in load_processed_documents()
    ]

    document_lengths = [
        len(tokens) for tokens in document_tokens
    ]

    avgdl = sum(document_lengths) / total_documents


    results = []

    for doc_id, tokens in enumerate(document_tokens):

        frequencies = Counter(tokens)
        score = 0
        dl = document_lengths[doc_id]

        for word in query_tokens:

            if word not in inverted_index:
                continue

            tf = frequencies[word]
            df = len(inverted_index[word])

            idf = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )

            numerator = tf * (k1 + 1)

            denominator = tf + k1 * (
                1 - b + b * dl / avgdl
            )

            if tf > 0:
                score += idf * numerator / denominator

        if score > 0:
            results.append((doc_id, score))

    return sorted(results, key=lambda x: x[1], reverse=True)


def load_processed_documents():

    with open(
        DATA_DIR / "processed_documents.json",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def calculate_metrics(ranked_results, relevant_ids):

    relevant_ids = set(relevant_ids)

    retrieved_ids = [
        doc_id for doc_id, score in ranked_results
    ]

    top_10 = retrieved_ids[:10]
    top_5 = retrieved_ids[:5]

    relevant_retrieved = sum(
        1 for doc_id in top_10
        if doc_id in relevant_ids
    )

    precision = (
        relevant_retrieved / len(top_10)
        if top_10 else 0
    )

    recall = (
        relevant_retrieved / len(relevant_ids)
        if relevant_ids else 0
    )

    precision_at_5 = (
        sum(1 for doc_id in top_5 if doc_id in relevant_ids) / 5
    )

    # Average Precision
    hits = 0
    precision_sum = 0

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank

    average_precision = (
        precision_sum / len(relevant_ids)
        if relevant_ids else 0
    )

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return {
        "Precision@10": precision,
        "Recall@10": recall,
        "P@5": precision_at_5,
        "AP": average_precision,
        "RR": reciprocal_rank
    }


def evaluate_method(method_name, search_function, documents,
                    inverted_index, vectors):

    all_metrics = []

    print("\n", "=" * 55)
    print(method_name)
    print("=" * 55)

    for query, relevant_ids in QUERIES.items():

        ranked_results = search_function(
            query,
            documents,
            inverted_index,
            vectors
        ) if method_name == "TF-IDF" else search_function(
            query,
            documents,
            inverted_index
        )

        metrics = calculate_metrics(
            ranked_results,
            relevant_ids
        )

        all_metrics.append(metrics)

        print("\nQuery:", query)
        print("Precision@10:", round(metrics["Precision@10"], 4))
        print("Recall@10:", round(metrics["Recall@10"], 4))
        print("P@5:", round(metrics["P@5"], 4))
        print("AP:", round(metrics["AP"], 4))
        print("RR:", round(metrics["RR"], 4))

    print("\n---------- FINAL AVERAGES ----------")

    for metric in all_metrics[0]:

        average = sum(
            result[metric] for result in all_metrics
        ) / len(all_metrics)

        print(metric + ":", round(average, 4))


def main():

    documents, inverted_index, vectors = load_data()

    print("Total documents:", len(documents))
    print("Total queries:", len(QUERIES))

    evaluate_method(
        "TF-IDF",
        tfidf_search,
        documents,
        inverted_index,
        vectors
    )

    evaluate_method(
        "BM25",
        bm25_search,
        documents,
        inverted_index,
        vectors
    )


if __name__ == "__main__":
    main()

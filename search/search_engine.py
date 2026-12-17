import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import math

from pathlib import Path
from collections import Counter
from preprocessing.preprocess import preprocess_text


DOCUMENTS_FILE = Path("data/documents.json")
INDEX_FILE = Path("data/inverted_index.json")
VECTORS_FILE = Path("data/tfidf_vectors.json")


def calculate_query_vector(query, inverted_index, total_documents):
    tokens = preprocess_text(query)
    query_counts = Counter(tokens)

    query_vector = {}

    for word, tf in query_counts.items():

        if word not in inverted_index:
            continue

        df = len(inverted_index[word])

        idf = math.log10(total_documents / df)

        tf_weight = 1 + math.log10(tf)

        query_vector[word] = tf_weight * idf

    return query_vector


def cosine_similarity(query_vector, document_vector):

    dot_product = sum(
        query_vector[word] * document_vector.get(word, 0)
        for word in query_vector
    )

    query_magnitude = math.sqrt(
        sum(value ** 2 for value in query_vector.values())
    )

    document_magnitude = math.sqrt(
        sum(value ** 2 for value in document_vector.values())
    )

    if query_magnitude == 0 or document_magnitude == 0:
        return 0

    return dot_product / (
        query_magnitude * document_magnitude
    )


def search(query):

    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    with open(INDEX_FILE, "r", encoding="utf-8") as file:
        inverted_index = json.load(file)

    with open(VECTORS_FILE, "r", encoding="utf-8") as file:
        vectors = json.load(file)

    total_documents = len(documents)

    query_vector = calculate_query_vector(
        query,
        inverted_index,
        total_documents
    )

    results = []

    for doc_id, document in enumerate(documents):

        document_vector = vectors.get(str(doc_id), {})

        score = cosine_similarity(
            query_vector,
            document_vector
        )

        if score > 0:
            results.append({
                "title": document["title"],
                "url": document["url"],
                "score": round(score, 4),
                "snippet": document.get("description", "")
                    or document.get("content", "")[:250]
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


if __name__ == "__main__":

    query = input("Enter your search query: ")

    results = search(query)

    print("\nSearch Results:\n")

    for rank, result in enumerate(results[:10], start=1):

        print(f"Rank: {rank}")
        print("Title:", result["title"])
        print("Score:", result["score"])
        print("URL:", result["url"])
        print("Snippet:", result["snippet"][:200])
        print("-" * 60)

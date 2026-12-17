
import json
import math
from pathlib import Path

INDEX_FILE = Path("data/inverted_index.json")
DOCUMENTS_FILE = Path("data/processed_documents.json")
OUTPUT_FILE = Path("data/tfidf_vectors.json")


def calculate_tfidf(inverted_index, total_documents):
    tfidf_vectors = {}

    for word, documents in inverted_index.items():
        df = len(documents)
        idf = math.log10(total_documents / df)

        for doc_id, tf in documents.items():
            tf_weight = 1 + math.log10(tf)
            tfidf = tf_weight * idf

            doc_id = str(doc_id)

            if doc_id not in tfidf_vectors:
                tfidf_vectors[doc_id] = {}

            tfidf_vectors[doc_id][word] = round(tfidf, 6)

    return tfidf_vectors


def main():
    with open(INDEX_FILE, "r", encoding="utf-8") as file:
        inverted_index = json.load(file)

    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as file:
        total_documents = len(json.load(file))

    vectors = calculate_tfidf(inverted_index, total_documents)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(vectors, file, ensure_ascii=False, indent=4)

    print("TF-IDF calculated successfully!")
    print("Total documents:", total_documents)
    print("Documents with vectors:", len(vectors))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

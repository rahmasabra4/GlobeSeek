
import json
from pathlib import Path
from collections import defaultdict


INPUT_FILE = Path("data/processed_documents.json")
OUTPUT_FILE = Path("data/inverted_index.json")


def build_inverted_index(documents):
    inverted_index = defaultdict(dict)

    for doc_id, document in enumerate(documents):
        tokens = document.get("tokens", [])

        for word in tokens:
            if word not in inverted_index:
                inverted_index[word] = {}

            inverted_index[word][doc_id] = (
                inverted_index[word].get(doc_id, 0) + 1
            )

    return dict(inverted_index)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    index = build_inverted_index(documents)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(index, file, ensure_ascii=False, indent=4)

    print("Inverted Index created successfully!")
    print("Total documents:", len(documents))
    print("Unique terms:", len(index))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

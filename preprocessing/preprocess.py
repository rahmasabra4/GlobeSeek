
import json
import re
import nltk
from functools import lru_cache

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# تحديد مسار المشروع الرئيسي
BASE_DIR = Path(__file__).resolve().parent.parent

# تحديد مكان ملفات NLTK
nltk.data.path.insert(0, str(BASE_DIR / "nltk_data"))


INPUT_FILE = Path("data/documents.json")
OUTPUT_FILE = Path("data/processed_documents.json")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
stem = lru_cache(maxsize=200_000)(stemmer.stem)


def preprocess_text(text):
    # 1. Lowercasing
    text = text.lower()

    # 2. Tokenization
    tokens = re.findall(r"[^\W\d_]+", text)

    # 3. Stop Words Removal
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # 4. Stemming
    tokens = [
        stem(word)
        for word in tokens
    ]

    return tokens


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    processed_documents = []

    for document in documents:
        text = (
            document.get("title", "") + " " +
            document.get("description", "") + " " +
            document.get("content", "")
        )

        processed = document.copy()
        processed["tokens"] = preprocess_text(text)

        processed_documents.append(processed)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            processed_documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Preprocessing completed!")
    print("Processed documents:", len(processed_documents))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

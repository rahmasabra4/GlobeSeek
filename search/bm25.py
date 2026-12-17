
import sys
import re
import json
import math
import unicodedata

from pathlib import Path
from collections import Counter

sys.path.append(str(Path(__file__).resolve().parent.parent))

from preprocessing.preprocess import preprocess_text


DOCUMENTS_FILE = Path("data/documents.json")

QUERY_NOISE = {
    "get", "around", "using", "best", "main",
    "famous", "tourist", "visit", "show", "list",
    "find", "recommend"
}

ENTITY_NOISE = {
    "what", "which", "where", "who", "how",
    "why", "when", "best", "top", "main",
    "famous", "show", "list", "find", "recommend"
}

MUSEUM_INDICATORS = {
    "museum", "museums", "musee",
    "gallery", "galleries", "galerie",
    "louvre", "orsay", "picasso",
    "marmottan", "carnavalet", "cognacq",
    "chaillot", "rodin", "monet",
    "arts et metiers"
}

MUSEUM_SECTION_PATTERN = re.compile(
    r"\b(?:museums?\s+and\s+galleries|museums?|galleries|gallery)"
    r"\s+\[\s*edit\s*\]",
    re.IGNORECASE
)

EDIT_MARKER_PATTERN = re.compile(
    r"\[\s*edit\s*\]",
    re.IGNORECASE
)


def normalize_text(text):
    text = str(text).lower()
    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return text


def contains_phrase(tokens, phrase):
    if not phrase:
        return False

    phrase_length = len(phrase)

    for i in range(len(tokens) - phrase_length + 1):
        if tokens[i:i + phrase_length] == phrase:
            return True

    return False


def extract_location_hint(query, title_tokens):
    words = re.findall(
        r"\b[A-Z][a-zA-ZÀ-ÿ'-]*\b",
        query
    )

    candidates = []

    for word in words:
        if word.lower() in ENTITY_NOISE:
            continue

        processed = preprocess_text(word)

        if processed:
            candidates.extend(processed)

    title_frequency = Counter()

    for tokens in title_tokens:
        title_frequency.update(set(tokens))

    valid_candidates = [
        token
        for token in candidates
        if title_frequency[token] >= 2
    ]

    if not valid_candidates:
        return None

    return max(
        valid_candidates,
        key=lambda token: title_frequency[token]
    )


def is_museum_query(query):
    query = normalize_text(query)

    museum_words = [
        "museum", "museums", "musee",
        "gallery", "galleries", "galerie"
    ]

    return any(word in query for word in museum_words)


def count_museum_indicators(text):
    text = normalize_text(text)

    count = 0

    for indicator in MUSEUM_INDICATORS:
        indicator = normalize_text(indicator)

        if indicator in text:
            count += 1

    return count


def extract_museum_section(text):
    """
    Extract the actual museum section from scraped Wikivoyage content.
    The section starts at a museum heading followed by [ edit ]
    and ends at the next [ edit ] marker.
    """

    text = str(text)

    heading = MUSEUM_SECTION_PATTERN.search(text)

    if not heading:
        return ""

    section_start = heading.start()
    section_end = len(text)

    next_marker = EDIT_MARKER_PATTERN.search(
        text,
        heading.end()
    )

    if next_marker:
        section_end = next_marker.start()

    return text[section_start:section_end]


def calculate_bm25(query, documents, k1=2.0, b=0.5):

    query_tokens = list(
        dict.fromkeys(
            token
            for token in preprocess_text(query)
            if token not in QUERY_NOISE
        )
    )

    if not query_tokens or not documents:
        return []

    total_documents = len(documents)

    document_tokens = []
    title_tokens = []
    description_tokens = []
    museum_section_tokens = []
    museum_counts = []

    museum_search = is_museum_query(query)

    for doc in documents:

        title = preprocess_text(
            doc.get("title", "")
        )

        description = preprocess_text(
            doc.get("description", "")
        )

        content = preprocess_text(
            doc.get("content", "")
        )

        combined = title + description + content

        title_tokens.append(title)
        description_tokens.append(description)
        document_tokens.append(combined)

        if museum_search:

            full_text = (
                doc.get("title", "")
                + " "
                + doc.get("description", "")
                + " "
                + doc.get("content", "")
            )

            museum_counts.append(
                count_museum_indicators(full_text)
            )

            museum_section = extract_museum_section(
                doc.get("content", "")
            )

            museum_section_tokens.append(
                preprocess_text(museum_section)
            )

        else:
            museum_counts.append(0)
            museum_section_tokens.append([])

    location_hint = extract_location_hint(
        query,
        title_tokens
    )

    document_lengths = [
        len(tokens)
        for tokens in document_tokens
    ]

    avgdl = sum(document_lengths) / total_documents

    if avgdl == 0:
        avgdl = 1

    document_frequency = Counter()

    for tokens in document_tokens:
        document_frequency.update(set(tokens))

    has_museum_documents = (
        museum_search
        and any(count > 0 for count in museum_counts)
    )

    scores = []

    for doc_id, tokens in enumerate(document_tokens):

        if (
            location_hint
            and location_hint not in tokens
        ):
            continue

        if (
            has_museum_documents
            and museum_counts[doc_id] == 0
        ):
            continue

        term_frequencies = Counter(tokens)

        title_set = set(title_tokens[doc_id])
        description_set = set(description_tokens[doc_id])

        score = 0
        matched_terms = 0

        for word in query_tokens:

            df = document_frequency[word]

            if df == 0:
                continue

            tf = term_frequencies[word]

            if tf == 0:
                continue

            matched_terms += 1

            idf = math.log(
                1 + (
                    total_documents - df + 0.5
                ) / (df + 0.5)
            )

            numerator = tf * (k1 + 1)

            denominator = (
                tf
                + k1 * (
                    1 - b
                    + b * document_lengths[doc_id] / avgdl
                )
            )

            term_score = (
                idf * numerator / denominator
            )

            if word in title_set:
                term_score *= 3.0

            elif word in description_set:
                term_score *= 1.5

            score += term_score

        if score <= 0:
            continue

        coverage = matched_terms / len(query_tokens)
        score *= coverage ** 2

        if len(query_tokens) <= 4:

            if contains_phrase(title_tokens[doc_id], query_tokens):
                score += 3.0

            elif contains_phrase(tokens, query_tokens):
                score += 1.5

        # Museum-specific ranking improvements
        if museum_search:

            section_tokens = museum_section_tokens[doc_id]
            section_set = set(section_tokens)

            if section_tokens:

                # Count query terms found in the actual museum section.
                section_matches = sum(
                    1 for word in query_tokens
                    if word in section_set
                )

                # Give priority to documents with a real museum section.
                score *= 2.0 + min(section_matches, 3) * 0.8

            else:

                # Keep general pages that mention museums,
                # but rank them below pages with a museum section.
                score *= 0.30

                # A museum mentioned in the title or description
                # is more relevant than a passing content mention.
                title_description = (
                    documents[doc_id].get("title", "")
                    + " "
                    + documents[doc_id].get("description", "")
                )

                if count_museum_indicators(title_description) > 0:
                    score *= 1.5

        scores.append({
            "title": documents[doc_id].get("title", ""),
            "url": documents[doc_id].get("url", ""),
            "score": round(score, 4)
        })

    scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scores

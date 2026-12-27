
import sys
import re
import math
import unicodedata

from pathlib import Path
from collections import Counter

sys.path.append(str(Path(__file__).resolve().parent.parent))

from preprocessing.preprocess import preprocess_text


QUERY_NOISE = {
    "get", "around", "using", "best", "main",
    "famous", "tourist", "visit", "show", "list",
    "find", "recommend"
}

MUSEUM_INDICATORS = {
    "museum", "museums", "musee",
    "gallery", "galleries", "galerie",
    "louvre", "orsay", "picasso",
    "marmottan", "carnavalet", "cognacq",
    "chaillot", "rodin", "monet",
    "arts et metiers"
}

COUNTRY_ALIASES = {
    "egypt": ["egypt", "مصر", "egyptian"],
    "france": ["france", "فرنسا", "french"],
    "italy": ["italy", "إيطاليا", "italian"],
    "spain": ["spain", "اسبانيا", "إسبانيا", "spanish"],
    "germany": ["germany", "ألمانيا", "german"],
    "greece": ["greece", "اليونان", "greek"],
    "mexico": ["mexico", "المكسيك", "mexican"],
    "china": ["china", "الصين", "chinese"],
    "india": ["india", "الهند", "indian"],
    "japan": ["japan", "اليابان", "japanese"],
    "turkey": ["turkey", "تركيا", "turkish"],
    "morocco": ["morocco", "المغرب", "moroccan"],
    "brazil": ["brazil", "البرازيل", "brazilian"],
    "jordan": ["jordan", "الأردن", "jordanian"],
    "saudi arabia": ["saudi arabia", "السعودية", "saudi"],
    "united arab emirates": ["united arab emirates", "uae", "الإمارات"],
    "lebanon": ["lebanon", "لبنان", "lebanese"],
    "tunisia": ["tunisia", "تونس", "tunisian"],
    "united states": ["united states", "usa", "america", "أمريكا"],
    "united kingdom": ["united kingdom", "britain", "england", "بريطانيا"]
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

    return "".join(
        char for char in text
        if not unicodedata.combining(char)
    )


def contains_phrase(tokens, phrase):
    if not phrase:
        return False

    size = len(phrase)

    return any(
        tokens[i:i + size] == phrase
        for i in range(len(tokens) - size + 1)
    )


def detect_query_country(query):
    normalized = normalize_text(query)

    for country, aliases in COUNTRY_ALIASES.items():
        for alias in aliases:
            alias = normalize_text(alias)

            if re.search(
                r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                normalized
            ):
                return country

    return None


def detect_document_country(doc):
    title = str(doc.get("title", ""))
    description = str(doc.get("description", ""))
    content = str(doc.get("content", ""))

    full_text = normalize_text(
        title + " " + description + " " + content
    )

    # UNESCO pages contain the country immediately before
    # "Date of Inscription".
    for country, aliases in COUNTRY_ALIASES.items():
        for alias in aliases:
            alias_pattern = re.escape(normalize_text(alias))

            pattern = (
                r"\b" + alias_pattern +
                r"\s+date\s+of\s+inscription\b"
            )

            if re.search(pattern, full_text):
                return country

    # Strong location indicators in ordinary tourism pages.
    beginning = normalize_text(
        title + " " + description + " " + content[:2500]
    )

    for country, aliases in COUNTRY_ALIASES.items():
        for alias in aliases:
            alias = normalize_text(alias)

            patterns = [
                r"\bcapital\s+of\s+" + re.escape(alias) + r"\b",
                r"\bin\s+" + re.escape(alias) + r"\b",
                r"\blocated\s+in\s+" + re.escape(alias) + r"\b",
                r"\bcity\s+of\s+" + re.escape(alias) + r"\b"
            ]

            if any(re.search(p, beginning) for p in patterns):
                return country

    return None


def is_about_country(doc, doc_country, country):
    if doc_country == country:
        return True

    # العنوان أو أول المقال بيذكر الدولة
    start = normalize_text(
        doc.get("title", "") + " " + doc.get("content", "")[:400]
    )

    return any(
        re.search(r"(?<!\w)" + re.escape(normalize_text(alias)) + r"(?!\w)", start)
        for alias in COUNTRY_ALIASES[country]
    )


def is_museum_query(query):
    query = normalize_text(query)

    return any(
        word in query
        for word in [
            "museum", "museums", "musee",
            "gallery", "galleries", "galerie"
        ]
    )


def count_museum_indicators(text):
    text = normalize_text(text)

    return sum(
        1
        for indicator in MUSEUM_INDICATORS
        if normalize_text(indicator) in text
    )


def extract_museum_section(text):
    text = str(text)

    heading = MUSEUM_SECTION_PATTERN.search(text)

    if not heading:
        return ""

    next_marker = EDIT_MARKER_PATTERN.search(
        text,
        heading.end()
    )

    end = next_marker.start() if next_marker else len(text)

    return text[heading.start():end]


# كل مستند يتعالج مرة واحدة بس، وبعدها نقرأ النتيجة من الذاكرة
_FEATURES = {}


def get_document_features(doc):
    title = doc.get("title", "")
    description = doc.get("description", "")
    content = doc.get("content", "")
    key = (doc.get("url", ""), title, hash(content))

    if key not in _FEATURES:
        title_part = preprocess_text(title)
        description_part = preprocess_text(description)
        _FEATURES[key] = {
            "title": title_part,
            "description": description_part,
            "combined": title_part + description_part + preprocess_text(content),
            "country": detect_document_country(doc),
            "museum_count": count_museum_indicators(
                title + " " + description + " " + content
            ),
            "museum_section": preprocess_text(extract_museum_section(content)),
        }

    return _FEATURES[key]


def calculate_bm25(query, documents, k1=2.0, b=0.5):

    query_country = detect_query_country(query)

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
    document_countries = []

    museum_search = is_museum_query(query)

    for doc in documents:

        features = get_document_features(doc)

        title_tokens.append(features["title"])
        description_tokens.append(features["description"])
        document_tokens.append(features["combined"])
        document_countries.append(features["country"])
        museum_counts.append(features["museum_count"] if museum_search else 0)
        museum_section_tokens.append(
            features["museum_section"] if museum_search else []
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

        title_set = set(title_tokens[doc_id])
        description_set = set(description_tokens[doc_id])

        doc_country = document_countries[doc_id]

        # Exclude documents explicitly assigned to another country.
        if (
            query_country
            and doc_country
            and doc_country != query_country
        ):
            continue

        # لو السؤال عن دولة، لازم المستند نفسه يكون عنها
        if query_country and not is_about_country(
            documents[doc_id], doc_country, query_country
        ):
            continue

        if has_museum_documents and museum_counts[doc_id] == 0:
            continue

        term_frequencies = Counter(tokens)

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

            term_score = idf * numerator / denominator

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

        # Country relevance boost.
        if query_country:
            if doc_country == query_country:
                score *= 2.5

        # Museum-specific ranking.
        if museum_search:

            section_tokens = museum_section_tokens[doc_id]

            if section_tokens:

                section_set = set(section_tokens)

                section_matches = sum(
                    1
                    for word in query_tokens
                    if word in section_set
                )

                score *= 2.0 + min(section_matches, 3) * 0.8

            else:

                score *= 0.30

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

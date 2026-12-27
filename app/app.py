
from markupsafe import Markup, escape
import re
import sys
import json

from pathlib import Path
from flask import Flask, render_template, request

import markdown
import bleach


ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from search.bm25 import calculate_bm25, get_document_features
from rag.rag_engine import generate_rag_answer, detect_language, to_search_query
from crawler.wikipedia_crawler import fetch_wikipedia_documents, add_arabic_titles
from crawler.extra_pages import add_egypt_pages


app = Flask(__name__)


def format_ai_answer(text):

    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = re.sub(r'\\(?=[*_`~\-])', '', text)
    text = re.sub(r'\\[ \t]*\n', '\n', text)

    html = markdown.markdown(
        text,
        extensions=["extra", "nl2br"]
    )

    clean_html = bleach.clean(
        html,
        tags=[
            "p", "br", "strong", "em",
            "ul", "ol", "li",
            "h1", "h2", "h3", "h4",
            "blockquote", "code", "pre",
            "a", "mark"
        ],
        attributes={
            "a": ["href", "title"]
        },
        protocols=["http", "https", "mailto"],
        strip=True
    )

    return Markup(clean_html)


# Load existing documents
with open(
    ROOT / "data" / "documents.json",
    "r",
    encoding="utf-8"
) as file:

    documents = json.load(file)

add_egypt_pages(documents, ROOT / "data" / "documents.json")

# تجهيز المستندات مرة واحدة وقت التشغيل
for document in documents:
    get_document_features(document)


WIKI_CACHE = {}
ANSWER_CACHE = {}


def generate_snippet(content, query, length=250):

    if not content:
        return "No description available."

    query_words = [
        word.lower()
        for word in query.split()
        if len(word) > 2
        and word.lower() not in {
            "and", "the", "for", "with", "from"
        }
    ]

    text_content = content.strip()
    lower_content = text_content.lower()

    search_start = min(300, len(text_content))

    best_position = -1
    best_score = 0

    for position in range(
        search_start,
        len(text_content),
        50
    ):

        window = lower_content[
            position:position + length
        ]

        score = sum(
            1 for word in query_words
            if word in window
        )

        if score > best_score:
            best_score = score
            best_position = position

    if best_position == -1:
        best_position = search_start

    start = max(0, best_position - 50)
    end = min(len(text_content), start + length)

    snippet = text_content[start:end]

    if start > 0:
        snippet = "..." + snippet

    if end < len(text_content):
        snippet += "..."

    return snippet


def highlight_text(text, query):

    safe_text = str(escape(text))

    words = [
        word for word in query.split()
        if len(word) > 2
    ]

    if not words:
        return Markup(safe_text)

    pattern = re.compile(
        r"\b("
        + "|".join(
            re.escape(word)
            for word in words
        )
        + r")\b",
        re.IGNORECASE
    )

    highlighted = pattern.sub(
        r'<mark>\1</mark>',
        safe_text
    )

    return Markup(highlighted)


@app.route("/", methods=["GET", "POST"])
def home():

    results = []
    query = ""
    rag_answer = None
    rag_sources = []

    lang = request.values.get("lang", "en")

    if lang not in ["en", "ar"]:
        lang = "en"

    if request.method == "POST":

        query = request.form.get(
            "query",
            ""
        ).strip()

        if query:

            # لغة الرد هي لغة السؤال، مش زرار اللغة
            lang = detect_language(query)
            search_query = to_search_query(query)

            print("Starting search for:", query, "->", search_query)

            # Step 1: Fetch Wikipedia articles dynamically
            wikipedia_documents = WIKI_CACHE.get(search_query)
            if not wikipedia_documents:
                wikipedia_documents = fetch_wikipedia_documents(
                    search_query,
                    language="en",
                    limit=10
                )
                WIKI_CACHE[search_query] = wikipedia_documents

            print(
                "Wikipedia documents:",
                len(wikipedia_documents)
            )

            # Step 2: Combine existing documents with Wikipedia
            search_documents = documents + wikipedia_documents

            print(
                "Total searchable documents:",
                len(search_documents)
            )

            # Step 3: Search using BM25
            all_results = calculate_bm25(
                search_query,
                search_documents,
                k1=2.0,
                b=0.5
            )

            # Remove duplicate URLs
            seen_urls = set()

            for result in all_results:

                if result["url"] not in seen_urls:

                    results.append(result)
                    seen_urls.add(result["url"])

                if len(results) == 10:
                    break

            print("BM25 results:", len(results))

            # Step 4: Generate snippets and prepare search results
            for result in results:

                doc = next(
                    (
                        d for d in search_documents
                        if d.get("url") == result["url"]
                        and d.get("title") == result["title"]
                    ),
                    {}
                )

                content = (
                    doc.get("description")
                    or doc.get("content")
                    or ""
                )

                result["snippet"] = generate_snippet(
                    content,
                    search_query
                )

                result["highlighted_snippet"] = highlight_text(
                    result["snippet"],
                    search_query
                )

                result["website_name"] = doc.get(
                    "website_name",
                    doc.get("source", "Unknown")
                )

            if lang == "ar":
                add_arabic_titles(results)

            # Step 5: Generate AI answer using all sources
            try:

                print("Starting RAG for:", query)

                rag_result = ANSWER_CACHE.get(query)
                if not rag_result:
                    rag_result = generate_rag_answer(
                        query,
                        search_documents,
                        top_k=5,
                        language=lang,
                        search_query=search_query
                    )
                    # نحفظ الإجابات الناجحة بس
                    if rag_result.get("sources"):
                        ANSWER_CACHE[query] = rag_result

                print("RAG RESULT:", rag_result)

                rag_answer = rag_result.get(
                    "answer",
                    "No AI answer was returned."
                )

                rag_sources = rag_result.get(
                    "sources",
                    []
                )

                rag_answer = format_ai_answer(rag_answer)

            except Exception as error:

                print("RAG ERROR:", repr(error))

                if lang == "ar":
                    rag_answer = (
                        "عذرًا، لم نتمكن من إنشاء إجابة الذكاء الاصطناعي."
                    )
                else:
                    rag_answer = (
                        "Sorry, the AI answer could not be generated."
                    )

    direction = "rtl" if lang == "ar" else "ltr"

    return render_template(
        "index.html",
        results=results,
        query=query,
        rag_answer=rag_answer,
        rag_sources=rag_sources,
        lang=lang,
        direction=direction
    )


if __name__ == "__main__":

    app.run(debug=False)

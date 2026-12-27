
import os
import re

from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from search.bm25 import calculate_bm25


ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY was not found in .env")


client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-20b"

print("Groq model configured:", MODEL)


def detect_language(query):

    if re.search(r"[\u0600-\u06FF]", query):
        return "ar"

    return "en"


def normalize_language(language, query):

    if not language:
        return detect_language(query)

    language = language.lower()

    if language in ["ar", "arabic"]:
        return "ar"

    return "en"


@lru_cache(maxsize=500)
def _translate(query):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Translate this Arabic travel search query into a short "
                    "English search query. Reply with the query only."
                )
            },
            {"role": "user", "content": query}
        ],
        temperature=0,
        max_completion_tokens=500,
        reasoning_effort="low"
    )
    text = (response.choices[0].message.content or "").strip().strip("\"'.")
    if not text:
        raise ValueError("empty translation")
    return text


def to_search_query(query):
    """نفس البحث بالعربي أو الإنجليزي يتحول لنص إنجليزي واحد."""
    if detect_language(query) != "ar":
        return query
    try:
        return _translate(query)
    except Exception as error:
        print("Translation error:", repr(error))
        return query


def get_messages(language):

    if language == "ar":
        return {
            "no_results": "لم أجد معلومات ذات صلة بسؤالك في المستندات المتاحة.",
            "no_content": "لم يتوفر محتوى كافٍ في المستندات المسترجعة.",
            "no_response": "لم يتمكن النظام من إنشاء إجابة.",
            "empty_response": "عاد Groq بإجابة فارغة.",
            "system": (
                "أنت GlobeSeek، مساعد متخصص في معلومات السفر "
                "والمواقع السياحية والتراث العالمي. "
                "أجب باللغة العربية الفصحى الواضحة والطبيعية فقط."
            )
        }

    return {
        "no_results": (
            "I couldn't find relevant information "
            "in the available documents."
        ),
        "no_content": "No document content was available.",
        "no_response": "The system could not generate an answer.",
        "empty_response": "Groq returned an empty response.",
        "system": (
            "You are GlobeSeek, an assistant specialized "
            "in travel, tourist attractions, and world heritage sites. "
            "Answer clearly and accurately in English."
        )
    }


def build_prompt(query, context, language):

    if language == "ar":

        language_rules = """
LANGUAGE RULES:
- Write the entire answer in clear, natural Modern Standard Arabic.
- Do not mix Arabic and English unnecessarily.
- Write place names in Arabic when a well-known Arabic name exists.
- When mentioning a place for the first time, you may include its official English name in parentheses.
- Never translate proper names literally.
- Keep official names unchanged when no reliable Arabic name is available.
"""

        task_rules = """
أجب عن سؤال المستخدم بالاعتماد على المستندات المسترجعة فقط.

قواعد المحتوى:
- لا تستخدم معلومات من خارج المستندات.
- لا تخترع أسماء أو مواقع أو حقائق.
- ركّز على الأماكن والمعلومات المرتبطة مباشرة بالسؤال.
- تجاهل المستندات التي لا تتعلق بالسؤال.
- لا تعتبر مجرد ظهور كلمة في المستند دليلًا على ارتباطه بالسؤال.
- إذا كان السؤال عن دولة معينة، فلا تعرض أماكن في دول أخرى باعتبارها إجابة عن السؤال.
- إذا لم تتوفر معلومات كافية، وضّح ذلك بصراحة.
- لا تدّعِ أن مكانًا هو الأفضل إلا إذا كانت المصادر تدعم ذلك.

قواعد المصادر المهمة جدًا:
- كل مستند يبدأ برقم SOURCE مثل [1] أو [2].
- كل رقم يشير إلى مستند واحد فقط.
- استخدم نفس رقم المستند تمامًا عند الاستشهاد بمعلوماته.
- لا تغيّر أرقام المصادر ولا تعِد ترتيبها.
- لا تستخدم رقمًا غير موجود في المستندات.
- ضع رقم المصدر مباشرة بعد المعلومة التي يدعمها.
- إذا استخدمت معلومات من أكثر من مستند، اذكر أرقامها جميعًا.
- لا تستشهد بمصدر لم تستخدم معلوماته.

قواعد التنسيق:
- ابدأ بإجابة مباشرة ومختصرة.
- استخدم فقرات أو نقاطًا عند الحاجة.
- استخدم Markdown لتنسيق أسماء الأماكن بالخط العريض.
- لا تستخدم الجداول.
- لا تكرر نفس المعلومة.
"""

    else:

        language_rules = """
LANGUAGE RULES:
- Write the entire answer in clear, natural English.
- Keep official place names in their original spelling.
- Do not mix languages unnecessarily.
"""

        task_rules = """
Answer the user's question using only the retrieved documents.

CONTENT RULES:
- Do not use external knowledge.
- Do not invent facts, names, or locations.
- Focus only on information directly relevant to the question.
- Ignore documents unrelated to the question.
- A shared keyword does not automatically make a document relevant.
- If the question asks about a specific country, do not present places in other countries as answers.
- If the documents do not contain enough information, explain that clearly.
- Do not claim that a place is the best unless the sources support it.

IMPORTANT SOURCE RULES:
- Each document starts with a SOURCE number such as [1] or [2].
- Each number refers to exactly one document.
- Use the exact same number when citing information from that document.
- Never change or reorder source numbers.
- Never use a number that does not exist in the retrieved documents.
- Place the source number immediately after the information it supports.
- If information comes from multiple documents, cite all relevant numbers.
- Do not cite documents you did not use.

FORMATTING RULES:
- Start with a short direct answer.
- Use paragraphs or bullet points when useful.
- Use Markdown bold for place names.
- Do not use tables.
- Avoid repeating the same information.
"""

    return f"""
You are GlobeSeek, a reliable travel information assistant.

{language_rules}

{task_rules}

USER QUESTION:
{query}

RETRIEVED DOCUMENTS:
{context}

Now write the answer.
"""


def generate_rag_answer(query, documents, top_k=5, language=None, search_query=None):

    print("Step 1: Retrieving documents...")

    language = normalize_language(language, query)

    messages = get_messages(language)

    print("Selected language:", language)

    results = calculate_bm25(
        search_query or query,
        documents,
        k1=2.0,
        b=0.5
    )[:top_k]

    if not results:
        return {
            "answer": messages["no_results"],
            "sources": []
        }

    print("Retrieved documents:", len(results))

    context_parts = []
    retrieved_sources = []

    for result in results:

        doc = next(
            (
                item for item in documents
                if item.get("url") == result.get("url")
                and item.get("title") == result.get("title")
            ),
            None
        )

        if not doc:
            continue

        content = (
            doc.get("content")
            or doc.get("description")
            or ""
        )

        if not content.strip():
            continue

        source_number = len(retrieved_sources) + 1

        context_parts.append(
            f"""
SOURCE [{source_number}]

Title: {doc.get('title', '')}

URL: {doc.get('url', '')}

Content:
{content[:3000]}
"""
        )

        retrieved_sources.append({
            "number": source_number,
            "title": doc.get("title", ""),
            "url": doc.get("url", ""),
            "score": result.get("score", 0)
        })

    if not context_parts:
        return {
            "answer": messages["no_content"],
            "sources": []
        }

    context = "\n\n".join(context_parts)

    prompt = build_prompt(
        query,
        context,
        language
    )

    try:

        print("Step 2: Sending request to Groq...")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": messages["system"]
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_completion_tokens=1600,
            reasoning_effort="low"
        )

        print("Step 3: Groq response received.")

        if not response.choices:
            return {
                "answer": messages["no_response"],
                "sources": []
            }

        choice = response.choices[0]

        answer = choice.message.content

        print("Finish reason:", choice.finish_reason)
        print("Usage:", response.usage)
        print("Message content:", repr(answer))

        if not answer or not answer.strip():

            return {
                "answer": messages["empty_response"],
                "sources": []
            }

        answer = answer.strip()

        # Extract source numbers cited by the AI.
        cited_numbers = {
            int(number)
            for number in re.findall(
                r"(?<!\d)\[(\d+)\](?!\d)",
                answer
            )
        }

        # Keep only valid source numbers.
        valid_numbers = {
            source["number"]
            for source in retrieved_sources
        }

        invalid_numbers = cited_numbers - valid_numbers

        if invalid_numbers:

            print(
                "WARNING: Invalid source numbers:",
                sorted(invalid_numbers)
            )

        # Display only valid sources cited in the answer.
        used_sources = [
            source
            for source in retrieved_sources
            if source["number"] in cited_numbers
        ]

        # IMPORTANT: Preserve the original source number.
        final_sources = [
            {
                "number": source["number"],
                "title": source["title"],
                "url": source["url"],
                "score": source["score"]
            }
            for source in used_sources
        ]

        print("Sources cited:", len(final_sources))
        print("Final sources:", final_sources)

        return {
            "answer": answer,
            "sources": final_sources
        }

    except Exception as error:

        print("GROQ ERROR:", repr(error))

        return {
            "answer": (
                "تعذر إنشاء الإجابة حالياً. جرّب مرة تانية بعد شوية."
                if language == "ar" else
                "The answer is unavailable right now. Please try again shortly."
            ),
            "sources": []
        }

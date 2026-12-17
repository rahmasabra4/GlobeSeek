
import os
import re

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
        return "Arabic"

    return "English"


def generate_rag_answer(query, documents, top_k=5):

    print("Step 1: Retrieving documents...")

    language = detect_language(query)

    print("Detected question language:", language)

    results = calculate_bm25(
        query,
        documents
    )[:top_k]

    if not results:

        return {
            "answer": (
                "I couldn't find relevant information "
                "in the available documents."
            ),
            "sources": []
        }

    print("Retrieved documents:", len(results))

    context_parts = []
    sources = []

    for index, result in enumerate(results, start=1):

        doc = next(
            (
                item for item in documents
                if item.get("url") == result["url"]
                and item.get("title") == result["title"]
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

        context_parts.append(
            f"""
Document {index}

Title: {doc.get('title', '')}

URL: {doc.get('url', '')}

Content:
{content[:3000]}
"""
        )

        sources.append({
            "title": doc.get("title", ""),
            "url": doc.get("url", ""),
            "score": result["score"]
        })

    if not context_parts:

        return {
            "answer": "No document content was available.",
            "sources": []
        }

    context = "\n\n".join(context_parts)

    prompt = f"""
You are GlobeSeek, a travel information assistant.

LANGUAGE:
The required response language is {language}.

You MUST write the entire answer in {language}.
Do not switch languages.
Do not translate the user's question.
Keep official place names, museum names, and landmarks
in their original spelling.

CONTENT RULES:
- Answer using only the retrieved documents.
- Do not use external knowledge.
- Do not invent facts, names, locations, prices, or opening hours.
- Do not recommend places that are not mentioned in the documents.
- Focus only on information relevant to the user's question.
- Ignore unrelated information in the retrieved documents.
- If the documents do not contain enough information,
  clearly explain that.
- Do not describe places as "the best" unless the documents
  explicitly support that description.
- If the documents only mention some museums,
  say "museums mentioned in the sources" instead of claiming
  they are objectively the best.

FORMATTING RULES:
- Start with a short direct answer.
- Use clear paragraphs or Markdown bullet points.
- Use bold for place names.
- Do not put backslashes before Markdown symbols.
- Do not use tables.
- Keep the answer concise and easy to read.

User Question:
{query}

Retrieved Documents:
{context}
"""

    try:

        print("Step 2: Sending request to Groq...")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are GlobeSeek. "
                        f"Your response language MUST be {language}. "
                        "Follow the language requirement exactly. "
                        "Use only the information in the user's "
                        "provided retrieved documents."
                    )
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

            print("GROQ DEBUG: No choices returned.")

            return {
                "answer": "Groq returned no response choices.",
                "sources": sources
            }

        choice = response.choices[0]

        message = choice.message

        answer = message.content

        print("Finish reason:", choice.finish_reason)
        print("Usage:", response.usage)
        print("Message content:", repr(answer))

        if not answer or not answer.strip():

            print("Empty content detected.")

            print(
                "Full message:",
                message.model_dump(exclude_none=True)
            )

            return {
                "answer": (
                    "Groq returned an empty response. "
                    f"Finish reason: {choice.finish_reason}"
                ),
                "sources": sources
            }

        return {
            "answer": answer.strip(),
            "sources": sources
        }

    except Exception as error:

        print("GROQ ERROR:", repr(error))

        return {
            "answer": f"Groq error: {str(error)}",
            "sources": sources
        }

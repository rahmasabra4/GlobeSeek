
import requests


API_URLS = {
    "en": "https://en.wikipedia.org/w/api.php",
    "ar": "https://ar.wikipedia.org/w/api.php"
}

HEADERS = {
    "User-Agent": "GlobeSeek/1.0 (Educational Travel Search Engine)"
}


def fetch_wikipedia_documents(query, language="en", limit=5):

    if not query or not query.strip():
        return []

    language = "ar" if language == "ar" else "en"
    api_url = API_URLS[language]

    session = requests.Session()
    session.headers.update(HEADERS)

    try:

        # Step 1: Search for Wikipedia articles
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 0,
            "srlimit": limit,
            "format": "json"
        }

        search_response = session.get(
            api_url,
            params=search_params,
            timeout=15
        )

        search_response.raise_for_status()

        search_data = search_response.json()

        search_results = search_data.get(
            "query", {}
        ).get("search", [])

        if not search_results:
            return []

        titles = [
            item["title"]
            for item in search_results
        ]

        # Step 2: Retrieve article text only
        article_params = {
            "action": "query",
            "prop": "extracts|info",
            "titles": "|".join(titles),
            "explaintext": 1,
            "exchars": 6000,
            "inprop": "url",
            "redirects": 1,
            "format": "json",
            "formatversion": 2
        }

        article_response = session.get(
            api_url,
            params=article_params,
            timeout=20
        )

        article_response.raise_for_status()

        article_data = article_response.json()

        pages = article_data.get(
            "query", {}
        ).get("pages", [])

        documents = []

        for page in pages:

            if page.get("missing"):
                continue

            title = page.get("title", "")
            content = page.get("extract", "").strip()

            if not content:
                continue

            documents.append({

                "title": title,

                "url": page.get("fullurl", ""),

                "website_name": (
                    "Wikipedia Arabic"
                    if language == "ar"
                    else "Wikipedia English"
                ),

                "source": "Wikipedia",

                "description": content[:500],

                "content": content

            })

        print(
            f"Wikipedia retrieved {len(documents)} "
            f"articles in {language}."
        )

        return documents

    except requests.RequestException as error:

        print("Wikipedia API error:", repr(error))

        return []

    except (ValueError, KeyError, TypeError) as error:

        print("Wikipedia data error:", repr(error))

        return []

    finally:

        session.close()

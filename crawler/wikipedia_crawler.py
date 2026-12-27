
import requests
from concurrent.futures import ThreadPoolExecutor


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

        # Step 2: ويكيبيديا بترجع نص مقال واحد في الطلب،
        # فبنطلب كل مقال لوحده وكلهم في نفس الوقت
        def fetch_page(title):
            response = requests.get(
                api_url,
                headers=HEADERS,
                params={
                    "action": "query",
                    "prop": "extracts|info",
                    "titles": title,
                    "explaintext": 1,
                    "exchars": 6000,
                    "inprop": "url",
                    "redirects": 1,
                    "format": "json",
                    "formatversion": 2
                },
                timeout=10
            )
            response.raise_for_status()
            return response.json().get("query", {}).get("pages", [])

        with ThreadPoolExecutor(max_workers=10) as pool:
            pages = [
                page
                for found in pool.map(fetch_page, titles)
                for page in found
            ]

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


def add_arabic_titles(results):
    """يبدل عنوان ورابط مقال ويكيبيديا بالنسخة العربية لو موجودة."""
    english = {r["title"]: r for r in results
               if r["url"].startswith("https://en.wikipedia.org/")}
    if not english:
        return
    try:
        pages = requests.get(API_URLS["en"], headers=HEADERS, timeout=8, params={
            "action": "query", "prop": "langlinks", "lllang": "ar",
            "llprop": "url", "lllimit": "max", "titles": "|".join(english),
            "format": "json", "formatversion": 2,
        }).json()["query"]["pages"]
        for page in pages:
            links = page.get("langlinks")
            if links and page["title"] in english:
                english[page["title"]].update(
                    title=links[0]["title"], url=links[0]["url"])
    except Exception as error:
        print("Arabic titles error:", repr(error))

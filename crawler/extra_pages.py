import json
import requests

from crawler.wikipedia_crawler import HEADERS

SITES = {
    "Wikivoyage": "https://en.wikivoyage.org/w/api.php",
    "Wikipedia English": "https://en.wikipedia.org/w/api.php",
}
PAGES = {
    "Wikivoyage": ["Egypt", "Cairo", "Giza", "Luxor", "Aswan",
                   "Alexandria (Egypt)", "Hurghada", "Sharm el-Sheikh", "Minya"],
    "Wikipedia English": ["Tourism in Egypt", "Giza pyramid complex", "Karnak",
                          "Valley of the Kings", "Abu Simbel", "Egyptian Museum"],
}


def add_egypt_pages(documents, path):
    """يضيف صفحات مصر الناقصة ويحفظها، مرة واحدة بس."""
    known = {d.get("url") for d in documents}
    added = 0
    for site, titles in PAGES.items():
        for title in titles:
            url = SITES[site].replace("w/api.php", "wiki/") + title.replace(" ", "_")
            if url in known:
                continue
            try:
                pages = requests.get(SITES[site], headers=HEADERS, timeout=10, params={
                    "action": "query", "prop": "extracts", "titles": title,
                    "explaintext": 1, "redirects": 1,
                    "format": "json", "formatversion": 2,
                }).json()["query"]["pages"]
                text = pages[0].get("extract", "").strip()
            except Exception as error:
                print("Could not add", title, repr(error))
                continue
            if not text:
                continue
            label = title if "Egypt" in title else title + ", Egypt"
            documents.append({
                "title": label, "url": url, "website_name": site,
                "source": site, "description": text[:500], "content": text,
            })
            added += 1
    if added:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(documents, file, ensure_ascii=False, indent=4)
        print("Added Egypt pages:", added)

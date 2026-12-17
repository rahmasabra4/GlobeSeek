
import requests
import json
import time

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser
from pathlib import Path
from collections import deque


# Starting websites
SEED_URLS = [
    "https://en.wikivoyage.org/wiki/Paris",
    "https://whc.unesco.org/en/list/",
    "https://www.experienceegypt.eg/en/city/1/cairo-giza",
    "https://egymonuments.gov.eg/en/"
]

MAX_PAGES = 250

ALLOWED_DOMAINS = {
    "en.wikivoyage.org",
    "whc.unesco.org",
    "experienceegypt.eg",
    "egymonuments.gov.eg"
}

HEADERS = {
    "User-Agent": "GlobeSeekBot/1.0 (Educational Search Engine)"
}

DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "documents.json"
)

TOURISM_KEYWORDS = {
    "tourism", "tourist", "travel", "destination",
    "hotel", "museum", "monument", "heritage",
    "attraction", "landmark", "beach", "park",
    "restaurant", "airport", "city", "town",
    "palace", "castle", "temple", "church",
    "mosque", "historic", "world heritage",
    "sightseeing", "visitor", "visitors",
    "pyramid", "archaeological", "archaeology",
    "necropolis", "oasis", "tomb", "pharaoh",
    "citadel", "ruins", "ancient", "excavation"
}


def clean_url(url):
    url, _ = urldefrag(url)
    return url.rstrip("/")


def get_domain(url):
    domain = urlparse(url).netloc.lower()
    return domain.removeprefix("www.")


def is_valid_url(url):

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return False

    if get_domain(url) not in ALLOWED_DOMAINS:
        return False

    path = parsed.path.lower()

    excluded_paths = [
        "/wiki/file:",
        "/wiki/category:",
        "/wiki/template:",
        "/wiki/talk:",
        "/wiki/d:",
        "/wiki/special:",
        "/wiki/user:",
        "/w/index.php"
    ]

    if any(item in path for item in excluded_paths):
        return False

    return True


def is_tourism_page(title, description, content):

    title_lower = title.lower()

    excluded_titles = [
        "wikivoyage:",
        "disambiguation",
        "crime",
        "tennis",
        "airport codes",
        "phrasebook",
        "culture shock",
        "kingdom of france",
        "geographical hierarchy",
        "star articles",
        "guide articles",
        "previous destinations of the month",
        "common scams",
        "pickpockets"
    ]

    if any(word in title_lower for word in excluded_titles):
        return False

    if len(content.split()) < 100:
        return False

    text = f"{title} {description} {content}".lower()

    keyword_count = sum(
        1 for keyword in TOURISM_KEYWORDS
        if keyword in text
    )

    return keyword_count >= 2


def can_visit(url, robots_cache):

    domain = get_domain(url)

    if domain not in robots_cache:

        robots_url = f"{urlparse(url).scheme}://{domain}/robots.txt"

        try:
            response = requests.get(
                robots_url,
                headers=HEADERS,
                timeout=10
            )

            parser = RobotFileParser()
            parser.set_url(robots_url)

            if response.status_code == 200:
                parser.parse(response.text.splitlines())

            elif response.status_code in (404, 410):
                parser.parse([])

            else:
                print("Cannot check robots.txt:", domain)
                return False

            robots_cache[domain] = parser

        except requests.RequestException:
            print("Robots error:", domain)
            return False

    return robots_cache[domain].can_fetch(
        HEADERS["User-Agent"],
        url
    )


def extract_page(url):

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=15,
            allow_redirects=True
        )

        response.raise_for_status()

        if get_domain(response.url) not in ALLOWED_DOMAINS:
            print("External redirect blocked:", response.url)
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        title = (
            soup.title.get_text(strip=True)
            if soup.title else "No Title"
        )

        description_tag = soup.find(
            "meta",
            attrs={"name": "description"}
        )

        description = (
            description_tag.get("content", "")
            if description_tag else ""
        )

        for tag in soup([
            "script", "style", "nav",
            "footer", "header"
        ]):
            tag.decompose()

        content = soup.get_text(
            separator=" ",
            strip=True
        )

        if not is_tourism_page(title, description, content):
            print("Skipped non-tourism page:", title)
            return None

        links = []

        for link in soup.find_all("a", href=True):

            full_url = clean_url(
                urljoin(response.url, link["href"])
            )

            if is_valid_url(full_url):
                links.append(full_url)

        return {
            "title": title,
            "url": clean_url(response.url),
            "website_name": get_domain(response.url),
            "description": description,
            "content": content,
            "links": list(set(links))
        }

    except requests.RequestException as error:
        print("Page error:", error)
        return None


def save_documents(new_documents):

    DATA_FILE.parent.mkdir(exist_ok=True)

    documents = []

    if DATA_FILE.exists():
        with open(DATA_FILE, "r", encoding="utf-8") as file:
            documents = json.load(file)

    existing_urls = {
        doc["url"] for doc in documents
    }

    added_count = 0

    for document in new_documents:

        if document["url"] not in existing_urls:

            saved_document = document.copy()
            saved_document.pop("links", None)

            documents.append(saved_document)
            existing_urls.add(document["url"])
            added_count += 1

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("New documents added:", added_count)
    print("Total saved documents:", len(documents))


def crawl():

    queue = deque(SEED_URLS)

    visited = set()
    robots_cache = {}
    collected_documents = []

    print("GlobeSeek Multi-domain Crawler Started")

    while queue and len(visited) < MAX_PAGES:

        url = clean_url(queue.popleft())

        if url in visited:
            continue

        if not is_valid_url(url):
            continue

        if not can_visit(url, robots_cache):
            print("Blocked by robots.txt:", url)
            visited.add(url)
            continue

        print("\nCrawling:", url)

        page = extract_page(url)
        visited.add(url)

        if page:

            collected_documents.append(page)

            print("Title:", page["title"])
            print("Domain:", page["website_name"])

            for link in page["links"]:

                if link not in visited and link not in queue:
                    queue.append(link)

        time.sleep(1)

    save_documents(collected_documents)

    print("\nCrawling Finished")
    print("Visited pages:", len(visited))
    print("Collected tourism pages:", len(collected_documents))


if __name__ == "__main__":
    crawl()

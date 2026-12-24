
import os
import re
import json
import time
import requests

from collections import deque
from bs4 import BeautifulSoup
from urllib.parse import (
    urljoin,
    urlparse,
    urldefrag,
    unquote,
    parse_qsl,
    urlencode
)
from urllib.robotparser import RobotFileParser


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "documents.json")

MAX_PAGES = 250
REQUEST_DELAY = 1

SEED_URLS = [
    "https://en.wikivoyage.org/wiki/Paris",
    "https://whc.unesco.org/en/list/",
    "https://www.experienceegypt.eg/en/city/1/cairo-giza",
    "https://egymonuments.gov.eg/en/"
]

ALLOWED_DOMAINS = [
    "en.wikivoyage.org",
    "whc.unesco.org",
    "www.experienceegypt.eg",
    "egymonuments.gov.eg"
]

HEADERS = {
    "User-Agent": "GlobeSeekBot/1.0"
}

session = requests.Session()
session.headers.update(HEADERS)

robots_cache = {}


# ==========================================
# 2. Normalize URLs
# ==========================================

def normalize_url(url):

    if not url:
        return ""

    url, _ = urldefrag(url)

    parsed = urlparse(url)

    scheme = parsed.scheme.lower()
    domain = parsed.netloc.lower()

    path = unquote(parsed.path)
    path = re.sub(r"/+", "/", path)

    if path != "/":
        path = path.rstrip("/")

    ignored_params = {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid"
    }

    query_params = [
        (key, value)
        for key, value in parse_qsl(parsed.query)
        if key.lower() not in ignored_params
    ]

    query = urlencode(query_params)

    return parsed._replace(
        scheme=scheme,
        netloc=domain,
        path=path,
        query=query,
        fragment=""
    ).geturl()


# ==========================================
# 3. Check Allowed Domains
# ==========================================

def is_allowed_domain(url):

    domain = urlparse(url).netloc.lower()

    return any(
        domain == allowed or domain.endswith("." + allowed)
        for allowed in ALLOWED_DOMAINS
    )


# ==========================================
# 4. Exclude Unwanted Pages
# ==========================================

def is_excluded_page(url, title=""):

    parsed = urlparse(url)

    path = unquote(parsed.path).lower().rstrip("/")
    page_title = unquote(title).lower()

    domain = parsed.netloc.lower()
    query = parsed.query.lower()

    # Exclude media files
    unwanted_extensions = (
        ".jpg", ".jpeg", ".png", ".gif",
        ".svg", ".webp", ".pdf", ".mp4",
        ".mp3", ".ogg", ".webm", ".css",
        ".js", ".ico"
    )

    if path.endswith(unwanted_extensions):
        return True

    # Exclude Wikimedia namespaces
    unwanted_namespaces = (
        "/wiki/file:",
        "/wiki/category:",
        "/wiki/special:",
        "/wiki/talk:",
        "/wiki/user:",
        "/wiki/user_talk:",
        "/wiki/wikivoyage:",
        "/wiki/template:",
        "/wiki/help:"
    )

    if any(path.startswith(ns) for ns in unwanted_namespaces):
        return True

    # Exclude disambiguation pages
    if (
        "disambiguation" in path
        or "disambiguation" in page_title
    ):
        return True

    # Exclude non-content query actions
    if any(
        item in query
        for item in ("action=edit", "action=history", "oldid=")
    ):
        return True

    # Exclude general UNESCO listing and nomination pages
    if domain == "whc.unesco.org":

        excluded_unesco_paths = (
            "/en/list",
            "/en/nominations"
        )

        if path in excluded_unesco_paths:
            return True

    # Exclude Wikivoyage general UNESCO list
    if (
        domain == "en.wikivoyage.org"
        and path == "/wiki/unesco_world_heritage_list"
    ):
        return True

    return False


# ==========================================
# 5. Check robots.txt
# ==========================================

def can_visit(url):

    parsed = urlparse(url)

    domain = parsed.netloc
    robots_url = f"{parsed.scheme}://{domain}/robots.txt"

    if robots_url not in robots_cache:

        parser = RobotFileParser()

        try:

            response = session.get(
                robots_url,
                timeout=10
            )

            if response.status_code == 200:

                parser.parse(response.text.splitlines())
                robots_cache[robots_url] = parser

            elif response.status_code in (401, 403):

                robots_cache[robots_url] = None
                return False

            else:

                robots_cache[robots_url] = None
                return False

        except requests.RequestException:

            robots_cache[robots_url] = None
            return False

    parser = robots_cache[robots_url]

    if parser is None:
        return False

    return parser.can_fetch(
        HEADERS["User-Agent"],
        url
    )


# ==========================================
# 6. Check Tourism Content
# ==========================================

def is_tourism_page(title, content):

    keywords = [
        "travel",
        "tourism",
        "tourist",
        "hotel",
        "museum",
        "heritage",
        "historic",
        "historical",
        "destination",
        "attraction",
        "national park",
        "monument",
        "temple",
        "city",
        "country",
        "beach",
        "archaeological",
        "unesco",
        "culture",
        "visit",
        "cairo",
        "egypt"
    ]

    text = (title + " " + content).lower()

    has_keyword = any(
        keyword in text
        for keyword in keywords
    )

    return has_keyword and len(content) >= 200


# ==========================================
# 7. Extract Page Information
# ==========================================

def extract_page(url):

    try:

        response = session.get(
            url,
            timeout=20
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if "text/html" not in content_type:
            return None, []

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        final_url = normalize_url(response.url)

        # Get page title
        title = ""

        title_tag = soup.find("title")

        if title_tag is not None:
            title = title_tag.get_text(
                " ",
                strip=True
            )

        if not title:

            heading = soup.find("h1")

            if heading is not None:
                title = heading.get_text(
                    " ",
                    strip=True
                )

        # Extract links before removing elements
        links = []

        for tag in soup.find_all("a", href=True):

            href = tag.get("href")

            if not isinstance(href, str):
                continue

            href = href.strip()

            if not href:
                continue

            absolute_url = normalize_url(
                urljoin(final_url, href)
            )

            if (
                absolute_url
                and is_allowed_domain(absolute_url)
                and not is_excluded_page(absolute_url)
            ):

                if absolute_url not in links:
                    links.append(absolute_url)

        # General listing pages are used only to discover links.
        # They are never saved as documents.
        if is_excluded_page(final_url, title):
            return None, links

        # Remove unwanted tags
        unwanted_tags = [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript",
            "svg",
            "iframe",
            "form",
            "button",
            "input",
            "picture",
            "figure"
        ]

        for tag_name in unwanted_tags:

            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Remove navigation and reference sections
        unwanted_classes = [
            "navbox",
            "navigation",
            "navbar",
            "toc",
            "references",
            "reflist",
            "mw-references-wrap",
            "catlinks",
            "metadata",
            "sistersitebox",
            "portal",
            "printfooter",
            "mw-editsection",
            "infobox",
            "thumb",
            "gallery",
            "shortdescription"
        ]

        # Use a snapshot because elements may be removed
        for element in list(soup.find_all(True)):

            attrs = getattr(element, "attrs", None)

            if not isinstance(attrs, dict):
                continue

            classes = attrs.get("class") or []
            element_id = attrs.get("id") or ""

            if isinstance(classes, str):
                classes = [classes]

            class_text = " ".join(
                str(item) for item in classes
            ).lower()

            id_text = str(element_id).lower()

            if any(
                unwanted in class_text or unwanted in id_text
                for unwanted in unwanted_classes
            ):

                element.decompose()

        # Find main content
        main_content = soup.find(
            id="mw-content-text"
        )

        if main_content is None:
            main_content = soup.find("main")

        if main_content is None:
            main_content = soup.find("article")

        if main_content is None:
            main_content = soup.body

        if main_content is None:
            main_content = soup

        content = main_content.get_text(
            separator=" ",
            strip=True
        )

        content = re.sub(
            r"\s+",
            " ",
            content
        ).strip()

        # Validate extracted content
        if not title or not content:
            return None, links

        if not is_tourism_page(title, content):
            return None, links

        document = {
            "title": title,
            "url": final_url,
            "website_name": urlparse(final_url).netloc,
            "description": content[:500],
            "content": content
        }

        return document, links

    except requests.RequestException as error:

        print(
            "Request error:",
            url,
            error
        )

        return None, []

    except Exception:

        import traceback

        print("\nExtraction error:", url)
        traceback.print_exc()

        return None, []


# ==========================================
# 8. Save and Update Documents
# ==========================================

def save_documents(new_documents):

    os.makedirs(
        DATA_DIR,
        exist_ok=True
    )

    documents = []

    # Load existing documents
    if os.path.exists(DATA_FILE):

        try:

            with open(
                DATA_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                documents = json.load(file)

            if not isinstance(documents, list):
                documents = []

        except (json.JSONDecodeError, OSError):

            print(
                "Warning: Could not read existing documents."
            )

            documents = []

    documents_by_url = {}

    removed_count = 0
    duplicate_count = 0

    # Clean and deduplicate old documents
    for doc in documents:

        if not isinstance(doc, dict):

            removed_count += 1
            continue

        url = normalize_url(
            doc.get("url", "")
        )

        title = doc.get("title", "")

        if not url or is_excluded_page(url, title):

            removed_count += 1
            continue

        doc["url"] = url

        # Remove old image fields
        doc.pop("image_url", None)

        if url in documents_by_url:

            duplicate_count += 1
            continue

        documents_by_url[url] = doc

    added_count = 0
    updated_count = 0

    # Add or update new documents
    for new_doc in new_documents:

        url = normalize_url(
            new_doc.get("url", "")
        )

        if not url:
            continue

        if is_excluded_page(
            url,
            new_doc.get("title", "")
        ):
            continue

        new_doc["url"] = url

        new_doc.pop("image_url", None)

        if url in documents_by_url:

            documents_by_url[url].update(new_doc)

            updated_count += 1

        else:

            documents_by_url[url] = new_doc

            added_count += 1

    final_documents = list(
        documents_by_url.values()
    )

    # Save documents
    with open(
        DATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== Saving Results ==========")

    print("New documents added:", added_count)
    print("Existing documents updated:", updated_count)
    print("Old unwanted documents removed:", removed_count)
    print("Duplicate documents removed:", duplicate_count)
    print("Total saved documents:", len(final_documents))


# ==========================================
# 9. Main Crawler
# ==========================================

def crawl():

    print("\nStarting GlobeSeek Multi-Crawler...\n")

    queue = deque(
        normalize_url(url)
        for url in SEED_URLS
    )

    visited = set()

    collected_documents = []

    while queue and len(visited) < MAX_PAGES:

        url = normalize_url(
            queue.popleft()
        )

        if not url or url in visited:
            continue

        if not is_allowed_domain(url):
            continue

        if is_excluded_page(url):
            # Allow the UNESCO list seed as a link-discovery page
            parsed = urlparse(url)

            is_unesco_list = (
                parsed.netloc.lower() == "whc.unesco.org"
                and parsed.path.lower().rstrip("/") == "/en/list"
            )

            if not is_unesco_list:
                continue

        visited.add(url)

        print(
            f"[{len(visited)}/{MAX_PAGES}] Crawling: {url}"
        )

        if not can_visit(url):

            print(
                "Blocked by robots.txt or robots check failed."
            )

            continue

        document, links = extract_page(url)

        if document:

            collected_documents.append(document)

            print(
                "Tourism page collected:",
                document["title"]
            )

        # Add discovered links
        for link in links:

            link = normalize_url(link)

            if (
                link
                and link not in visited
                and link not in queue
                and is_allowed_domain(link)
                and not is_excluded_page(link)
            ):

                queue.append(link)

        time.sleep(REQUEST_DELAY)

    # Save collected documents
    save_documents(collected_documents)

    print("\n========== Crawling Finished ==========")

    print("Visited pages:", len(visited))

    print(
        "Collected tourism pages:",
        len(collected_documents)
    )


# ==========================================
# 10. Run Crawler
# ==========================================

if __name__ == "__main__":
    crawl()


import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import json
from pathlib import Path


def extract_page(url):
    headers = {
        "User-Agent": "GlobeSeekBot/1.0 (Educational Search Engine)"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Extract title
        title = soup.title.get_text(strip=True) if soup.title else "No Title"

        # Extract description
        description_tag = soup.find(
            "meta",
            attrs={"name": "description"}
        )

        description = (
            description_tag.get("content", "")
            if description_tag else ""
        )

        # Extract main content
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        content = soup.get_text(separator=" ", strip=True)

        # Extract links
        links = []

        for link in soup.find_all("a", href=True):
            full_url = urljoin(url, link["href"])

            if full_url.startswith(("http://", "https://")):
                links.append(full_url)

        return {
            "title": title,
            "url": response.url,
            "website_name": response.url.split("/")[2],
            "description": description,
            "content": content,
            "links": list(set(links))
        }

    except requests.RequestException as error:
        print("Error:", error)
        return None


def save_document(document):
    data_folder = Path(__file__).resolve().parent.parent / "data"
    data_folder.mkdir(exist_ok=True)

    file_path = data_folder / "documents.json"

    documents = []

    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as file:
            documents = json.load(file)

    # Avoid duplicate URLs
    existing_urls = {doc["url"] for doc in documents}

    if document["url"] not in existing_urls:

        saved_document = document.copy()
        saved_document.pop("links", None)

        documents.append(saved_document)

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                documents,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("Document saved successfully!")

    else:
        print("This URL already exists!")


if __name__ == "__main__":

    test_url = "https://en.wikivoyage.org/wiki/Paris"

    print("Starting GlobeSeek Crawler...")

    page = extract_page(test_url)

    if page:
        print("\nTitle:", page["title"])
        print("Website:", page["website_name"])
        print("Description:", page["description"][:200])
        print("Content:", page["content"][:500])
        print("Number of links:", len(page["links"]))

        save_document(page)

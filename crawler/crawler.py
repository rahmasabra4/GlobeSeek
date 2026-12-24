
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
        title = (
            soup.title.get_text(strip=True)
            if soup.title else "No Title"
        )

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
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header"
        ]):
            tag.decompose()

        content = soup.get_text(
            separator=" ",
            strip=True
        )

        # Extract links
        links = []

        for link in soup.find_all("a", href=True):

            full_url = urljoin(
                response.url,
                link["href"]
            )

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

    data_folder = (
        Path(__file__).resolve().parent.parent / "data"
    )

    data_folder.mkdir(exist_ok=True)

    file_path = data_folder / "documents.json"

    documents = []

    if file_path.exists():

        with open(file_path, "r", encoding="utf-8") as file:
            documents = json.load(file)

    # Find existing document
    existing_document = next(
        (
            doc for doc in documents
            if doc["url"] == document["url"]
        ),
        None
    )

    saved_document = document.copy()
    saved_document.pop("links", None)

    if existing_document:

        # Update existing document
        existing_document.update(saved_document)

        # Remove old image field if it exists
        existing_document.pop("image_url", None)

        print("Existing document updated!")

    else:

        documents.append(saved_document)

        print("Document saved successfully!")

    # Save documents
    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            documents,
            file,
            ensure_ascii=False,
            indent=4
        )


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

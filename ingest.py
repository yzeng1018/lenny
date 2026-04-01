"""
ingest.py — Ingest Lenny's content + personal knowledge sources into ChromaDB.

Data sources:
  1. GitHub repo (LennysNewsletter/lennys-newsletterpodcastdata) — existing
  2. Lenny's Substack (lennysnewsletter.com) — new: scrapes free articles + paid if cookie set
  3. Personal sources (sources/) — new: .md notes, .pdf books, URLs

Usage:
    python ingest.py

Env vars:
    SUBSTACK_SESSION   Optional. Your Substack session cookie for paid articles.
                       Get it from browser DevTools → Application → Cookies →
                       substack.com → value of "substack.sid"
"""

import json
import os
import re
import time
from pathlib import Path

import requests
import yaml
import chromadb
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

# ── Config ────────────────────────────────────────────────────────────────────

GITHUB_RAW = "https://raw.githubusercontent.com/LennysNewsletter/lennys-newsletterpodcastdata/main"
SUBSTACK_API = "https://www.lennysnewsletter.com/api/v1"
SUBSTACK_WEB = "https://www.lennysnewsletter.com"

DATA_DIR = Path("data")
SOURCES_DIR = Path("sources")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "lenny"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

console = Console()


# ── Text utilities ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks at paragraph boundaries."""
    chunks = []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current += "\n\n" + para
        else:
            chunks.append(current)
            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = overlap_text + "\n\n" + para

    if current:
        chunks.append(current)

    return chunks


def parse_frontmatter(content: str):
    """Extract YAML frontmatter and body from markdown."""
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                meta = {}
            return meta, parts[2].strip()
    return {}, content.strip()


def html_to_text(html: str) -> str:
    """Strip HTML tags and return clean text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


# ── Source 1: GitHub repo ──────────────────────────────────────────────────────

def fetch_github_index() -> dict:
    r = requests.get(f"{GITHUB_RAW}/index.json", timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_github_file(filename: str) -> str:
    r = requests.get(f"{GITHUB_RAW}/{filename}", timeout=30)
    r.raise_for_status()
    return r.text


def load_github_items(index: dict) -> list[dict]:
    """Return list of items from the GitHub repo, with body text."""
    podcasts = index.get("podcasts", [])
    newsletters = index.get("newsletters", [])
    items = []

    for item in podcasts + newsletters:
        filename = item["filename"]
        content_type = "lenny_podcast" if filename.startswith("podcasts/") else "lenny_newsletter"
        local_path = DATA_DIR / filename.replace("/", "_")

        if local_path.exists():
            content = local_path.read_text(encoding="utf-8")
        else:
            content = fetch_github_file(filename)
            local_path.write_text(content, encoding="utf-8")

        _, body = parse_frontmatter(content)
        if body:
            items.append({
                "id": filename,
                "title": item["title"],
                "date": str(item.get("date", "")),
                "guest": str(item.get("guest", "")),
                "source_type": content_type,
                "body": body,
            })

    return items


# ── Source 2: Lenny's Substack ─────────────────────────────────────────────────

def _substack_headers() -> dict:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; personal-rag/1.0)"}
    session_cookie = os.environ.get("SUBSTACK_SESSION", "")
    if session_cookie:
        headers["Cookie"] = f"substack.sid={session_cookie}"
    return headers


def fetch_substack_archive() -> list[dict]:
    """Fetch all posts from Substack archive API (paginated)."""
    posts = []
    offset = 0
    limit = 50
    headers = _substack_headers()

    while True:
        url = f"{SUBSTACK_API}/archive?sort=new&limit={limit}&offset={offset}"
        try:
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            console.print(f"[yellow]Substack archive fetch stopped at offset {offset}: {e}[/yellow]")
            break

        batch = r.json()
        if not batch:
            break
        posts.extend(batch)
        offset += limit
        time.sleep(0.5)  # be polite

    return posts


def fetch_substack_post_body(slug: str, headers: dict) -> str | None:
    """Fetch full post body via Substack API."""
    try:
        r = requests.get(f"{SUBSTACK_API}/posts/{slug}", headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        body_html = data.get("body_html", "")
        return html_to_text(body_html) if body_html else None
    except Exception:
        return None


def load_substack_items(existing_ids: set) -> list[dict]:
    """Fetch Lenny Substack posts not already in the GitHub repo."""
    console.print("[bold cyan]Fetching Substack archive...[/bold cyan]")
    posts = fetch_substack_archive()
    console.print(f"  Found [bold]{len(posts)}[/bold] posts in Substack archive")

    headers = _substack_headers()
    has_cookie = bool(os.environ.get("SUBSTACK_SESSION"))
    if not has_cookie:
        console.print("  [dim]No SUBSTACK_SESSION set — paid articles will be skipped[/dim]")

    items = []
    skipped_paid = 0
    cache_dir = DATA_DIR / "substack"
    cache_dir.mkdir(exist_ok=True)

    for post in posts:
        slug = post.get("slug", "")
        post_id = f"substack/{slug}"

        # Skip if already ingested from GitHub repo
        if post_id in existing_ids:
            continue

        audience = post.get("audience", "everyone")
        is_paid = audience != "everyone"

        if is_paid and not has_cookie:
            skipped_paid += 1
            continue

        post_type = post.get("type", "newsletter")
        if post_type == "podcast":
            source_type = "lenny_podcast"
        else:
            source_type = "lenny_newsletter"

        # Use cache to avoid re-fetching
        cache_file = cache_dir / f"{slug}.txt"
        if cache_file.exists():
            body = cache_file.read_text(encoding="utf-8")
        else:
            body = fetch_substack_post_body(slug, headers)
            if not body:
                continue
            cache_file.write_text(body, encoding="utf-8")
            time.sleep(0.3)

        guest = ""
        title = post.get("title", slug)
        date = str(post.get("post_date", ""))[:10]

        items.append({
            "id": post_id,
            "title": title,
            "date": date,
            "guest": guest,
            "source_type": source_type,
            "body": body,
        })

    if skipped_paid:
        console.print(
            f"  [yellow]Skipped {skipped_paid} paid articles.[/yellow] "
            f"Set [cyan]SUBSTACK_SESSION[/cyan] env var to include them."
        )

    return items


# ── Source 3: Personal sources ─────────────────────────────────────────────────

def load_markdown_notes() -> list[dict]:
    notes_dir = SOURCES_DIR / "notes"
    if not notes_dir.exists():
        return []

    items = []
    for path in sorted(notes_dir.glob("**/*.md")):
        content = path.read_text(encoding="utf-8")
        _, body = parse_frontmatter(content)
        if body:
            items.append({
                "id": f"personal/notes/{path.name}",
                "title": path.stem.replace("-", " ").replace("_", " ").title(),
                "date": "",
                "guest": "",
                "source_type": "personal_note",
                "body": body,
            })
    return items


def load_pdf_books() -> list[dict]:
    books_dir = SOURCES_DIR / "books"
    if not books_dir.exists():
        return []

    try:
        from pypdf import PdfReader
    except ImportError:
        console.print("[yellow]pypdf not installed — skipping PDF books. Run: pip install pypdf[/yellow]")
        return []

    items = []
    for path in sorted(books_dir.glob("**/*.pdf")):
        try:
            reader = PdfReader(str(path))
            pages_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text.strip())
            body = "\n\n".join(pages_text)
            if body:
                items.append({
                    "id": f"personal/books/{path.name}",
                    "title": path.stem.replace("-", " ").replace("_", " ").title(),
                    "date": "",
                    "guest": "",
                    "source_type": "personal_pdf",
                    "body": body,
                })
        except Exception as e:
            console.print(f"[yellow]Failed to read {path.name}: {e}[/yellow]")

    return items


def load_web_urls() -> list[dict]:
    urls_file = SOURCES_DIR / "web" / "urls.txt"
    if not urls_file.exists():
        return []

    urls = [line.strip() for line in urls_file.read_text().splitlines()
            if line.strip() and not line.startswith("#")]

    items = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; personal-rag/1.0)"}

    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")

            # Extract title
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else url

            # Clean body text
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            body = soup.get_text(separator="\n", strip=True)

            if body:
                items.append({
                    "id": f"personal/web/{url}",
                    "title": title,
                    "date": "",
                    "guest": "",
                    "source_type": "personal_web",
                    "body": body,
                })
            time.sleep(0.5)
        except Exception as e:
            console.print(f"[yellow]Failed to fetch {url}: {e}[/yellow]")

    return items


def load_personal_sources() -> list[dict]:
    if not SOURCES_DIR.exists():
        return []

    notes = load_markdown_notes()
    books = load_pdf_books()
    web = load_web_urls()

    total = len(notes) + len(books) + len(web)
    if total:
        console.print(
            f"[bold cyan]Personal sources:[/bold cyan] "
            f"{len(notes)} notes, {len(books)} PDFs, {len(web)} web pages"
        )
    return notes + books + web


# ── Ingest pipeline ────────────────────────────────────────────────────────────

def ingest_items(items: list[dict], collection, embed_model) -> int:
    """Chunk, embed, and store items into ChromaDB. Returns total chunks added."""
    total_chunks = 0

    for item in track(items, description="Embedding..."):
        chunks = chunk_text(item["body"])
        if not chunks:
            continue

        embeddings = embed_model.encode(chunks, show_progress_bar=False).tolist()
        ids = [f"{item['id']}__chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "title": item["title"],
                "filename": item["id"],
                "type": item["source_type"],
                "date": item["date"],
                "guest": item["guest"],
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]

        collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        total_chunks += len(chunks)

    return total_chunks


def main():
    DATA_DIR.mkdir(exist_ok=True)
    SOURCES_DIR.mkdir(exist_ok=True)
    (SOURCES_DIR / "notes").mkdir(exist_ok=True)
    (SOURCES_DIR / "books").mkdir(exist_ok=True)
    (SOURCES_DIR / "web").mkdir(exist_ok=True)

    urls_file = SOURCES_DIR / "web" / "urls.txt"
    if not urls_file.exists():
        urls_file.write_text("# Add URLs here, one per line\n# Lines starting with # are ignored\n")

    # ── Load all sources ──────────────────────────────────────────────────────
    console.print("[bold cyan]Fetching GitHub index...[/bold cyan]")
    index = fetch_github_index()
    github_items = load_github_items(index)
    console.print(f"  GitHub repo: [bold]{len(github_items)}[/bold] items")

    existing_ids = {item["id"] for item in github_items}
    substack_items = load_substack_items(existing_ids)
    console.print(f"  Substack: [bold]{len(substack_items)}[/bold] new items")

    personal_items = load_personal_sources()

    all_items = github_items + substack_items + personal_items
    console.print(f"\nTotal: [bold]{len(all_items)}[/bold] items to ingest\n")

    # ── Embedding model ───────────────────────────────────────────────────────
    console.print("[bold cyan]Loading embedding model...[/bold cyan]")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    console.print("[bold cyan]Initialising ChromaDB...[/bold cyan]")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
        console.print("[dim]Deleted existing collection.[/dim]")
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    # ── Ingest ────────────────────────────────────────────────────────────────
    total_chunks = ingest_items(all_items, collection, embed_model)

    console.print(
        f"\n[bold green]Done![/bold green] "
        f"[bold]{total_chunks}[/bold] chunks stored in ChromaDB at [dim]{CHROMA_DIR}/[/dim]"
    )


if __name__ == "__main__":
    main()

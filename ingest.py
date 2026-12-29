"""Turn uploads and web pages into searchable, citable chunks."""

from __future__ import annotations

import hashlib
import io
import ipaddress
import re
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import faiss
import numpy as np
import requests
import trafilatura
from bs4 import BeautifulSoup
from pypdf import PdfReader

CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
MAX_CHUNKS = 600  # per visitor, to protect shared memory
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_REDIRECTS = 5
MIN_TEXT_CHARS = 80
MAX_SITE_PAGES = 12  # extra pages read when a visitor adds a homepage
MAX_LISTED_PAGES = 80
SITE_SECONDS = 25
PAGE_LIST = " (page list)"
# Pages that say little about what a site offers, so they stay out of the page list.
GENERIC_PAGE = re.compile(
    r"about|our ?story|team|contact|blog|news|galler|testimonial|review|student|career|login|"
    r"sign ?(in|up)|register|cart|checkout|account|privacy|terms|policy|cookie|legal|sitemap|"
    r"faq|courses?$|home$",
    re.IGNORECASE,
)
TIMEOUT = (5, 15)
USER_AGENT = "Mozilla/5.0 (compatible; VoiceRAGAssistant/1.0)"

# (page, text). The page is a PDF page number, a web page's name, or None.
Pages = list[tuple[int | str | None, str]]
Embedder = Callable[[list[str]], np.ndarray]


class IngestError(Exception):
    """A problem with a source, worded for the visitor."""


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    kind: str  # "doc" or "web"
    page: int | str | None = None

    @property
    def label(self) -> str:
        if isinstance(self.page, str):
            return self.page
        return f"{self.source}, p. {self.page}" if self.page else self.source

    @property
    def search_text(self) -> str:
        """Text to embed, led by its source, since a passage may not name its subject."""
        if not isinstance(self.page, str):
            return f"{self.source}: {self.text}"
        if self.page.endswith(PAGE_LIST):  # a bare list of names matches poorly
            return (
                f"What courses, products, services and pages does {self.source} offer? "
                "The names of all of them."
            )
        return f"{page_title(self.page)}: {self.text}"


def extract_file(name: str, data: bytes) -> Pages:
    """Return (page number, text) pairs. TXT files have no page number."""
    if not data:
        raise IngestError(f"{name} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise IngestError(f"{name} is larger than 10 MB.")

    if name.lower().endswith(".txt"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
        if not text.strip():
            raise IngestError(f"{name} has no text.")
        return [(None, text)]

    if not name.lower().endswith(".pdf"):
        raise IngestError(f"{name} is not a PDF or TXT file.")

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are encrypted with an empty password and open normally.
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError(f"{name} is password-protected.")
        pages = [
            (n, page.extract_text() or "") for n, page in enumerate(reader.pages, 1)
        ]
    except IngestError:
        raise
    except Exception as exc:  # pypdf raises many types on malformed files
        raise IngestError(f"{name} could not be read. It may be damaged.") from exc

    pages = [(n, text) for n, text in pages if text.strip()]
    if not pages:
        raise IngestError(f"{name} has no selectable text. It looks like a scan.")
    return pages


def check_public_url(url: str) -> None:
    """Reject anything that is not a public http(s) address."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise IngestError("That doesn't look like a valid URL.") from exc
    if parts.scheme not in ("http", "https") or not host:
        raise IngestError("Enter a full web address starting with http:// or https://.")
    try:
        infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise IngestError(f"Couldn't find {host}. Check the address.") from exc
    if not all(
        ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos
    ):
        raise IngestError("Private and internal addresses are not allowed.")


def _download(
    url: str, types: tuple[str, ...] = ("html", "text/plain")
) -> tuple[str, bytes]:
    with requests.Session() as session:
        session.headers.update(
            {"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"}
        )
        for _ in range(MAX_REDIRECTS + 1):
            check_public_url(url)
            with session.get(
                url, timeout=TIMEOUT, stream=True, allow_redirects=False
            ) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers["location"])
                    continue
                host = urlsplit(url).hostname
                if resp.status_code in (401, 403, 429, 451):
                    raise IngestError(
                        f"{host} blocks automated access. Save the page as PDF and upload it."
                    )
                if resp.status_code >= 400:
                    raise IngestError(f"{host} returned an error ({resp.status_code}).")
                content_type = resp.headers.get("content-type", "text/html").lower()
                if not any(t in content_type for t in types):
                    raise IngestError(
                        "That link isn't a web page. Upload PDF or TXT files instead."
                    )
                body = bytearray()
                for block in resp.iter_content(65536):
                    body += block
                    if len(body) > MAX_PAGE_BYTES:
                        raise IngestError("That page is too large (over 3 MB).")
                return url, bytes(body)
    raise IngestError("That page redirects too many times.")


def html_to_text(html: bytes, url: str | None = None) -> str:
    text = (
        trafilatura.extract(html, url=url, include_comments=False, include_tables=True)
        or ""
    )
    if len(text) >= MIN_TEXT_CHARS:
        return text
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(
        ["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]
    ):
        tag.decompose()
    fallback = soup.get_text(" ", strip=True)
    return max(text, fallback, key=len)


def page_name(url: str) -> str:
    parts = urlsplit(url)
    return (parts.hostname or "").removeprefix("www.") + parts.path.rstrip("/")


def page_title(name: str) -> str:
    """Turn "site.com/aws-course" into "Aws Course"."""
    slug = unquote(name.rsplit("/", 1)[-1])
    return re.sub(r"[-_+]+", " ", re.sub(r"\.\w{2,5}$", "", slug)).strip().title()


def _robots(home: str) -> RobotFileParser:
    robots = RobotFileParser()
    try:
        _, body = _download(urljoin(home, "/robots.txt"), ("text",))
        robots.parse(body.decode("utf-8", "replace").splitlines())
    except (IngestError, requests.RequestException):
        robots.parse([])  # no rules published
    return robots


def _sitemap_urls(home: str, robots: RobotFileParser) -> list[str]:
    """Return the site's listed pages, highest priority first."""
    queue = list(robots.site_maps() or [])[:2] or [urljoin(home, "/sitemap.xml")]
    found = []
    for n in range(4):  # a sitemap can point to further sitemaps
        if n >= len(queue):
            break
        try:
            _, body = _download(queue[n], ("xml", "text"))
        except (IngestError, requests.RequestException):
            continue
        soup = BeautifulSoup(body, "xml")
        queue += [loc.get_text(strip=True) for loc in soup.select("sitemap > loc")]
        for entry in soup.select("url"):
            if loc := entry.find("loc"):
                priority = entry.find("priority")
                try:
                    weight = float(priority.get_text()) if priority else 0.5
                except ValueError:
                    weight = 0.5
                found.append((weight, loc.get_text(strip=True)))
    return [url for _, url in sorted(found, key=lambda item: -item[0])]


def _site_urls(home: str, html: bytes, robots: RobotFileParser) -> list[str]:
    """List other public pages on the same site, without duplicates."""
    links = [a["href"] for a in BeautifulSoup(html, "lxml").find_all("a", href=True)]
    urls, seen = [], {page_name(home)}
    for link in _sitemap_urls(home, robots) + links:
        try:
            url = urljoin(home, link.strip()).split("#")[0].split("?")[0]
            name = page_name(url)
        except ValueError:
            continue
        same_site = name.split("/")[0] == page_name(home).split("/")[0]
        is_file = re.search(
            r"\.(?!html?$|php$|aspx?$)[a-z0-9]{2,5}$", urlsplit(url).path.lower()
        )
        if (
            same_site
            and not is_file
            and name not in seen
            and robots.can_fetch(USER_AGENT, url)
        ):
            seen.add(name)
            urls.append(url)
    return urls


def _read_site(home: str, html: bytes, text: str) -> Pages:
    """Read a homepage plus the main pages it leads to."""
    urls = _site_urls(home, html, _robots(home))
    if not urls:
        return [(None, text)]
    pages: Pages = [(None, text)]
    titles = [page_title(page_name(u)) for u in urls]
    titles = [t for t in titles if t and not re.match(GENERIC_PAGE, t)][
        :MAX_LISTED_PAGES
    ]
    site = page_name(home)
    if titles:
        listing = f"All courses, products and topics on {site}: {'; '.join(titles)}."
        pages.append((site + PAGE_LIST, listing))

    def read(url: str) -> tuple[str, str]:
        final_url, body = _download(url)
        return page_name(final_url), html_to_text(body, final_url)

    results = {}
    pool = ThreadPoolExecutor(4)
    jobs = {pool.submit(read, url): n for n, url in enumerate(urls[:MAX_SITE_PAGES])}
    try:
        for job in as_completed(jobs, timeout=SITE_SECONDS):
            try:
                results[jobs[job]] = job.result()
            except (IngestError, requests.RequestException):
                continue  # one bad page shouldn't lose the rest
    except TimeoutError:
        pass  # keep what arrived in time
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    seen_lines = set(text.splitlines())
    for _, (name, page_text) in sorted(results.items()):
        lines = [line for line in page_text.splitlines() if line not in seen_lines]
        seen_lines.update(lines)  # drop menus and footers repeated on every page
        if len(" ".join(lines)) >= MIN_TEXT_CHARS:
            pages.append((name, "\n".join(lines)))
    return pages


def fetch_url(url: str) -> tuple[str, Pages]:
    """Read a public web page. For a homepage, also read the site's main pages."""
    url = url.strip()
    if url and "://" not in url:
        url = f"https://{url}"
    try:
        final_url, body = _download(url)
    except requests.Timeout as exc:
        raise IngestError("That site took too long to respond.") from exc
    except requests.RequestException as exc:
        raise IngestError("Couldn't connect to that site.") from exc
    text = html_to_text(body, final_url)
    pages: Pages = [(None, text)]
    if urlsplit(final_url).path in ("", "/"):
        pages = _read_site(final_url, body, text)
    if len(text) < MIN_TEXT_CHARS:
        pages = pages[1:]
    if not pages:
        raise IngestError(
            "No readable text on that page. It may need JavaScript; save it as PDF and upload it."
        )
    return page_name(final_url), pages


def chunk_text(
    text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    words = re.sub(r"\s+", " ", text).split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


@dataclass
class SourceIndex:
    """One visitor's sources, with a separate FAISS index per kind."""

    chunks: dict[str, list[Chunk]] = field(
        default_factory=lambda: {"doc": [], "web": []}
    )
    sources: list[tuple[str, str]] = field(default_factory=list)  # (kind, name)
    _faiss: dict[str, faiss.Index] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def __len__(self) -> int:
        return sum(len(c) for c in self.chunks.values())

    @property
    def kinds(self) -> list[str]:
        return [kind for kind, chunks in self.chunks.items() if chunks]

    def add(self, name: str, kind: str, pages: Pages, embed: Embedder) -> bool:
        """Index a source. Returns False if the same content is already there."""
        digest = hashlib.sha256(
            "\0".join([kind, *(t for _, t in pages)]).encode()
        ).hexdigest()
        if digest in self._seen:
            return False
        new = [
            Chunk(c, name, kind, page) for page, text in pages for c in chunk_text(text)
        ]
        if not new:
            raise IngestError(f"{name} has no text.")
        if len(self) + len(new) > MAX_CHUNKS:
            raise IngestError(
                f"{name} is too long for this demo. Clear some sources first."
            )
        vectors = np.asarray(embed([c.search_text for c in new]), dtype="float32")
        index = self._faiss.get(kind) or faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._faiss[kind] = index
        self.chunks[kind].extend(new)
        self.sources.append((kind, name))
        self._seen.add(digest)
        return True

    def search(
        self, vectors: np.ndarray, kind: str, k: int
    ) -> list[tuple[float, Chunk]]:
        """Return the k best chunks, scoring each by its best match to any query row."""
        chunks = self.chunks[kind]
        if not chunks:
            return []
        queries = np.atleast_2d(np.asarray(vectors, dtype="float32"))
        scores, ids = self._faiss[kind].search(queries, min(k, len(chunks)))
        best: dict[int, float] = {}
        for score, i in zip(scores.ravel(), ids.ravel(), strict=True):
            best[int(i)] = max(float(score), best.get(int(i), -1.0))
        ranked = sorted(best.items(), key=lambda item: -item[1])[:k]
        return [(score, chunks[i]) for i, score in ranked]

"""Tools for the GAIA Level 1 smolagents agent.

Provides web browsing, Wikipedia/arXiv search, attachment parsing
(CSV/TSV/Excel/PDF/DOCX/text), multimodal image/audio analysis via the
Gemini REST API, and YouTube transcript retrieval.
"""

import base64
import mimetypes
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_markdown
from smolagents import tool

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
WIKIPEDIA_USER_AGENT = (
    "GAIA-Level1-Agent/1.0 "
    "(https://github.com/aniketpangavhane/gaia-level1-agent; requests)"
)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
MAX_INLINE_BYTES = 18 * 1024 * 1024  # 18 MB safe ceiling for base64 inline_data
MAX_TEXT_OUTPUT = 15000

_RUNTIME_CONFIG: dict[str, Optional[str]] = {
    "api_key": None,
    "model_id": None,
}


def set_gemini_config(
    api_key: Optional[str] = None, model_id: Optional[str] = None
) -> None:
    """Configure runtime Gemini credentials/model used by multimodal tools."""
    if api_key is not None:
        _RUNTIME_CONFIG["api_key"] = api_key
    if model_id is not None:
        _RUNTIME_CONFIG["model_id"] = model_id


def get_gemini_api_key() -> str:
    """Resolve Gemini API key from runtime config or environment variables."""
    return (
        _RUNTIME_CONFIG.get("api_key")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()


def get_gemini_model() -> str:
    """Resolve Gemini model ID from runtime config or environment variables."""
    return (
        _RUNTIME_CONFIG.get("model_id")
        or os.getenv("GEMINI_MODEL")
        or DEFAULT_GEMINI_MODEL
    ).strip()


def _truncate(text: str, limit: int = MAX_TEXT_OUTPUT) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n\n... [truncated {len(text) - limit} characters]"


def _http_get(
    url: str,
    params: Optional[dict] = None,
    timeout: int = 25,
    headers: Optional[dict] = None,
) -> requests.Response:
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if "wikipedia.org" in url:
        req_headers["User-Agent"] = WIKIPEDIA_USER_AGENT
    if headers:
        req_headers.update(headers)
    response = requests.get(url, params=params, headers=req_headers, timeout=timeout)
    response.raise_for_status()
    return response


def call_gemini_generate_content(
    parts: list[dict],
    model_id: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    max_retries: int = 3,
    timeout: int = 90,
) -> str:
    """Call Gemini REST generateContent with retries on transient errors."""
    resolved_key = (api_key or get_gemini_api_key()).strip()
    if not resolved_key:
        raise ValueError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Set it in your environment or Hugging Face Space secrets."
        )

    resolved_model = (model_id or get_gemini_model()).strip()
    url = GEMINI_GENERATE_URL.format(model=resolved_model)
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": temperature},
    }

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": resolved_key,
                },
                json=payload,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_seconds = 2 ** (attempt + 1)
                last_error = RuntimeError(
                    f"Gemini API HTTP {resp.status_code}: {resp.text[:300]}"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_seconds)
                    continue
                raise last_error

            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {data}")
            content_parts = (candidates[0].get("content") or {}).get("parts") or []
            texts = [p.get("text", "") for p in content_parts if p.get("text")]
            return "\n".join(texts).strip()
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise

    raise RuntimeError(f"Gemini API call failed: {last_error}")


def _guess_mime_type(path: Path, fallback: str) -> str:
    ext = path.suffix.lower()
    explicit = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".mp3": "audio/mp3",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or fallback


def _read_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = []
    for para in root.findall(".//w:p", ns):
        texts = [node.text for node in para.findall(".//w:t", ns) if node.text]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def extract_youtube_video_id(url_or_id: str) -> str:
    """Extract the 11-character YouTube video ID from a URL or bare ID."""
    value = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    parsed = urlparse(value)
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        candidate = parsed.path.strip("/").split("/")[0]
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
            return candidate

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and re.fullmatch(r"[A-Za-z0-9_-]{11}", qs["v"][0]):
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        for marker in ("shorts", "embed", "live", "v"):
            if marker in parts:
                idx = parts.index(marker)
                if idx + 1 < len(parts) and re.fullmatch(
                    r"[A-Za-z0-9_-]{11}", parts[idx + 1]
                ):
                    return parts[idx + 1]

    match = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})", value)
    if match:
        return match.group(1)

    raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id}")


@tool
def web_search(query: str, max_results: int = 8) -> str:
    """Search the web using DuckDuckGo and return titles, URLs, and snippets.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return (1-10).

    Returns:
        Formatted search results, or an informative message if none are found.
    """
    limit = max(1, min(int(max_results), 10))
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=limit))
        if not results:
            return f"No web search results found for '{query}'. Try rephrasing or using wikipedia_search."

        lines = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "").strip()
            href = item.get("href", "").strip()
            body = item.get("body", "").strip()
            lines.append(f"{idx}. {title}\n   URL: {href}\n   {body}")
        return _truncate("\n\n".join(lines))
    except Exception as exc:
        return f"Web search error for '{query}': {exc}. Try rephrasing or using wikipedia_search."


@tool
def visit_webpage(url: str) -> str:
    """Fetch a webpage by URL and return its readable content as Markdown.

    Args:
        url: The full HTTP/HTTPS URL of the webpage to fetch.

    Returns:
        Markdown text extracted from the webpage (truncated if very long),
        or an error message if fetching fails.
    """
    try:
        resp = _http_get(url, timeout=25)
        content_type = resp.headers.get("Content-Type", "").lower()
        if "application/json" in content_type or "text/plain" in content_type:
            return _truncate(resp.text)

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
            tag.decompose()

        main_content = (
            soup.find(id="mw-content-text")
            or soup.find("article")
            or soup.find("main")
            or soup.body
            or soup
        )
        markdown = html_to_markdown(str(main_content), heading_style="ATX")
        markdown = re.sub(r"\n{3,}", "\n\n", markdown)
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        header = f"# {title}\nURL: {resp.url}\n\n" if title else f"URL: {resp.url}\n\n"
        return _truncate(header + markdown)
    except Exception as exc:
        return f"Error fetching webpage '{url}': {exc}"


@tool
def wikipedia_search(query: str, max_results: int = 3) -> str:
    """Search English Wikipedia and return the extract of the top matching article.

    Args:
        query: Topic, person, event, or exact article title to search for.
        max_results: Maximum number of search candidates to inspect (1-5).

    Returns:
        The title, URL, and text extract of the best matching Wikipedia article,
        plus related candidate titles.
    """
    api_url = "https://en.wikipedia.org/w/api.php"
    limit = max(1, min(int(max_results), 5))
    try:
        search_resp = _http_get(
            api_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            headers={"Api-User-Agent": WIKIPEDIA_USER_AGENT},
        )
        results = search_resp.json().get("query", {}).get("search", [])
        if not results:
            return f"No Wikipedia results found for '{query}'."

        top_title = results[0]["title"]
        other_titles = [item["title"] for item in results[1:]]

        extract_resp = _http_get(
            api_url,
            params={
                "action": "query",
                "prop": "extracts|info",
                "inprop": "url",
                "explaintext": 1,
                "redirects": 1,
                "titles": top_title,
                "format": "json",
            },
            headers={"Api-User-Agent": WIKIPEDIA_USER_AGENT},
        )
        pages = extract_resp.json().get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        extract = page.get("extract", "").strip()
        full_url = page.get("fullurl", "")

        header = f"Wikipedia Article: {page.get('title', top_title)}\nURL: {full_url}\n"
        if other_titles:
            header += f"Other matching titles: {', '.join(other_titles)}\n"
        header += "\n"
        return _truncate(header + (extract or "No extract available."))
    except Exception as exc:
        return f"Error searching Wikipedia for '{query}': {exc}"


@tool
def arxiv_search(query: str, max_results: int = 5) -> str:
    """Search arXiv papers by keywords, title, or author name.

    Args:
        query: Search query for arXiv (e.g., paper title or topic keywords).
        max_results: Maximum number of papers to return (1-10).

    Returns:
        Formatted list of matching arXiv papers with titles, authors, dates,
        links, and abstracts.
    """
    limit = max(1, min(int(max_results), 10))
    try:
        resp = _http_get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": limit,
            },
            timeout=25,
        )
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        if not entries:
            return f"No arXiv papers found for '{query}'."

        formatted = []
        for idx, entry in enumerate(entries, start=1):
            title = " ".join(
                (entry.findtext("atom:title", default="", namespaces=ns)).split()
            )
            summary = " ".join(
                (entry.findtext("atom:summary", default="", namespaces=ns)).split()
            )
            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            paper_id = entry.findtext("atom:id", default="", namespaces=ns)
            authors = [
                a.findtext("atom:name", default="", namespaces=ns)
                for a in entry.findall("atom:author", ns)
            ]
            formatted.append(
                f"{idx}. {title}\n"
                f"   Authors: {', '.join(authors[:8])}\n"
                f"   Published: {published}\n"
                f"   URL: {paper_id}\n"
                f"   Summary: {summary[:800]}"
            )
        return _truncate("\n\n".join(formatted))
    except Exception as exc:
        return f"Error searching arXiv for '{query}': {exc}"


@tool
def analyze_image(file_path: str, question: str) -> str:
    """Analyze a local image file using Gemini vision capabilities.

    Args:
        file_path: Path to the local image file (PNG, JPG, WEBP, GIF, BMP).
        question: Specific question or instruction about what to inspect in the image.

    Returns:
        Detailed visual answer from Gemini, or an error message on failure.
    """
    try:
        path = Path(file_path)
        if not path.is_file():
            return f"Image file not found: {file_path}"
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > MAX_INLINE_BYTES:
            return (
                f"Image file '{path.name}' is too large for inline analysis "
                f"({len(raw_bytes)} bytes)."
            )
        mime_type = _guess_mime_type(path, "image/png")
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        parts = [
            {"text": question},
            {"inline_data": {"mime_type": mime_type, "data": encoded}},
        ]
        return call_gemini_generate_content(parts=parts, temperature=0.0)
    except Exception as exc:
        return f"Error analyzing image '{file_path}': {exc}"


@tool
def transcribe_audio(
    file_path: str,
    question: str = (
        "Provide an accurate, verbatim transcript of this audio. "
        "Include every spoken word, number, name, item, and instruction."
    ),
) -> str:
    """Transcribe or answer a question about a local audio file using Gemini.

    Args:
        file_path: Path to the local audio file (MP3, WAV, M4A, OGG, FLAC, AAC).
        question: Specific transcription or QA instruction for the audio.

    Returns:
        Transcript or answer from Gemini, or an error message on failure.
    """
    try:
        path = Path(file_path)
        if not path.is_file():
            return f"Audio file not found: {file_path}"
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > MAX_INLINE_BYTES:
            return (
                f"Audio file '{path.name}' is too large for inline analysis "
                f"({len(raw_bytes)} bytes)."
            )
        mime_type = _guess_mime_type(path, "audio/mp3")
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        parts = [
            {"text": question},
            {"inline_data": {"mime_type": mime_type, "data": encoded}},
        ]
        return call_gemini_generate_content(parts=parts, temperature=0.0)
    except Exception as exc:
        return f"Error transcribing audio '{file_path}': {exc}"


@tool
def read_attachment(file_path: str) -> str:
    """Read and extract contents from a local attached file.

    Supports spreadsheets (.xlsx, .xls), tabular data (.csv, .tsv), PDF (.pdf),
    Word documents (.docx), plain text/code/data files (.txt, .md, .py, .json,
    .xml, .html), images (.png, .jpg, etc.), and audio (.mp3, .wav, etc.).

    Args:
        file_path: Absolute or relative path to the attached file on disk.

    Returns:
        Extracted text or structured preview of the file contents.
    """
    try:
        path = Path(file_path)
        if not path.is_file():
            return f"File not found: {file_path}"

        ext = path.suffix.lower()

        if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
            return analyze_image(
                str(path),
                "Describe everything visible in this image precisely, including "
                "all text, numbers, symbols, labels, positions, and visual details.",
            )

        if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}:
            return transcribe_audio(str(path))

        if ext in {".xlsx", ".xls"}:
            import pandas as pd

            excel = pd.ExcelFile(path)
            sections = [f"Excel file: {path.name}\nSheets: {excel.sheet_names}"]
            for sheet_name in excel.sheet_names:
                df = excel.parse(sheet_name)
                sections.append(
                    f"\n--- Sheet: {sheet_name} (shape: {df.shape}) ---\n"
                    f"{df.to_string(index=False)}"
                )
            return _truncate("\n".join(sections))

        if ext in {".csv", ".tsv"}:
            import pandas as pd

            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(path, sep=sep)
            return _truncate(
                f"Tabular file: {path.name} (shape: {df.shape})\n"
                f"Columns: {list(df.columns)}\n\n{df.to_string(index=False)}"
            )

        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                pages.append(f"--- Page {idx} ---\n{page.extract_text() or ''}")
            return _truncate(f"PDF file: {path.name} ({len(reader.pages)} pages)\n\n" + "\n\n".join(pages))

        if ext == ".docx":
            return _truncate(f"DOCX file: {path.name}\n\n{_read_docx_text(path)}")

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1", errors="replace")
        return _truncate(f"File: {path.name}\n\n{content}")
    except Exception as exc:
        return f"Error reading attachment '{file_path}': {exc}"


@tool
def youtube_transcript(url_or_id: str) -> str:
    """Fetch the transcript of a YouTube video given its URL or video ID.

    Args:
        url_or_id: Full YouTube URL (watch, youtu.be, shorts, embed) or 11-char ID.

    Returns:
        Timestamped transcript text, or an error message if unavailable.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        video_id = extract_youtube_video_id(url_or_id)
        if hasattr(YouTubeTranscriptApi, "fetch"):
            snippets = YouTubeTranscriptApi().fetch(video_id)
            lines = [
                f"[{int(s.start // 60):02d}:{int(s.start % 60):02d}] {s.text}"
                for s in snippets
            ]
        else:
            raw = YouTubeTranscriptApi.get_transcript(video_id)
            lines = [
                f"[{int(item['start'] // 60):02d}:{int(item['start'] % 60):02d}] "
                f"{item['text']}"
                for item in raw
            ]
        return _truncate(f"YouTube Transcript ({video_id}):\n\n" + "\n".join(lines))
    except Exception as exc:
        return f"Error fetching YouTube transcript for '{url_or_id}': {exc}"

"""Build the context document corpus (data/corpus.csv) from English Wikipedia.

Pages are read from their public article URLs (https://en.wikipedia.org/wiki/<title>), which Wikipedia's
robots.txt allows; /w/ and /api/ (search, backlinks, the action API) are disallowed for generic clients, so they
are not used. Requests are serial with a pause between them.

The article list is built in tiers (data/corpus_seeds.json):
  tier 0  the assigned person;
  tier 1  every article linked from the person's article;
  tier 2  articles linked from the "hub" articles (people, places, events and works tied to her): from their
          prose paragraphs, or from anywhere in the article for hubs marked "all" (e.g. an event's result
          tables); tier-2 pages over MAX_TIER2_WORDS words are left out;
  extra   selected titles: articles that mention her (found by scanning a Wikipedia dump with
          src/find_mentions.py) and near-miss articles about similar people, sites and events.
Each page becomes one row: title, pageid (Wikipedia's page id) and plain text in the style of the course corpus
(bbasavar/wiki-corpus-v1): headings and paragraphs separated by blank lines, list items and table rows one per
line, references and navigation boxes removed. The infobox is kept as "Label: value" lines under the lead.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

USER_AGENT = "QA11697-HW4-CorpusBuilder/1.0 (educational course project; serial requests)"
BASE_URL = "https://en.wikipedia.org/wiki/"
PAUSE_SECONDS = 1.0
MIN_WORDS = 25
MAX_TIER2_WORDS = 10_000  # tier-2 links to country, empire and city overviews add bulk, not coverage

# Sections that hold no article prose.
SKIP_SECTIONS = {
    "references", "notes", "footnotes", "citations", "sources", "external links", "further reading",
    "see also", "notes and references", "references and notes", "bibliography and references", "gallery",
    "explanatory notes", "general and cited sources", "cited sources", "works cited", "general sources",
    "notes and citations",
}
NAMESPACES = {
    "file", "image", "category", "help", "template", "template talk", "special", "wikipedia", "portal", "talk",
    "user", "user talk", "module", "draft", "mos", "wp", "wikt", "s", "commons", "media", "book", "timedtext",
}
DROP_SELECTORS = [
    "style", "script", "link", "meta", "sup.reference", "sup.noprint", "span.mw-editsection", ".mw-ref",
    ".reflist", ".mw-references-wrap", ".navbox", ".navbox-styles", ".hatnote", ".shortdescription",
    ".sistersitebox", ".side-box", ".metadata", ".ambox", ".noprint", ".mw-cite-backlink", "figure",
    ".thumb", ".gallery", ".sidebar", ".portalbox", ".mw-empty-elt", "span.sortkey", ".geo-nondefault",
    ".infobox-image", "img", ".plainlinks.hlist", ".authority-control", ".bday", ".dday", ".noexcerpt",
    '[style*="display:none"]', '[style*="display: none"]',
]


def fetch(title: str, session: requests.Session) -> str | None:
    """HTML of /wiki/<title>, following redirects; None for missing pages."""
    url = BASE_URL + quote(title.replace(" ", "_"), safe="()_,'-.!:")
    for attempt in range(5):
        response = session.get(url, timeout=30)
        if response.status_code == 404:
            return None
        if response.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.text
    raise RuntimeError(f"giving up on {title}")


def _js_value(html: str, name: str):
    match = re.search(rf'"{name}":("(?:[^"\\]|\\.)*"|-?\d+|true|false|null)', html)
    return json.loads(match.group(1)) if match else None


def _text(node: Tag) -> str:
    text = node.get_text(" ", strip=False)
    text = re.sub(r"\s+", " ", text).strip()
    # get_text(" ") puts spaces before punctuation that followed an inline tag: undo the common cases.
    text = re.sub(r"\s+([,.;:!?)\]%])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return text


def _table_rows(table: Tag) -> list[str]:
    rows = []
    for row in table.find_all("tr"):
        cells = [_text(cell) for cell in row.find_all(["th", "td"], recursive=False)]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _infobox_lines(infobox: Tag) -> list[str]:
    for selector in DROP_SELECTORS:
        for node in infobox.select(selector):
            node.decompose()
    for line_break in infobox.find_all("br"):
        line_break.replace_with(", ")
    for item in infobox.find_all("li"):
        item.append(", ")
    lines = []
    for row in infobox.find_all("tr"):
        label, value = row.find("th", class_="infobox-label"), row.find("td", class_="infobox-data")
        if label and value:
            label_text, value_text = _text(label), re.sub(r"(,\s*)+$", "", _text(value)).replace(", ,", ",")
            if label_text and value_text:
                lines.append(f"{label_text}: {value_text}")
    return lines


def _is_disambiguation(html: str) -> bool:
    return 'id="disambigbox"' in html or '"Disambiguation pages"' in html


def _heading(node: Tag) -> tuple[int, str] | None:
    if node.name in ("h2", "h3", "h4", "h5"):
        heading = node
    elif node.name == "div" and "mw-heading" in (node.get("class") or []):
        heading = node.find(["h2", "h3", "h4", "h5"])
    else:
        return None
    return (int(heading.name[1]), _text(heading)) if heading else None


def _link_title(href: str) -> str | None:
    """Article title of an internal link (absolute, /wiki/ or ./ form); None for other namespaces and URLs."""
    for prefix in ("https://en.wikipedia.org/wiki/", "//en.wikipedia.org/wiki/", "/wiki/", "./"):
        if href.startswith(prefix):
            href = href[len(prefix) :]
            break
    else:
        return None
    title = unquote(href.split("#")[0].split("?")[0]).replace("_", " ").strip()
    if not title or (":" in title and title.split(":", 1)[0].strip().lower() in NAMESPACES):
        return None
    return title


def parse_article(html: str) -> dict:
    """{"title", "pageid", "revid", "text", "links", "prose_links"} for one article page."""
    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one("#mw-content-text .mw-parser-output")
    infobox = root.select_one("table.infobox") if root else None
    infobox_lines = _infobox_lines(infobox) if infobox else []
    links, prose_links = [], []
    if root is not None:
        for anchor in root.select("a[href]"):
            if anchor.find_parent(class_=["navbox", "reflist", "mw-references-wrap", "hatnote", "sidebar"]):
                continue
            title = _link_title(anchor["href"])
            if title:
                links.append(title)
                if anchor.find_parent("p"):
                    prose_links.append(title)
        if infobox is not None:
            infobox.decompose()
        for selector in DROP_SELECTORS:
            for node in root.select(selector):
                node.decompose()

    blocks: list[str] = []
    skip_level = None
    lead_done = False

    def visit(node: Tag) -> None:
        nonlocal skip_level, lead_done
        heading = _heading(node)
        if heading is not None:
            level, text = heading
            if not lead_done:
                lead_done = True
                blocks.extend(infobox_lines)
            if skip_level is not None and level > skip_level:
                return
            skip_level = level if text.lower() in SKIP_SECTIONS else None
            if skip_level is None and text:
                blocks.append(text)
            return
        if skip_level is not None:
            return
        if node.name in ("p", "blockquote"):
            text = _text(node)
            if text:
                blocks.append(text)
        elif node.name in ("ul", "ol"):
            items = [_text(item) for item in node.find_all("li", recursive=False)]
            items = [item for item in items if item]
            if items:
                blocks.append("\n".join(items))
        elif node.name == "dl":
            items = [_text(item) for item in node.find_all(["dt", "dd"])]
            items = [item for item in items if item]
            if items:
                blocks.append("\n".join(items))
        elif node.name == "table" and "wikitable" in (node.get("class") or []):
            rows = _table_rows(node)
            if rows:
                blocks.append("\n".join(rows))
        elif node.name in ("div", "section"):
            for child in node.children:
                if isinstance(child, Tag):
                    visit(child)

    if root is not None:
        for child in root.children:
            if isinstance(child, Tag):
                visit(child)
            elif type(child) is NavigableString and child.strip():  # skips HTML comments
                blocks.append(re.sub(r"\s+", " ", str(child)).strip())
    if not lead_done:
        blocks.extend(infobox_lines)

    return {
        "title": _js_value(html, "wgTitle"),
        "pageid": _js_value(html, "wgArticleId"),
        "revid": _js_value(html, "wgRevisionId"),
        "text": "\n\n".join(blocks),
        "links": list(dict.fromkeys(links)),
        "prose_links": list(dict.fromkeys(prose_links)),
        "disambiguation": _is_disambiguation(html),
    }


class Crawler:
    def __init__(self, cache_dir: Path):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, title: str) -> dict | None:
        """Parsed article, cached on disk by requested title (so re-runs make no requests)."""
        path = self.cache_dir / (quote(title, safe="") + ".html")
        if path.exists():
            html = path.read_text(encoding="utf-8")
        else:
            time.sleep(PAUSE_SECONDS)
            html = fetch(title, self.session)
            if html is None:
                print(f"missing: {title}", file=sys.stderr)
                return None
            path.write_text(html, encoding="utf-8")
        return parse_article(html)


def build(seeds: dict, crawler: Crawler) -> tuple[list[dict], list[dict]]:
    """Return (documents, provenance rows), deduplicated by pageid, in tier order."""
    documents: dict[int, dict] = {}
    provenance: list[dict] = []
    tiers: list[tuple[str, list[str]]] = []

    excluded = [re.compile(pattern) for pattern in seeds.get("exclude_patterns", [])]

    def add(title: str, tier: str) -> dict | None:
        if tier in ("1", "2") and (title in seeds.get("exclude", []) or any(rx.search(title) for rx in excluded)):
            return None
        article = crawler.get(title)
        if article is None or article["pageid"] in (None, 0):
            return None
        if tier == "2" and article["pageid"] not in documents and len(article["text"].split()) > MAX_TIER2_WORDS:
            return None
        if article["disambiguation"] or len(article["text"].split()) < MIN_WORDS:
            print(f"skipped ({'disambiguation' if article['disambiguation'] else 'too short'}): {title}", file=sys.stderr)
            return None
        if article["pageid"] not in documents:
            documents[article["pageid"]] = article
            provenance.append(
                {
                    "title": article["title"],
                    "pageid": article["pageid"],
                    "revid": article["revid"],
                    "tier": tier,
                    "requested_as": title,
                    "url": BASE_URL + quote(article["title"].replace(" ", "_")),
                }
            )
        return article

    person = add(seeds["person"], "0")
    tiers.append(("1", person["links"]))
    for tier, titles in tiers:
        for title in titles:
            add(title, tier)
    for hub in seeds.get("hubs", []):
        name, scope = (hub, "prose") if isinstance(hub, str) else (hub["title"], hub["links"])
        article = add(name, "hub")
        if article is None:
            print(f"hub not found: {name}", file=sys.stderr)
            continue
        for title in article["prose_links" if scope == "prose" else "links"]:
            add(title, "2")
    for title in seeds.get("extra", []):
        if add(title, "extra") is None:
            print(f"extra not found: {title}", file=sys.stderr)
    return list(documents.values()), provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=Path, default=Path("data/corpus_seeds.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/wiki_html"))
    parser.add_argument("--out", type=Path, default=Path("data/corpus.csv"))
    parser.add_argument("--provenance", type=Path, default=Path("data/corpus_provenance.jsonl"))
    args = parser.parse_args(argv)

    seeds = json.loads(args.seeds.read_text(encoding="utf-8"))
    documents, provenance = build(seeds, Crawler(args.cache_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "pageid", "text"])
        writer.writeheader()
        for document in documents:
            writer.writerow({key: document[key] for key in ("title", "pageid", "text")})
    with args.provenance.open("w", encoding="utf-8") as handle:
        for row in provenance:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    words = sum(len(document["text"].split()) for document in documents)
    print(f"{len(documents)} documents, {words:,} words -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

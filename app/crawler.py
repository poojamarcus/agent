"""Step 1 of the pipeline: download the Pomfret knowledge base.

help.pomfret.cloud runs on Wiki.js. Two facts about Wiki.js make crawling simple:

* Its public GraphQL endpoint (/graphql) lists every page (id, path, title,
  published flag) without a login, so we do not have to guess links.
* Page bodies are NOT available through GraphQL to anonymous users, but each
  page's HTML embeds the rendered article inside <template slot="contents">.

So we list pages with GraphQL, fetch each published page's HTML, pull the
article out of that template, and turn it into clean Markdown-ish text that
keeps headings, lists and tables (they matter for answering questions).

Run:  python -m app.crawler            -> writes data/pages.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx2 as httpx
from bs4 import BeautifulSoup, NavigableString, Tag

BASE_URL = "https://help.pomfret.cloud"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USER_AGENT = "pomfret-support-bot-crawler/1.0"

LIST_QUERY = "{pages{list{id path title locale isPublished updatedAt}}}"


def list_pages(client: httpx.Client) -> list[dict]:
    """Return every published English page from the Wiki.js GraphQL API."""
    r = client.post(f"{BASE_URL}/graphql", json={"query": LIST_QUERY})
    r.raise_for_status()
    pages = r.json()["data"]["pages"]["list"]
    return [p for p in pages if p.get("isPublished") and p.get("locale", "en") == "en"]


# ---------------------------------------------------------------- HTML -> text

def _inline(node) -> str:
    """Flatten inline content, keeping link text and collapsing whitespace."""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name == "a" and "toc-anchor" in (node.get("class") or []):
        return ""  # the "¶" anchor Wiki.js adds to headings
    if node.name == "br":
        return "\n"
    if node.name == "img":
        alt = node.get("alt") or ""
        return f"[image: {alt}]" if alt else ""
    return "".join(_inline(c) for c in node.children)


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _cell(td: Tag) -> str:
    """A table cell; list items / paragraphs inside it are joined with '; '."""
    parts = td.find_all(["li", "p"])
    if parts:
        texts = [_clean(_inline(p)).replace("\n", " ") for p in parts if not p.find(["li", "p"])]
        return "; ".join(t for t in texts if t)
    return _clean(_inline(td)).replace("\n", " ")


def _table(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [_cell(td) for td in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    width = rows[0].count("|") - 1
    rows.insert(1, "|" + " --- |" * width)
    return "\n".join(rows)


def _blocks(node: Tag, out: list[str], depth: int = 0) -> None:
    """Walk block-level elements and append Markdown lines to `out`."""
    for child in node.children:
        if isinstance(child, NavigableString):
            t = _clean(str(child))
            if t:
                out.append(t)
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name
        if name in ("script", "style", "template"):
            continue
        if re.fullmatch(r"h[1-6]", name):
            t = _clean(_inline(child))
            if t:
                out.append("#" * int(name[1]) + " " + t)
        elif name in ("p", "blockquote", "figcaption", "summary"):
            t = _clean(_inline(child))
            if t:
                out.append(("> " if name == "blockquote" else "") + t)
        elif name in ("ul", "ol"):
            for i, li in enumerate(child.find_all("li", recursive=False), 1):
                bullet = f"{i}." if name == "ol" else "-"
                nested = li.find_all(["ul", "ol"], recursive=False)
                for n in nested:
                    n.extract()
                t = _clean(_inline(li))
                if t:
                    out.append("  " * depth + f"{bullet} {t}")
                for n in nested:
                    _blocks(BeautifulSoup(f"<div>{n}</div>", "html.parser").div, out, depth + 1)
        elif name == "table":
            t = _table(child)
            if t:
                out.append(t)
        elif name == "pre":
            out.append("```\n" + child.get_text() .strip() + "\n```")
        elif name in ("div", "section", "figure", "article", "details", "tbody", "span", "main"):
            _blocks(child, out, depth)
        else:
            t = _clean(_inline(child))
            if t:
                out.append(t)


def html_to_text(contents_html: str) -> str:
    soup = BeautifulSoup(contents_html, "html.parser")
    out: list[str] = []
    _blocks(soup, out)
    text = "\n\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_page(html: str) -> tuple[str, str]:
    """Return (description, article_text) from a Wiki.js page."""
    m = re.search(r'<template slot="contents">(.*?)</template>', html, re.S)
    if not m:
        return "", ""
    desc_m = re.search(r'<page[^>]*\sdescription="([^"]*)"', html)
    desc = BeautifulSoup(desc_m.group(1), "html.parser").get_text() if desc_m else ""
    return desc.strip(), html_to_text(m.group(1))


# ------------------------------------------------------------------- driver

def crawl(out_path: Path, delay: float = 0.3) -> list[dict]:
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client:
        pages = list_pages(client)
        print(f"Found {len(pages)} published pages", file=sys.stderr)
        results = []
        for p in sorted(pages, key=lambda p: p["path"]):
            url = f"{BASE_URL}/en/{p['path']}"
            try:
                r = client.get(url)
                r.raise_for_status()
            except httpx.HTTPError as e:
                print(f"  ! {url}: {e}", file=sys.stderr)
                continue
            desc, text = extract_page(r.text)
            if len(text) < 40:
                print(f"  - skipped (empty) {url}", file=sys.stderr)
                continue
            results.append({
                "id": p["id"],
                "url": url,
                "path": p["path"],
                "title": (p["title"] or "").strip(),
                "description": desc,
                "updated_at": p.get("updatedAt"),
                "text": text,
            })
            print(f"  + {len(text):>6} chars  {url}", file=sys.stderr)
            time.sleep(delay)  # be polite to the site
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(len(r["text"]) for r in results)
    print(f"Saved {len(results)} pages ({total:,} chars) to {out_path}", file=sys.stderr)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DATA_DIR / "pages.json")
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between requests")
    args = ap.parse_args()
    crawl(args.out, args.delay)


if __name__ == "__main__":
    main()

"""Resolve, download and text-extract related-work papers from arXiv.

Usage (conda env: loopattn):
    conda run -n loopattn python related_work/fetch_papers.py resolve   # verify ids / search titles
    conda run -n loopattn python related_work/fetch_papers.py download  # pdf -> pdfs/, text -> txt/
"""
import json
import re
import sys
import time
from pathlib import Path

import fitz  # pymupdf
import requests

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers.json"
API = "https://export.arxiv.org/api/query"
UA = {"User-Agent": "LoopAttention-related-work/0.1 (skywong0014@gmail.com)"}


def parse_entries(xml):
    out = []
    for e in xml.split("<entry>")[1:]:
        i = re.search(r"<id>https?://arxiv.org/abs/(.*?)</id>", e)
        t = re.search(r"<title>(.*?)</title>", e, re.S)
        p = re.search(r"<published>(.*?)</published>", e)
        if i and t:
            out.append({
                "id": re.sub(r"v\d+$", "", i.group(1)),
                "title": " ".join(t.group(1).split()),
                "published": p.group(1)[:10] if p else "",
            })
    return out


def api(params):
    for attempt in range(4):
        r = requests.get(API, params=params, headers=UA, timeout=60)
        if r.status_code == 200 and "<feed" in r.text:
            return r.text
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"arXiv API failed: {r.status_code}")


def resolve():
    papers = json.loads(PAPERS.read_text())
    ids = [p["arxiv"] for p in papers if p.get("arxiv")]
    got = {e["id"]: e for e in parse_entries(api({"id_list": ",".join(ids), "max_results": 100}))}
    for p in papers:
        if p.get("arxiv"):
            e = got.get(p["arxiv"])
            print(f"[id ] {p['key']:<22} {p['arxiv']:<12} {e['published'] if e else '??':<10} "
                  f"{e['title'] if e else 'NOT FOUND'}")
    for p in papers:
        if not p.get("arxiv") and p.get("query"):
            time.sleep(3)
            res = parse_entries(api({"search_query": p["query"], "max_results": 5}))
            print(f"[srch] {p['key']}  ({p['query']})")
            for e in res:
                print(f"         {e['id']:<12} {e['published']} {e['title']}")


def download():
    papers = json.loads(PAPERS.read_text())
    for p in papers:
        aid = p.get("arxiv")
        if not aid:
            continue
        pdf = ROOT / "pdfs" / f"{p['key']}_{aid.replace('/', '_')}.pdf"
        txt = ROOT / "txt" / (pdf.stem + ".txt")
        if not pdf.exists():
            r = requests.get(f"https://arxiv.org/pdf/{aid}", headers=UA, timeout=120)
            if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                print(f"[fail] {p['key']} {aid} http={r.status_code}")
                continue
            pdf.write_bytes(r.content)
            time.sleep(3)
        if not txt.exists():
            with fitz.open(pdf) as doc:
                txt.write_text("\n".join(f"\n=== page {i+1} ===\n" + pg.get_text() for i, pg in enumerate(doc)))
        print(f"[ok  ] {p['key']:<22} {aid:<12} {txt.stat().st_size//1024:>5} KB text")


if __name__ == "__main__":
    if sys.argv[1] in ("resolve", "download"):
        {"resolve": resolve, "download": download}[sys.argv[1]]()


def discover():
    """Free-form arXiv searches to find additional (possibly competing) work."""
    for q in sys.argv[2:]:
        time.sleep(3)
        res = parse_entries(api({"search_query": q, "max_results": 12, "sortBy": "relevance"}))
        print(f"[q] {q}")
        for e in res:
            print(f"     {e['id']:<12} {e['published']} {e['title']}")


if __name__ == "__main__" and sys.argv[1] == "discover":
    discover()

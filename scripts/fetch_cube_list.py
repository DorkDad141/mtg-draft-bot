"""Download the current Arena Powered Cube card list from Wizards' announcement article.

    python scripts/fetch_cube_list.py
    python scripts/fetch_cube_list.py --url https://magic.wizards.com/en/news/mtg-arena/<new article>

Each cube run has an article on magic.wizards.com with the full card list (the section
with id="Cards", one <auto-card> tag per card). The list is saved to
data/cubes/arena_powered_cube.txt (one name per line; the file the other scripts read)
plus a dated copy, and the changes against the previous saved list are printed.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CUBE_DIR = REPO_ROOT / "data" / "cubes"
CUBE_FILE = CUBE_DIR / "arena_powered_cube.txt"
DEFAULT_URL = "https://magic.wizards.com/en/news/mtg-arena/arena-powered-cube-draft"


def card_list(page: str) -> list[str]:
    start = page.find('id="Cards"')
    if start < 0:
        raise ValueError('no card list (id="Cards") on the page')
    end = page.find("<footer", start)
    section = page[start:end if end > 0 else None]
    names = []
    for raw in re.findall(r"<auto-card[^>]*>(.*?)</auto-card>", section, re.S):
        name = html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
        if name and name not in names:
            names.append(name)
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL, help="The cube run's announcement article")
    args = ap.parse_args()

    req = urllib.request.Request(args.url, headers={"User-Agent": "Mozilla/5.0 (mtg-draft-bot)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = r.read().decode("utf-8", errors="replace")
    names = card_list(page)
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    print(f"{html.unescape(title.group(1)).strip() if title else args.url}: {len(names)} cards")
    if len(names) < 300:
        sys.exit("That looks too short for a cube list; nothing saved. Is this the right article?")

    old = CUBE_FILE.read_text(encoding="utf-8").splitlines() if CUBE_FILE.exists() else []
    CUBE_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(names) + "\n"
    CUBE_FILE.write_text(text, encoding="utf-8")
    (CUBE_DIR / f"arena_powered_cube_{date.today():%Y-%m-%d}.txt").write_text(text, encoding="utf-8")
    print(f"Saved to {CUBE_FILE}")
    if old:
        added = [n for n in names if n not in old]
        removed = [n for n in old if n not in names]
        print(f"Changes since the last saved list: {len(added)} in, {len(removed)} out")
        for n in added:
            print(f"  + {n}")
        for n in removed:
            print(f"  - {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fetch paper prices (Scryfall: TCGplayer market price, USD, non-foil) for Arena cards.

The price overlay (scripts/price_overlay.py) fetches the cards it needs by itself; this
fills the cache ahead of time so the first packs show prices at once.

    python scripts/fetch_prices.py --set TRK                  # every card of an Arena set
    python scripts/fetch_prices.py --cube Cube_-_Powered      # every card name in a 17Lands cube file
    python scripts/fetch_prices.py --logs                     # every card seen in your archived drafts
    python scripts/fetch_prices.py --set TRK --force          # refetch even if fetched today

Prices go to data/prices/prices.json. "≈" marks a stand-in price: the Arena printing has
no paper version (Alchemy, Arena-only sets, the Arena cube's own printings, ...), so the
cheapest regular non-foil paper printing of the card is used. "n/a": never printed on paper.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.prices.scryfall import DAY, PriceBook  # noqa: E402


def set_cards(db: ArenaCardDB, code: str) -> list[int]:
    seen, out = set(), []
    for c in db._cards.values():
        if c.set_code == code and c.rarity not in ("token", "basic") and (c.name, c.collector_number) not in seen:
            seen.add((c.name, c.collector_number))
            out.append(c.grp_id)
    return out


def cube_cards(db: ArenaCardDB, cube: str) -> list[int]:
    """Card names from a 17Lands draft file's columns, one Arena printing each.
    Which printing Arena's cube uses is only known once it shows up in a pack, so this
    mainly fills the per-name stand-in prices; exact prices are quick to add live."""
    raw = REPO_ROOT / "data" / "raw" / f"draft_data_public.{cube}.PremierDraft.csv.gz"
    if not raw.exists():
        sys.exit(f"{raw.name} not found. Run: python scripts/download_17lands.py --set \"{cube}\" "
                 f"--event PremierDraft --types draft")
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
    names = [h[len("pack_card_"):] for h in header if h.startswith("pack_card_")]
    out = []
    for n in names:
        g = db.grp_for_name(n.strip('"'))
        if g is not None:
            out.append(g)
    print(f"{len(out)}/{len(names)} cube card names found in Arena's card database")
    return out


def log_cards(paths) -> list[int]:
    from mtgdraft.reader import ArenaLogReader
    from mtgdraft.reader.archive import open_log
    r = ArenaLogReader()
    for p in paths:
        r.feed(open_log(p))
    return sorted({c for d in r.drafts.values() for cards in d.packs.values() for c in cards}
                  | {c for d in r.drafts.values() for c in (d.final_pool or [])})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", default=[], help="Arena set code(s), e.g. TRK")
    ap.add_argument("--cube", help="17Lands cube name, e.g. Cube_-_Powered (needs its draft data in data/raw)")
    ap.add_argument("--logs", nargs="*", type=Path,
                    help="Arena logs to take cards from (default: logs/archive/*.gz)")
    ap.add_argument("--force", action="store_true", help="Refetch even prices fetched in the last day")
    ap.add_argument("--top", type=int, default=15, help="Show the N most valuable cards")
    args = ap.parse_args()
    if not (args.set or args.cube or args.logs is not None):
        ap.error("give --set, --cube and/or --logs")

    db = ArenaCardDB()
    grps: list[int] = []
    for code in args.set:
        got = set_cards(db, code.upper())
        print(f"{code.upper()}: {len(got)} cards")
        grps += got
    if args.cube:
        grps += cube_cards(db, args.cube)
    if args.logs is not None:
        paths = args.logs or [Path(p) for p in sorted(glob.glob(str(REPO_ROOT / "logs" / "archive" / "*.gz")))]
        got = log_cards(paths)
        print(f"{len(got)} cards seen in {len(paths)} log(s)")
        grps += got
    grps = sorted(set(grps))

    book = PriceBook(db, max_age=0 if args.force else DAY)
    fresh = sum(1 for g in grps if book.fresh(g))
    n = book.ensure(grps, progress=lambda msg: print("  " + msg, flush=True))
    print(f"Fetched {n} prices ({fresh} were already fresh). Saved to {book.path}")

    rows = [(db.name(g), book.get(g)) for g in grps]
    exact = sum(1 for _, p in rows if p and p.exact)
    stand_in = sum(1 for _, p in rows if p and not p.exact and p.usd is not None)
    none = sum(1 for _, p in rows if not p or p.usd is None)
    print(f"\n{exact} exact Arena printing, {stand_in} stand-in printing (≈), {none} no paper price")
    priced = sorted((r for r in rows if r[1] and r[1].usd is not None), key=lambda r: -r[1].usd)
    if priced:
        print(f"\nMost valuable:")
        for name, p in priced[:args.top]:
            print(f"  {p.label():>10}  {name[:40]:<40} {p.printing}")
    missing = sorted({name for name, p in rows if not p or p.usd is None})
    if missing:
        print(f"\nNo paper price ({len(missing)}): " + ", ".join(missing[:30]) + (" ..." if len(missing) > 30 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

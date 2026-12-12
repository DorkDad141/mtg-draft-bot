"""Download card art ahead of a draft, so both overlays place their badges instantly.

The overlays find cards on screen by matching each card's art. Art that isn't cached
yet is downloaded from Scryfall the first time the card shows up in a pack, which can
hold up a pack for several seconds. Run this once per new cube list or set:

    python scripts/prefetch_card_images.py --cube-list          # every Arena printing of the cube
    python scripts/prefetch_card_images.py --set FDN             # a regular set

Images go to data/card_images/. Safe to run while an overlay is running (network only;
files are written atomically).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.overlay.images import CardImageCache  # noqa: E402

CUBE_FILE = REPO_ROOT / "data" / "cubes" / "arena_powered_cube.txt"


def cube_cards(db: ArenaCardDB, path: Path) -> list[tuple[int, str, str | None]]:
    """Every Arena printing of every card on the list (the cube can use any of them)."""
    db.grp_for_name("")                                    # builds db._by_name_all
    names = [n.strip() for n in path.read_text(encoding="utf-8").splitlines() if n.strip()]
    return [(c.grp_id, c.name, c.set_code) for n in names for c in db._by_name_all.get(n, [])]


def set_cards(db: ArenaCardDB, set_code: str) -> list[tuple[int, str, str | None]]:
    return [(c.grp_id, c.name, c.set_code) for c in db._cards.values()
            if c.set_code == set_code and c.rarity != "token"]


def main() -> int:
    for s in (sys.stdout, sys.stderr):              # ≈ € etc. even when output is piped
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-list", nargs="?", const=CUBE_FILE, type=Path, default=None,
                    help=f"Card list file (default {CUBE_FILE.relative_to(REPO_ROOT)})")
    ap.add_argument("--set", help="Arena set code, e.g. FDN")
    args = ap.parse_args()
    if not args.cube_list and not args.set:
        args.cube_list = CUBE_FILE
    db, ic = ArenaCardDB(), CardImageCache()
    cards = cube_cards(db, args.cube_list) if args.cube_list else []
    if args.set:
        cards += set_cards(db, args.set)
    cached = lambda g, s: ic.path(g, s).exists() or ic.path(g, s).with_suffix(".missing").exists()  # noqa: E731
    todo = [c for c in dict.fromkeys(cards) if not cached(c[0], c[2])]
    print(f"{len(cards)} printings, {len(cards) - len(todo)} already cached; downloading {len(todo)}"
          f" (about {len(todo) * 0.4 / 60:.0f} min)", flush=True)
    t0 = time.time()
    n = ic.prefetch(todo, progress=lambda i, k: print(f"  {i}/{k}  [{time.time() - t0:.0f}s]", flush=True))
    print(f"Done: {n}/{len(todo)} downloaded; the rest have no image on Scryfall "
          f"(the overlay can't find those on screen).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

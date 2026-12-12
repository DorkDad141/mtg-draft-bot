"""Per card: how often drafters who had it in their pool, in decks of its colors, played it
(17Lands public game data).

A card's model value is learned from decks that played it. Cards that need a special deck
(Portal to Phyrexia, Zuran Orb, combo pieces) are played only when that deck came together,
so their value overstates what they're worth to a typical pick. The play rate measures
that. Computed on the training drafts only (split_label == 0), one row per deck build.

    python scripts/play_rates.py --set Cube_-_Powered --event PremierDraft
Saves data/models/play_rates.<set>.<event>.json: {card: [played, in pool]}.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.model.games import split_label  # noqa: E402

MODELS = REPO_ROOT / "data" / "models"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="Cube_-_Powered")
    ap.add_argument("--event", default="PremierDraft")
    args = ap.parse_args()
    path = REPO_ROOT / "data" / "raw" / f"game_data_public.{args.set}.{args.event}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    deck = [c for c in header if c.startswith("deck_")]
    side = ["sideboard_" + c[5:] for c in deck]
    cols = ["draft_id", "build_index", "main_colors", "splash_colors"] + deck + side
    info = ArenaCardDB().by_name()
    # Card colors as a 5-bit mask (WUBRG); cards we can't look up count as colorless.
    bit = {c: 1 << i for i, c in enumerate("WUBRG")}
    def mask(s):
        return sum(bit.get(ch, 0) for ch in str(s) if ch in bit)
    cmask = np.array([mask(getattr(info.get(n[5:]), "colors", "") or "") for n in deck])
    played = np.zeros(len(deck)); have = np.zeros(len(deck))
    seen = set()
    for chunk in pd.read_csv(path, usecols=cols, chunksize=50_000):
        chunk = chunk[split_label(chunk["draft_id"].to_numpy()) == 0]
        key = chunk["draft_id"].astype(str) + "/" + chunk["build_index"].astype(str)
        first = ~key.duplicated() & ~key.isin(seen)
        seen.update(key[first])
        c = chunk[first]
        d = c[deck].to_numpy() > 0
        s = c[side].to_numpy() > 0
        # Only builds whose colors (main + splash) cover the card: was it left out anyway?
        dm = np.array([mask(a) | mask(b) for a, b in zip(c["main_colors"].fillna(""), c["splash_colors"].fillna(""))])
        on = (cmask[None, :] & ~dm[:, None]) == 0
        played += (d & on).sum(0); have += ((d | s) & on).sum(0)
    out = {name[5:]: [int(p), int(h)] for name, p, h in zip(deck, played, have)}
    dst = MODELS / f"play_rates.{args.set}.{args.event}.json"
    dst.write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(seen):,} deck builds; saved {dst.relative_to(REPO_ROOT)}")
    r = sorted(((p / h, n, h) for n, (p, h) in out.items() if h >= 100), key=lambda x: x[0])
    print("Lowest play rates:", ", ".join(f"{n} {v:.0%}" for v, n, _ in r[:12]))
    print("Highest:", ", ".join(f"{n} {v:.0%}" for v, n, _ in r[-6:]))
    for n in ("Portal to Phyrexia", "Zuran Orb", "Mana Drain", "Sowing Mycospawn", "Lightning Bolt"):
        if n in out:
            print(f"  {n}: {out[n][0] / max(out[n][1], 1):.0%} of {out[n][1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

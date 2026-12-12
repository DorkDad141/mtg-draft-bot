"""How much should the mana-aware scorer reward mana sources for fixing?

Replays held-out 17Lands drafts (validation and test splits, as in eval_picks.py) with
the mana-aware scorer's fixing bonus scaled, or limited to lands, and reports agreement
with human picks (all / strong drafters) and the wins-per-agreement association. Also
reports, per variant, how often its top card is a nonland mana source and how often the
human took that card.

    python scripts/eval_fixing.py --set Cube_-_Powered --max-drafts 1500
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.model.drafts import PickData, load_picks  # noqa: E402
from mtgdraft.model.games import split_label  # noqa: E402
from mtgdraft.model.scorer import load_scorer  # noqa: E402
from scripts.eval_picks import STRONG_GAMES, STRONG_WR, outcome_regression, pick_stats  # noqa: E402

VARIANTS = {"fixing x1 (current)": (1.0, True), "fixing x0.5": (0.5, True), "fixing x0.25": (0.25, True),
            "lands only x1": (1.0, False), "no fixing": (0.0, True)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="Cube_-_Powered")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--max-drafts", type=int, default=1500)
    args = ap.parse_args()
    t0 = time.time()
    info = ArenaCardDB().by_name()
    base = load_scorer(args.set, args.event, card_info=info, live=False)
    names = list(base.card_names)
    rock = np.array([bool(base.mana.produces[i].any()) and not base._is_land[i] for i in range(len(names))])
    raw = REPO_ROOT / "data" / "raw" / f"draft_data_public.{args.set}.{args.event}.csv.gz"
    allp = load_picks(raw, names, keep_draft=lambda d: split_label(d) > 0, cache_tag="valtest")
    lab = split_label(allp.meta["draft_id"].to_numpy())
    for split_name, sid in (("val", 1), ("test", 2)):
        m_ = lab == sid
        ids = set(sorted(set(allp.meta["draft_id"][m_]))[:args.max_drafts])
        m_ &= allp.meta["draft_id"].isin(ids).to_numpy()
        keep = np.flatnonzero(m_ & (np.diff(allp.pack.indptr) > 1) & (allp.pick >= 0))
        picks = PickData(allp.pack[keep], allp.pool[keep], allp.pick[keep], allp.meta.iloc[keep].reset_index(drop=True))
        m = picks.meta
        strong = ((m["user_game_win_rate_bucket"] >= STRONG_WR) & (m["user_n_games_bucket"] >= STRONG_GAMES)).to_numpy()
        late = (m["pack_number"] > 0).to_numpy()
        print(f"\n{split_name}: {picks.n:,} picks, {m['draft_id'].nunique():,} drafts  [{time.time() - t0:.0f}s]", flush=True)
        print(f"  {'':<20} {'top1':>6} {'strong':>7} {'P2-P3':>6} {'wins/agree':>12} {'top=rock':>9} {'human took it':>14}")
        for label, (fw, rf) in VARIANTS.items():
            sc = copy.copy(base)
            sc.fixing_weight, sc.rock_fixing = fw, rf
            scores = sc.score_packs(picks.pool, picks.pack)
            top1, pct = pick_stats(scores, picks.pick)
            coef, se, _ = outcome_regression(picks.meta, top1)
            top = np.array([scores.indices[a + np.argmax(scores.data[a:b])] for a, b in
                            zip(scores.indptr[:-1], scores.indptr[1:])])
            tr = rock[top]
            print(f"  {label:<20} {top1.mean():6.3f} {top1[strong].mean():7.3f} {top1[late].mean():6.3f} "
                  f"{coef:+7.2f}±{se:.2f} {tr.mean():9.1%} {top1[tr].mean() if tr.any() else float('nan'):14.1%}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

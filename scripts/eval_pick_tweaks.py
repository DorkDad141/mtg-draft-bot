"""Test the mana-aware scorer's pick tweaks on held-out 2025 drafts (val, then test):
early-pick power blend (early_tau), play-rate discount (play_beta), on-color land bonus.

    python scripts/eval_pick_tweaks.py --stage single     # each setting alone, val split
    python scripts/eval_pick_tweaks.py --stage combo --early 4 --play 1 --land 0.005
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.model.drafts import PickData, load_picks  # noqa: E402
from mtgdraft.model.games import split_label  # noqa: E402
from mtgdraft.model.scorer import fetch_names, load_scorer  # noqa: E402
from scripts.eval_picks import STRONG_GAMES, STRONG_WR, outcome_regression, pick_stats  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="Cube_-_Powered")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--max-drafts", type=int, default=1500)
    ap.add_argument("--stage", choices=["single", "combo"], default="single")
    ap.add_argument("--splits", default="val")
    ap.add_argument("--early", type=float, nargs="*", default=[2, 4, 8])
    ap.add_argument("--play", type=float, nargs="*", default=[0.5, 1, 2])
    ap.add_argument("--land", type=float, nargs="*", default=[0.002, 0.005, 0.01, 0.02])
    args = ap.parse_args()
    t0 = time.time()
    info = ArenaCardDB().by_name()
    base = load_scorer(args.set, args.event, card_info=info, live=False)
    names = list(base.card_names)
    rates = json.loads((REPO_ROOT / "data" / "models" / f"play_rates.{args.set}.{args.event}.json").read_text())
    fetch = fetch_names(names)
    land_idx = np.flatnonzero(base._is_land & ~base._is_basic)

    def variant(early=0.0, play=0.0, land=0.0):
        sc = copy.copy(base)
        sc.early_tau, sc.play_beta, sc.land_bonus = early, play, land
        sc.play_rates, sc.fetch_names = rates, fetch
        sc.prepare_extras()
        return sc

    if args.stage == "single":
        grid = [("current", {})] + [(f"early tau {x:g}", {"early": x}) for x in args.early] + \
               [(f"play beta {x:g}", {"play": x}) for x in args.play] + \
               [(f"land bonus {x:g}", {"land": x}) for x in args.land]
    else:
        e, pl, la = args.early[0], args.play[0], args.land[0]
        grid = [("current", {}), (f"early {e:g}", {"early": e}), (f"early {e:g} + play {pl:g}", {"early": e, "play": pl}),
                (f"early {e:g} + play {pl:g} + land {la:g}", {"early": e, "play": pl, "land": la})]

    raw = REPO_ROOT / "data" / "raw" / f"draft_data_public.{args.set}.{args.event}.csv.gz"
    allp = load_picks(raw, names, keep_draft=lambda d: split_label(d) > 0, cache_tag="valtest")
    lab = split_label(allp.meta["draft_id"].to_numpy())
    for split_name in args.splits.split(","):
        sid = {"val": 1, "test": 2}[split_name]
        m_ = lab == sid
        ids = set(sorted(set(allp.meta["draft_id"][m_]))[:args.max_drafts])
        m_ &= allp.meta["draft_id"].isin(ids).to_numpy()
        keep = np.flatnonzero(m_ & (np.diff(allp.pack.indptr) > 1) & (allp.pick >= 0))
        picks = PickData(allp.pack[keep], allp.pool[keep], allp.pick[keep], allp.meta.iloc[keep].reset_index(drop=True))
        m = picks.meta
        strong = ((m["user_game_win_rate_bucket"] >= STRONG_WR) & (m["user_n_games_bucket"] >= STRONG_GAMES)).to_numpy()
        early_pk = ((m["pack_number"] == 0) & (m["pick_number"] <= 3)).to_numpy()
        landpk = np.isin(picks.pick, land_idx) & ~((m["pack_number"] == 0) & (m["pick_number"] < 4)).to_numpy()
        print(f"\n{split_name}: {picks.n:,} picks, {m['draft_id'].nunique():,} drafts  [{time.time() - t0:.0f}s]", flush=True)
        print(f"  {'':<34} {'top1':>6} {'strong':>7} {'P1p1-4':>7} {'pct':>6} {'human-land pct':>14} {'wins/agree':>12}")
        for label, kw in grid:
            scores = variant(**kw).score_packs(picks.pool, picks.pack)
            top1, pct = pick_stats(scores, picks.pick)
            coef, se, _ = outcome_regression(picks.meta, top1)
            print(f"  {label:<34} {top1.mean():6.3f} {top1[strong].mean():7.3f} {top1[early_pk].mean():7.3f} "
                  f"{pct.mean():6.3f} {pct[landpk].mean():14.3f} {coef:+7.2f}±{se:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

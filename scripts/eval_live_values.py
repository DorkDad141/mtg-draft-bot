"""Check the live-stat card values (update_live_values.py) on cards the model does know.

Hides random cards the model knows *and* that have live 17Lands stats, as if they were
new, then replays held-out 17Lands drafts of the set and compares versions of the
mana-aware scorer:
  full model       the real values (the ceiling)
  ranked last      hidden cards get no value (what happens to new cards without this)
  typical card     hidden cards valued as a typical card (median), colors' average synergy
  live+color syn   value from live stats, synergy = colors' average (the first version)
  live+text syn    value from live stats, synergy guessed from rules text (current)
and, to isolate the synergy guess, the hidden cards' true value with
  true+no syn / true+color syn / true+text syn
Reported: agreement with the human pick (top-1, and the human pick's percentile in the
ranking), for strong drafters too, the association of following the scorer with match
wins, and, for picks where the human took a hidden card, that card's percentile.

    python scripts/eval_live_values.py --set Cube_-_Powered --hide 145 --seeds 3

Caveat: the live stats come from the current cube run, the drafts from the 2025 run, so
this checks how well the method recovers the model's values, in that model's drafts.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import ctypes
import os

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.model import live_values as lv  # noqa: E402
from mtgdraft.model.drafts import PickData, load_picks  # noqa: E402
from mtgdraft.model.games import split_label  # noqa: E402
from mtgdraft.model.scorer import load_scorer  # noqa: E402
from scripts.eval_picks import STRONG_GAMES, STRONG_WR, outcome_regression, pick_stats  # noqa: E402
from scripts.update_live_values import SCORER_FIELDS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="Cube_-_Powered")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--hide", type=int, default=145, help="How many known cards to hide")
    ap.add_argument("--seeds", type=int, default=3, help="How many random hidden sets")
    ap.add_argument("--max-drafts", type=int, default=3000, help="Test drafts to replay (0 = all)")
    ap.add_argument("--arms", default="all", help="'all', or 'value' (skip the true-value synergy arms)")
    args = ap.parse_args()
    if os.name == "nt":                     # idle CPU priority: safe to run during a live draft
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    t0 = time.time()

    info = ArenaCardDB().by_name()
    base = load_scorer(args.set, args.event, card_info=info, live=False)
    names = list(base.card_names)
    kw = {f: getattr(base, f) for f in SCORER_FIELDS}
    cards = json.loads(lv.ratings_path(args.set, args.event).read_text(encoding="utf-8"))["cards"]
    feats = lv.live_features(cards)
    eligible = [n for n in names if n in feats and n in info and not base._is_basic[base._idx[n]]]
    print(f"{len(eligible)} known cards have live stats; hiding {args.hide} at a time, {args.seeds} seeds")

    raw = REPO_ROOT / "data" / "raw" / f"draft_data_public.{args.set}.{args.event}.csv.gz"
    allp = load_picks(raw, names, keep_draft=lambda d: split_label(d) > 0, cache_tag="valtest")
    lab = split_label(allp.meta["draft_id"].to_numpy())
    test = lab == 2
    if args.max_drafts:
        ids = set(sorted(set(allp.meta["draft_id"][test]))[:args.max_drafts])
        test &= allp.meta["draft_id"].isin(ids).to_numpy()
    keep = np.flatnonzero(test & (np.diff(allp.pack.indptr) > 1) & (allp.pick >= 0))
    picks = PickData(allp.pack[keep], allp.pool[keep], allp.pick[keep], allp.meta.iloc[keep].reset_index(drop=True))
    m = picks.meta
    strong = ((m["user_game_win_rate_bucket"] >= STRONG_WR) & (m["user_n_games_bucket"] >= STRONG_GAMES)).to_numpy()
    print(f"Replaying {picks.n:,} picks from {m['draft_id'].nunique():,} held-out drafts  [{time.time() - t0:.0f}s]")

    def scorer_with(values: dict | None, last: list[str] = ()):
        fm = copy.deepcopy(base.fm)
        if values:
            lv.apply_values(fm, names, values)            # all hidden cards already exist: no new rows
        for n in last:
            fm.w_card[base._idx[n]] = fm.w_card.min() - 1.0
            if fm.config.k:
                fm.V[base._idx[n]] = 0
        return lv.build_scorer(fm, names, info, **kw)

    def run(label, scorer, hidden_idx, rows):
        scores = scorer.score_packs(picks.pool, picks.pack)
        top1, pct = pick_stats(scores, picks.pick)
        coef, se, _ = outcome_regression(picks.meta, top1)
        took_hidden = np.isin(picks.pick, hidden_idx)
        late = took_hidden & (m["pack_number"] > 0).to_numpy()          # P2-P3: pools big enough for synergy
        rows.setdefault(label, []).append([top1.mean(), pct.mean(), top1[strong].mean(), coef, se,
                                           pct[took_hidden].mean() if took_hidden.any() else np.nan,
                                           pct[late].mean() if late.any() else np.nan])
        print(f"    {label:<15} top1 {top1.mean():.3f}  pct {pct.mean():.3f}  strong top1 {top1[strong].mean():.3f}"
              f"  wins/agree {coef:+.2f}±{se:.2f}  hidden-pick pct {rows[label][-1][5]:.3f}"
              f" (P2-P3 {rows[label][-1][6]:.3f})  [{time.time() - t0:.0f}s]", flush=True)

    rows: dict = {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        hidden = sorted(rng.choice(eligible, size=min(args.hide, len(eligible)), replace=False))
        hidden_idx = np.array([base._idx[n] for n in hidden])
        rest = [n for n in eligible if n not in set(hidden)]
        print(f"\nseed {seed}: hidden e.g. {', '.join(hidden[:6])} ...")
        values, diag = lv.impute(base.fm, names, info, feats, hidden, train=rest, scorer_kw=kw, synergy="color_mean")
        values_txt, _ = lv.impute(base.fm, names, info, feats, hidden, train=rest, scorer_kw=kw, synergy="text")
        print(f"    (fit on {diag['train_cards']} cards: CV rank corr {diag['cv_rank_corr']:.2f}; "
              f"hidden cards' estimate vs true value: rank corr "
              f"{_corr([values[n]['predicted_value'] for n in hidden], lv.effective_values(base)[hidden_idx]):.2f})")
        typical = {n: {"w": v["w"] - v["predicted_value"] + float(np.median(lv.effective_values(base)[
            [base._idx[r] for r in rest]])), "V": v["V"], "predicted_value": 0.0} for n, v in values.items()}
        if seed == 0:
            run("full model", base, hidden_idx, rows)
        else:
            rows["full model"].append(rows["full model"][0])
        run("ranked last", scorer_with(None, hidden), hidden_idx, rows)
        run("typical card", scorer_with(typical), hidden_idx, rows)
        run("live+color syn", scorer_with(values), hidden_idx, rows)
        run("live+text syn", scorer_with(values_txt), hidden_idx, rows)
        if args.arms == "all":
            true_eff = dict(zip(hidden, map(float, lv.effective_values(base)[hidden_idx])))
            for syn in ("zero", "color_mean", "text"):
                v, _ = lv.impute(base.fm, names, info, feats, hidden, train=rest, scorer_kw=kw,
                                 synergy=syn, values_override=true_eff)
                run({"zero": "true+no syn", "color_mean": "true+color syn", "text": "true+text syn"}[syn],
                    scorer_with(v), hidden_idx, rows)

    print(f"\nMean over {args.seeds} seeds ({picks.n:,} picks each):")
    print(f"  {'':<15} {'top1':>6} {'pct':>6} {'strong':>7} {'wins/agree':>11} {'hidden-pick pct':>16} {'(P2-P3)':>8}")
    for label, r in rows.items():
        a = np.nanmean(np.array(r), 0)
        print(f"  {label:<15} {a[0]:6.3f} {a[1]:6.3f} {a[2]:7.3f} {a[3]:+8.2f}±{a[4]:.2f} {a[5]:16.3f} {a[6]:8.3f}")
    full = np.nanmean(np.array(rows["full model"]), 0)
    last = np.nanmean(np.array(rows["ranked last"]), 0)
    live = np.nanmean(np.array(rows["live+text syn"]), 0)
    for i, name in ((0, "top-1 agreement"), (1, "pick percentile"), (5, "hidden-pick percentile")):
        gap = full[i] - last[i]
        if gap > 0:
            print(f"  live stats recover {100 * (live[i] - last[i]) / gap:.0f}% of the {name} lost by hiding cards")
    return 0


def _corr(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


if __name__ == "__main__":
    sys.exit(main())

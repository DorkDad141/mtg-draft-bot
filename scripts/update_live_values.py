"""Value the cards the deck model has never seen, from 17Lands' live card stats.

    python scripts/update_live_values.py                      # the Arena Powered Cube
    python scripts/update_live_values.py --set Cube_-_Powered --event PremierDraft

Downloads 17Lands' current card stats for the format (data/live/), learns how they map
to the model's card values on the cards both know, and saves values for the rest to
data/models/live.<set>.<event>.json. The draft assistant loads them automatically.
Rerun every few days during a cube run: more games make the estimates better.

The cards to value: every card in the live stats that the model lacks, plus (with
--cube-list, on by default for the cube) every card on the saved cube list.
See mtgdraft/model/live_values.py for the method; scripts/eval_live_values.py checks it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.model import live_values as lv  # noqa: E402
from mtgdraft.model.scorer import MODELS_DIR, load_scorer  # noqa: E402

CUBE_FILE = REPO_ROOT / "data" / "cubes" / "arena_powered_cube.txt"
SCORER_FIELDS = ("temperature", "replacement_quantile", "lane_beta", "slack", "splash_basics", "land_utility")


def main() -> int:
    for s in (sys.stdout, sys.stderr):              # ≈ € etc. even when output is piped
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="Cube_-_Powered", help="Model set code (default: the Arena Powered Cube)")
    ap.add_argument("--event", default="PremierDraft")
    ap.add_argument("--cube-list", type=Path, default=None,
                    help=f"Also value every card on this list (default for the cube: {CUBE_FILE.relative_to(REPO_ROOT)})")
    ap.add_argument("--no-fetch", action="store_true", help="Use the last downloaded stats")
    args = ap.parse_args()

    if args.no_fetch:
        data = json.loads(lv.ratings_path(args.set, args.event).read_text(encoding="utf-8"))
    else:
        data = lv.fetch_ratings(args.set, args.event)
    cards = data["cards"]
    games = sum(c.get("game_count") or 0 for c in cards) // 40
    print(f"17Lands live stats: {len(cards)} cards ({data['fetched_date']}), about {games:,} decks' games")

    info = ArenaCardDB().by_name()
    base = load_scorer(args.set, args.event, card_info=info, live=False)
    if base is None:
        sys.exit(f"No model for {args.set} {args.event}. Train one first (train_deck_model.py).")
    names = base.card_names
    known = set(names)
    wanted = [c["name"] for c in cards]
    cube_list = args.cube_list or (CUBE_FILE if args.set.startswith("Cube") and CUBE_FILE.exists() else None)
    if cube_list:
        wanted += [n.strip() for n in cube_list.read_text(encoding="utf-8").splitlines() if n.strip()]
    targets = [n for n in dict.fromkeys(wanted) if n not in known and n in info]
    skipped = [n for n in dict.fromkeys(wanted) if n not in known and n not in info]
    print(f"Model knows {len(set(wanted) & known)} of these cards; valuing {len(targets)} it doesn't."
          + (f" Not in Arena's card database (start Arena to update it): {', '.join(skipped)}" if skipped else ""))

    feats = lv.live_features(cards)
    kw = {f: getattr(base, f) for f in SCORER_FIELDS}
    values, diag = lv.impute(base.fm, names, info, feats, targets, scorer_kw=kw)
    out = {"set": args.set, "event": args.event, "made": time.time(), "stats_date": data["fetched_date"],
           "source": data["source"], "diagnostics": diag, "cards": values}
    path = MODELS_DIR / f"live.{args.set}.{args.event}.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Fit on {diag['train_cards']} known cards: cross-validated rank correlation "
          f"{diag['cv_rank_corr']:.2f} with the model's own values (lambda {diag['lambda']:g})")
    print("Feature weights (standardized): " + ", ".join(f"{k} {v:+.3f}" for k, v in diag["coef"].items()))
    if diag["no_stats"]:
        print(f"No live stats yet (valued as a typical card): {', '.join(diag['no_stats'])}")
    ranked = sorted(values.items(), key=lambda kv: -kv[1]["predicted_value"])
    print("\nHighest-valued new cards:")
    for n, v in ranked[:15]:
        print(f"  {v['predicted_value']:+.3f}  {n}")
    print("Lowest:")
    for n, v in ranked[-5:]:
        print(f"  {v['predicted_value']:+.3f}  {n}")
    print(f"\nSaved {path.relative_to(REPO_ROOT)}. The draft assistant uses it from its next start.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Price overlay for MTG Arena drafts: paper price and price rank of every pack card, and
the running value of your main deck.

Separate from the draft assistant (scripts/draft_assistant.py): no ranking, no blackout.
Run one or the other.

Live (start this, then draft in Arena; windowed or borderless; Detailed Logs on):
    python scripts/price_overlay.py

Each pack card gets a badge "#rank $price" (rank 1 = most expensive in the pack), and the
panel lists the pack by price, then your picks with the main-deck and sideboard totals.
Every pick counts as main deck until you click it in the panel (Arena does not log
sideboard moves during the draft). When you submit your deck, the main deck / sideboard
split from Arena's log is used. Basic lands added in deckbuilding are not counted.

Prices: Scryfall's daily TCGplayer market price (USD, non-foil), cached in
data/prices/prices.json; fill the cache ahead of time with scripts/fetch_prices.py.
"≈" = stand-in price (the Arena printing has no paper version, so the cheapest regular
paper printing of the card is used); "n/a" = no paper price.

Rehearse without Arena:
    python scripts/price_overlay.py --sim-17lands TRK --fake-screen
    python scripts/price_overlay.py --sim-logs logs/archive/Player_2026-05-09_210845.log.gz --fake-screen
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import scripts.draft_assistant as sim  # noqa: E402  (simulation helpers only)
from mtgdraft.assistant import _grab_screen, grab_full_screen  # noqa: E402
from mtgdraft.carddb import ArenaCardDB  # noqa: E402
from mtgdraft.prices.assistant import PriceAssistant  # noqa: E402
from mtgdraft.prices.decklog import PriceLogReader  # noqa: E402
from mtgdraft.prices.scryfall import DAY, PriceBook  # noqa: E402
from mtgdraft.reader import default_arena_log_path  # noqa: E402
from mtgdraft.reader.archive import archive_logs, open_log  # noqa: E402

# Own simulated log, so a price rehearsal never mixes with a draft-assistant rehearsal.
sim.SIM_LOG = REPO_ROOT / "data" / "sim" / "Player_prices.log"


def deck_line(event_name: str, main: dict, side: dict) -> str:
    """A simulated deck submission (EventSetDeckV3 request)."""
    import json
    import uuid
    deck = {"MainDeck": [{"cardId": c, "quantity": n} for c, n in main.items()],
            "Sideboard": [{"cardId": c, "quantity": n} for c, n in side.items()]}
    req = {"EventName": event_name, "Deck": deck}
    j = {"id": str(uuid.uuid4()), "request": json.dumps(req, separators=(",", ":"))}
    return f"[UnityCrossThreadLogger]==> EventSetDeckV3 {json.dumps(j, separators=(',', ':'))}"


def sim_deck_steps(paths, draft_prefix) -> list:
    """The submitted deck of the draft sim_steps_logs replays (same choice of draft), if any."""
    src = PriceLogReader()
    for p in paths:
        src.feed(open_log(p))
    src.finalize()
    drafts = list(src.drafts.values())
    if draft_prefix:
        drafts = [d for d in drafts if d.draft_id.startswith(draft_prefix)]
    if not drafts:
        return []
    d = max(reversed(drafts), key=lambda d: len(d.picks) + len(d.inferred))
    deck = src.decks.get(d.draft_id)
    if deck is None:
        return []
    return [(3.0, deck_line(deck.event_name or d.event_name or "Unknown_Draft", deck.main, deck.side))]


def main() -> int:
    for s in (sys.stdout, sys.stderr):              # ≈ € etc. even when output is piped
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, help="Arena Player.log to follow (default: Arena's own)")
    ap.add_argument("--no-overlay", action="store_true", help="Panel only, no price badges on the cards")
    ap.add_argument("--console", action="store_true", help="Text only, no windows")
    ap.add_argument("--interval", type=float, default=1.0, help="Seconds between screen checks")
    ap.add_argument("--max-age-hours", type=float, default=24, help="Refetch prices older than this")
    ap.add_argument("--offline", action="store_true", help="Use cached prices only")
    ap.add_argument("--sim-17lands", metavar="SET", help="Simulate a held-out 17Lands draft of SET")
    ap.add_argument("--sim-event", default="PremierDraft")
    ap.add_argument("--sim-index", type=int, default=0, help="Which held-out draft to simulate")
    ap.add_argument("--sim-logs", nargs="+", type=Path, help="Simulate a draft from recorded Arena logs")
    ap.add_argument("--sim-draft", help="Draft ID prefix for --sim-logs")
    ap.add_argument("--sim-delay", type=float, default=2.0, help="Seconds per pick in simulations")
    ap.add_argument("--sim-quick", action="store_true", help="--sim-17lands: write Quick Draft log lines")
    ap.add_argument("--fake-screen", action="store_true", help="Simulations: show packs in a fake Arena window")
    ap.add_argument("--capture-visible", action="store_true",
                    help="Simulations: let screenshots see the badges (testing)")
    args = ap.parse_args()

    simulating = bool(args.sim_17lands or args.sim_logs)
    if args.fake_screen and not simulating:
        ap.error("--fake-screen only works with --sim-17lands or --sim-logs")
    db = ArenaCardDB()
    prices = PriceBook(db, max_age=args.max_age_hours * 3600 if args.max_age_hours else DAY,
                       offline=args.offline)

    holder: dict = {}
    ui = None
    if not args.console:
        from mtgdraft.overlay.window import make_dpi_aware
        from mtgdraft.prices.ui import PriceUI
        make_dpi_aware()
        ui = PriceUI(on_toggle=lambda i: holder["a"].toggle(i), on_sort=lambda c: holder["a"].set_sort(c), blackout=not args.no_overlay,
                     exclude_from_capture=simulating and not args.capture_visible, only_over=None if simulating else "MTGA")

    if simulating:
        log_path = sim.SIM_LOG
        if args.sim_17lands:
            steps = sim.sim_steps_17lands(db, args.sim_17lands, args.sim_event, args.sim_index, args.sim_delay,
                                          args.sim_quick)
        else:
            steps = sim.sim_steps_logs(args.sim_logs, args.sim_draft, args.sim_delay)
            steps += sim_deck_steps(args.sim_logs, args.sim_draft)
    else:
        log_path = args.log or default_arena_log_path()
        try:
            saved = [r for r in archive_logs() if r.action in ("new", "updated")]
            if saved:
                print(f"Archived {len(saved)} earlier Arena log(s) to logs/archive/")
        except OSError as e:
            print(f"(log archive skipped: {e})")

    reader = PriceLogReader()
    assistant = PriceAssistant(db, prices, reader, ui=ui, interval=args.interval,
                               grab=grab_full_screen if simulating else _grab_screen,
                               sideboard_file=None if simulating else REPO_ROOT / "data" / "prices" / "sideboard.json")
    holder["a"] = assistant
    reader.on_update = assistant.on_update
    print(f"Following {log_path}. Close the price window or Ctrl+C to stop.")

    stop = threading.Event()
    if simulating:
        sim.SIM_LOG.parent.mkdir(parents=True, exist_ok=True)
        sim.SIM_LOG.write_text("", encoding="utf-8")
    follower = threading.Thread(target=reader.follow, args=(log_path, 0.05, stop.is_set), daemon=True)
    follower.start()
    if simulating:
        threading.Thread(target=sim.feed_sim, args=(steps, ui, db, args.fake_screen, stop), daemon=True).start()

    try:
        if ui is not None:
            ui.run()
        else:
            while follower.is_alive():
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        assistant.stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())

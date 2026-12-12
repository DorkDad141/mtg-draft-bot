"""Price mode: shows each pack card's paper price and its price rank within the pack, and
a running main-deck total of your picks.

Separate from the draft assistant (mtgdraft/assistant.py): no ranking model, no blackout.
It reuses the log reader, card database, on-screen card finder and overlay windows.

Main deck vs sideboard:
  * during the draft every pick counts as main deck until you click it in the panel
    (Arena does not log sideboard moves). Clicks are saved in data/prices/sideboard.json,
    so a restart keeps them.
  * once you submit the deck, the split Arena logs replaces the clicks (and clicks no longer
    change it; resubmitting in Arena updates it). Basic lands added
    in deckbuilding are not counted: only cards you drafted.

Threads: log follower -> on_update; one price worker (fetches only the latest pack's and
picks' prices, so replaying an old log on start does not fetch every old pack); the
locator loop (badges on the cards on screen); the Tk main loop.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..carddb import ArenaCardDB
from ..reader import DraftState
from .decklog import PriceLogReader
from .scryfall import REPO_ROOT, PriceBook

SIDEBOARD_FILE = REPO_ROOT / "data" / "prices" / "sideboard.json"


@dataclass
class Pack:
    draft_id: str
    slot: tuple[int, int]
    cards: list[int]
    since: float
    boxes: dict = None


def _right(p) -> str:
    """Price and budget-points columns for one card."""
    if p is None:
        return f"{'...':>9}{'':>5}"
    return f"{p.label():>9}{p.points_label():>5}"


def price_ranks(values: list[float | None]) -> list[int | None]:
    """1 = most expensive; ties share a rank; cards without a price get None."""
    out = []
    for v in values:
        out.append(None if v is None else 1 + sum(1 for w in values if w is not None and w > v))
    return out


class PriceAssistant:
    def __init__(self, db: ArenaCardDB, prices: PriceBook, reader: PriceLogReader, ui=None,
                 interval: float = 1.0, printer=print, grab=None, locate: bool = True,
                 sideboard_file: Path | None = SIDEBOARD_FILE):
        self.db, self.prices, self.reader, self.ui = db, prices, reader, ui
        self.interval = interval
        self.print = printer
        self.grab = grab
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.current: Pack | None = None
        self.draft: DraftState | None = None
        self.sideboard_file = sideboard_file
        self.manual_side = self._load_side()      # draft ID -> set of pick keys moved to the sideboard
        self._rows: list[str] = []                # pick key per panel row, for clicks
        self.sort_by, self.sort_desc = "pick", False   # picks list order (panel header clicks)
        self._want = threading.Event()
        self._wake = threading.Event()
        self._printed: set = set()
        threading.Thread(target=self._price_worker, daemon=True).start()
        self.locate_enabled = locate and ui is not None and getattr(ui, "overlay", None) is not None
        if self.locate_enabled:
            from ..overlay.images import CardImageCache
            from ..overlay.locate import CardLocator
            self.images, self.locator = CardImageCache(), CardLocator()
            threading.Thread(target=self._locate_loop, daemon=True).start()

    # ---- log events -------------------------------------------------------------
    def on_update(self, d: DraftState, kind: str) -> None:
        try:
            with self.lock:
                self.draft = d
                if kind == "pack":
                    slot = d.current_slot()
                    self.current = Pack(d.draft_id, slot, list(d.packs[slot]), time.time()) if slot else None
                    self._wake.set()
                elif kind in ("pick", "pool") and self.current and self.current.draft_id == d.draft_id:
                    if self.current.slot in d.picks or kind == "pool":
                        self.current = None
                        if self.ui:
                            self.ui.set_price_badges([])
            self._want.set()
            self.refresh()
        except Exception as e:  # keep following the log no matter what
            self.print(f"[prices] error handling {kind}: {e!r}")

    # ---- picks and main deck ------------------------------------------------------
    def pick_list(self, d: DraftState) -> list[tuple[str, int]]:
        """(key, grpId) for every card you drafted, in pick order. Cards in the final pool
        whose pick was not logged come last."""
        out, have = [], Counter()
        for s in d.slots():
            c = d.pick_at(s)
            if c is not None:
                out.append((f"{s[0]}-{s[1]}", c))
                have[c] += 1
        if d.final_pool:
            extra = Counter(d.final_pool) - have
            for i, c in enumerate(sorted(extra.elements())):
                out.append((f"pool-{i}-{c}", c))
        return out

    def main_flags(self, d: DraftState, picks) -> tuple[list[bool], bool]:
        """Is each pick in the main deck; and whether that comes from a submitted deck."""
        deck = self.reader.decks.get(d.draft_id)
        if deck is not None:
            left = Counter(deck.main)
            flags = []
            for _, c in picks:
                flags.append(left[c] > 0)
                left[c] -= 1
            return flags, True
        side = self.manual_side.get(d.draft_id, set())
        return [k not in side for k, _ in picks], False

    SORT_DEFAULT_DESC = {"pick": False, "name": False, "price": True, "pts": True}

    def set_sort(self, col: str) -> None:
        """Panel header click: sort the picks by this column; again flips the direction."""
        with self.lock:
            if col == self.sort_by:
                self.sort_desc = not self.sort_desc
            else:
                self.sort_by, self.sort_desc = col, self.SORT_DEFAULT_DESC.get(col, False)
        self.refresh()

    def sort_rows(self, rows):
        """Main-deck cards first, sideboard at the bottom; each group by the chosen column.
        Unpriced cards go last when sorting by price or points."""
        def key(item):
            i, (k, c, main, label) = item
            p = self.prices.get(c)
            if self.sort_by == "name":
                v = self.db.name(c).lower()
            elif self.sort_by == "price":
                v = p.usd if p and p.usd is not None else None
            elif self.sort_by == "pts":
                v = (p.points, p.usd) if p and p.usd is not None else None
            else:
                v = i
            return v
        out = []
        for group in (True, False):
            items = [(i, r) for i, r in enumerate(rows) if r[2] == group]
            have = [x for x in items if key(x) is not None]
            none = [x for x in items if key(x) is None]
            have.sort(key=key, reverse=self.sort_desc)
            out += [r for _, r in have + none]
        return out

    def toggle(self, row: int) -> None:
        """Panel click: move a pick between main deck and sideboard (Tk thread)."""
        with self.lock:
            d = self.draft
            if d is None or not 0 <= row < len(self._rows) or d.draft_id in self.reader.decks:
                return                  # after a deck is submitted, Arena's split is used
            key = self._rows[row]
            side = self.manual_side.setdefault(d.draft_id, set())
            side ^= {key}
            self._save_side()
        self.refresh()

    def totals(self, d: DraftState):
        picks = self.pick_list(d)
        flags, submitted = self.main_flags(d, picks)
        rows, unpriced = [], 0
        money = {True: 0.0, False: 0.0}         # in main deck -> total
        points = {True: 0, False: 0}
        for (key, c), main in zip(picks, flags):
            p = self.prices.get(c)
            usd = p.usd if p else None
            if usd is None:
                unpriced += main
            else:
                money[main] += usd
                points[main] += p.points
            rows.append((key, c, main, _right(p)))
        return rows, money, points, unpriced, submitted, sum(flags)

    # ---- display ------------------------------------------------------------------
    def refresh(self) -> None:
        with self.lock:
            d, cur = self.draft, self.current
            if d is None:
                return
            rows, money, points, unpriced, submitted, n_main = self.totals(d)
            main_total = money[True]
            rows = self.sort_rows(rows)
            self._rows = [k for k, *_ in rows]
            sort = (self.sort_by, self.sort_desc)
        pack_rows, pack_header = [], ""
        if cur is not None:
            pack_header = f"P{cur.slot[0]}P{cur.slot[1]} - {d.event_name or '?'} - {len(cur.cards)} cards"
            items = self.pack_prices(cur.cards)
            for rank, name, p in sorted(items, key=lambda x: (x[0] is None, x[0] or 0, x[1])):
                pack_rows.append((f"{('#%d' % rank) if rank else ' -':<4}{name[:22]}", _right(p), rank == 1))
        n_side = len(rows) - n_main
        total = (f"Main deck: ${money[True]:,.2f}  ·  {points[True]} pts\n"
                 f"({n_main} card{'' if n_main == 1 else 's'}"
                 + (f", {unpriced} without a price" if unpriced else "") + ")")
        sub = f"Sideboard: ${money[False]:,.2f} · {points[False]} pts ({n_side} card{'' if n_side == 1 else 's'})"
        pick_rows = []
        for key, c, main, label in rows:
            where = key if not key.startswith("pool") else "pool"
            pick_rows.append((f"{where:>5} {'M' if main else 's'} {self.db.name(c)[:18]}", label, main))
        hint = ("Main deck / sideboard from your submitted deck (Arena log)."
                if submitted else "Click a pick to move it between main deck and sideboard. "
                "Click a column name to sort.")
        if self.ui:
            if cur is not None:
                self.ui.show_pack(pack_header, "Ranked by price (TCGplayer market, non-foil; ≈ = stand-in "
                                  "printing). pts = budget points = floor(8 × log10 $), min 0.", pack_rows)
            elif d.complete or d.final_pool:
                self.ui.show_pack(f"Draft complete - {len(rows)} cards", "", [])
            self.ui.show_picks(total, sub, pick_rows, hint, sort)
        key = (d.draft_id, cur.slot if cur else None, round(main_total, 2), points[True], submitted)
        if key not in self._printed and (cur is None or all(self.prices.get(c) for c in cur.cards)):
            self._printed.add(key)
            if cur is not None:
                self.print(f"\n{pack_header}")
                for left, right, _ in pack_rows:
                    self.print(f"  {left:<28}{right:>14}")
            self.print("  " + total.replace("\n", " ") + " | " + sub)

    def pack_prices(self, cards: list[int]):
        ps = [self.prices.get(c) for c in cards]
        ranks = price_ranks([p.usd if p else None for p in ps])
        return [(r, self.db.name(c), p) for r, c, p in zip(ranks, cards, ps)]

    # ---- workers ------------------------------------------------------------------
    def _price_worker(self) -> None:
        while not self.stop.is_set():
            if not self._want.wait(0.5):
                continue
            self._want.clear()
            with self.lock:
                d, cur = self.draft, self.current
                want = list(cur.cards) if cur else []
                if d is not None:
                    want += [c for _, c in self.pick_list(d)]
            if not want or all(self.prices.fresh(c) for c in want):
                continue
            if self.ui:
                self.ui.set_status("Fetching prices from Scryfall...")
            n = self.prices.ensure(want)
            if self.ui:
                self.ui.set_status(f"Prices updated ({n} cards)." if n else "")
            self.refresh()

    def _locate_loop(self) -> None:
        while not self.stop.is_set():
            with self.lock:
                cur = self.current
            if cur is None:
                if self._wake.wait(0.2):
                    self._wake.clear()
                continue
            t0 = time.time()
            try:
                counts = Counter(cur.cards)
                cards = []
                for g, n in counts.items():
                    c = self.db.get(g)
                    p = self.images.get_nowait(g, self.db.name(g), c.set_code if c else None)
                    if p is not None:
                        cards.append((g, str(p), n))
                found = self.locator.locate(self.grab(), cards)
            except Exception as e:
                self.print(f"[prices] locate error: {e!r}")
                found = []
            with self.lock:
                still = self.current is cur
            if still:
                if cur.boxes is None:
                    cur.boxes = {}
                fresh: dict = {}
                for f in found:
                    fresh.setdefault(f.key, []).append(f)
                cur.boxes.update(fresh)                 # sticky: keep a card's last box until found again
                found = [f for fs in cur.boxes.values() for f in fs]
                prices = {g: self.prices.get(g) for g in counts}
                ranks = dict(zip(counts, price_ranks([p.usd if p else None for p in prices.values()])))
                badges = []
                for f in found:
                    p, r = prices.get(f.key), ranks.get(f.key)
                    text = (f"#{r} " if r else "") + (f"{p.label()} · {p.points_label()} pts" if p else "...")
                    badges.append((f.art_box, text, r))
                self.ui.set_price_badges(badges)
                self.ui.set_status(f"Found {len(found)}/{len(cur.cards)} cards on screen"
                                   + ("" if found else "  (is the pack on screen? Arena must not be minimized)"))
            wait = self.interval if len(found) >= len(cur.cards) else min(self.interval, 0.3)
            if self._wake.wait(max(0.0, wait - (time.time() - t0))):
                self._wake.clear()

    # ---- sideboard clicks, saved across restarts -------------------------------------
    def _load_side(self) -> dict:
        if self.sideboard_file is None:
            return {}
        try:
            return {k: set(v) for k, v in json.loads(self.sideboard_file.read_text()).items()}
        except (OSError, ValueError):
            return {}

    def _save_side(self) -> None:
        if self.sideboard_file is None:
            return
        try:
            self.sideboard_file.parent.mkdir(parents=True, exist_ok=True)
            self.sideboard_file.write_text(json.dumps({k: sorted(v) for k, v in self.manual_side.items()}))
        except OSError as e:
            self.print(f"[prices] could not save sideboard clicks: {e!r}")

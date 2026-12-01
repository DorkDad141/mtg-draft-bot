"""Arena log reader that also picks up submitted decks (main deck vs sideboard).

During a draft Arena logs only the picks; moving cards to the sideboard happens in the
client and is not logged. The split first appears when the deck is submitted:

  ==> EventSetDeckV3 {"id":..,"request":"{\"EventName\":..,\"Deck\":{\"MainDeck\":[{\"cardId\":..,
      \"quantity\":..},..],\"Sideboard\":[..]}}"}
  <== EventSetDeckV3(id), then a course JSON line with "CourseDeck":{"MainDeck":..,"Sideboard":..}

Course listings at login (EventGetCoursesV2) carry the same CourseDeck for events in
progress, so a restart mid-event still finds the deck. Any line with "MainDeck" is read.

The draft reader itself is unchanged; this only adds a "deck" update kind.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..reader.arena_log import ArenaLogReader, _json_after, _parse_nested
from ..reader.state import DraftState


@dataclass
class SubmittedDeck:
    event_name: str | None
    main: Counter          # grpId -> count
    side: Counter


def _decks_in(obj, event=None):
    """(event name, deck dict) for each dict with a MainDeck, with the nearest enclosing event name."""
    if isinstance(obj, dict):
        event = obj.get("InternalEventName") or obj.get("EventName") or event
        if "MainDeck" in obj and isinstance(obj["MainDeck"], list):
            yield event, obj
        for v in obj.values():
            yield from _decks_in(v, event)
    elif isinstance(obj, list):
        for v in obj:
            yield from _decks_in(v, event)


def _counts(entries) -> Counter:
    out: Counter = Counter()
    for e in entries or []:
        if isinstance(e, dict) and e.get("cardId") is not None:
            out[int(e["cardId"])] += int(e.get("quantity", 1))
    return out


class PriceLogReader(ArenaLogReader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decks: dict[str, SubmittedDeck] = {}     # draft ID -> latest submitted deck

    def _line(self, line: str) -> None:
        super()._line(line)
        if '"MainDeck"' not in line and '\\"MainDeck\\"' not in line:
            return
        j = _json_after(line, "")
        if j is None:
            return
        for event, deck in _decks_in(_parse_nested(j)):
            main = _counts(deck.get("MainDeck"))
            if not main:
                continue
            d = self._deck_draft(event, main)
            if d is None:
                continue
            new = SubmittedDeck(event, main, _counts(deck.get("Sideboard")))
            old = self.decks.get(d.draft_id)
            if old and old.main == new.main and old.side == new.side:
                continue
            self.decks[d.draft_id] = new
            self._emit(d, "deck")

    def _deck_draft(self, event: str | None, main: Counter) -> DraftState | None:
        """The draft this deck was built from: the most main-deck cards in its pool (or picks)."""
        best, best_score = None, 0
        for d in self.drafts.values():
            have = Counter(d.final_pool) if d.final_pool else Counter(
                c for c in (d.pick_at(s) for s in d.slots()) if c is not None)
            score = sum((main & have).values()) * 10 + (5 if event and d.event_name == event else 0)
            if score > best_score:
                best, best_score = d, score
        return best if best_score >= 10 else None

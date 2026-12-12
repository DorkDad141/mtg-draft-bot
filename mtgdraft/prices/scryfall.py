"""Paper prices for Arena cards, from Scryfall (TCGplayer market price, USD, non-foil).

Which printing is priced:
  1. Exact: the Arena card's own printing (its set code + collector number), when that
     printing exists on paper and has a non-foil price.
  2. Fallback ("≈"): Arena-only printings (Alchemy Y2x sets, Arena starter sets ANA/ANB,
     Vintage Masters VMA, the Arena cube's "LEA #0", digital Marvel/Spider-Man versions,
     ...) have no paper price. They get the cheapest regular non-foil paper printing of
     the card name: no promos, showcase, borderless, extended-art or oversized versions.
     Rebalanced Alchemy cards ("A-Name") are priced as the original card.
  3. Cardmarket ("€"): when no printing has a TCGplayer price (TCGplayer's market price
     needs recent sales, so rarely sold cards like Mox Jet often have none), the cheapest
     regular printing's Cardmarket price (EUR, via Scryfall), converted to what it would
     likely cost on TCGplayer: times the median TCGplayer-USD / Cardmarket-EUR ratio of
     $100+ printings that have both prices (about 1.3 in Dec 2026; cards that expensive
     cost more on TCGplayer than the exchange rate alone says). If that sample can't be
     fetched, the day's ECB exchange rate (frankfurter.app; 1.10 if unreachable).
  4. Foil ("f$"): cards only ever printed in foil (Mystery Booster 2 / Commander playtest
     cards such as Oracle of the Alpha and Jet Collector): the cheapest TCGplayer foil price.
  5. None: the card was never printed on paper, or has no price anywhere.

Budget points: floor(8 * log10(price in USD)), never below 0 (so every card under $1.34
costs 0 points; $10 = 8, $100 = 16, $1,000 = 24). Cards with no price (e.g. Mox Jet) can
be given one by hand in data/prices/overrides.json: {"Mox Jet": 7500, ...}.

Prices are cached in data/prices/prices.json (per Arena grpId, plus the fallback per name)
and refetched when older than max_age. Scryfall updates prices once a day.

Scryfall asks clients to send a User-Agent and Accept header and to keep to ~10 requests
a second.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRICES_FILE = REPO_ROOT / "data" / "prices" / "prices.json"
OVERRIDES_FILE = REPO_ROOT / "data" / "prices" / "overrides.json"
MIN_POINTS = 0


def budget_points(usd: float | None) -> int | None:
    """floor(8 * log10(price)), at least MIN_POINTS; None when there is no price."""
    if usd is None:
        return None
    if usd <= 0:
        return MIN_POINTS
    return max(MIN_POINTS, math.floor(8 * math.log10(usd) + 1e-9))
API = "https://api.scryfall.com"
HEADERS = {"User-Agent": "mtg-draft-bot/0.1", "Accept": "application/json",
           "Content-Type": "application/json"}
DAY = 24 * 3600
NO_PRICE_AGE = 6 * 3600        # retry cards without a price sooner: market prices come and go
RATE_URL = "https://api.frankfurter.app/latest?from=EUR&to=USD"
TCG_RATIO_QUERY = "usd>=100 eur>0 game:paper"     # expensive printings with both prices
DEFAULT_EUR_USD = 1.10

# Arena expansion codes that differ from Scryfall's.
SET_ALIASES = {"DAR": "dom"}
SPECIAL_FRAMES = {"showcase", "extendedart", "inverted", "etched", "shatteredglass"}
NOT_REGULAR_SET_TYPES = {"memorabilia", "token", "funny", "minigame", "alchemy", "treasure_chest"}


@dataclass
class Price:
    usd: float | None
    exact: bool            # True: the Arena card's own printing; False: a stand-in printing
    printing: str          # e.g. "STA 42", "" when there is no paper printing
    fetched: float
    eur: bool = False      # True: converted from a Cardmarket (EUR) price
    foil: bool = False     # True: TCGplayer foil price (the card was only printed in foil)

    def label(self) -> str:
        if self.usd is None:
            return "n/a"
        v = f"${self.usd:,.0f}" if self.usd >= 100 else f"${self.usd:,.2f}"
        return ("€" + v) if self.eur else ("f" + v) if self.foil else v if self.exact else "≈" + v

    @property
    def points(self) -> int | None:
        return budget_points(self.usd)

    def points_label(self) -> str:
        return "?" if self.usd is None else str(self.points)


def _face_names(card: dict) -> set[str]:
    names = {card.get("name", "").lower()}
    names |= {f.get("name", "").lower() for f in card.get("card_faces") or []}
    return names


def _usd(card: dict) -> float | None:
    v = (card.get("prices") or {}).get("usd")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _usd_foil(card: dict) -> float | None:
    v = (card.get("prices") or {}).get("usd_foil")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _eur(card: dict) -> float | None:
    v = (card.get("prices") or {}).get("eur")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _is_paper(card: dict) -> bool:
    return "paper" in (card.get("games") or [])


def _is_regular(card: dict) -> bool:
    return (not card.get("promo") and not card.get("full_art") and not card.get("oversized")
            and not card.get("variation") and card.get("border_color") in ("black", "white")
            and not (set(card.get("frame_effects") or []) & SPECIAL_FRAMES)
            and card.get("set_type") not in NOT_REGULAR_SET_TYPES)


def _printing(card: dict) -> str:
    return f"{card.get('set', '').upper()} {card.get('collector_number', '')}".strip()


def paper_name(arena_name: str) -> str:
    """The name to search paper printings by: rebalanced 'A-Name' -> 'Name'."""
    return arena_name[2:] if arena_name.startswith("A-") else arena_name


class PriceBook:
    def __init__(self, db, path: Path = PRICES_FILE, max_age: float = DAY, min_interval: float = 0.12,
                 offline: bool = False):
        self.db = db
        self.path = Path(path)
        self.max_age = max_age
        self.min_interval = min_interval
        self.offline = offline
        self._last = 0.0
        self._lock = threading.RLock()
        self._net = threading.Lock()
        self.cards: dict[str, dict] = {}      # str(grpId) -> Price fields
        self.names: dict[str, dict] = {}      # paper name -> fallback Price fields
        self.rate: dict = {}                  # {"rate": EUR->USD, "fetched": time}
        self.tcg_ratio: dict = {}             # {"ratio": TCGplayer USD per Cardmarket EUR, "n": cards, "fetched"}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.cards, self.names = data.get("cards", {}), data.get("names", {})
            self.rate = data.get("eur_usd") or {}
            self.tcg_ratio = data.get("tcg_per_eur") or {}
        except (OSError, ValueError):
            pass
        self.overrides: dict[str, float] = {}
        try:
            raw = json.loads(OVERRIDES_FILE.read_text(encoding="utf-8"))
            self.overrides = {k: float(v) for k, v in raw.items() if not k.startswith("_") and v is not None}
        except (OSError, ValueError, TypeError):
            pass

    # ---- lookups (cache only, never blocks on the network) --------------------------
    def get(self, grp_id: int) -> Price | None:
        c = self.db.get(grp_id)
        if c is not None and self.overrides:
            v = self.overrides.get(c.name, self.overrides.get(paper_name(c.name)))
            if v is not None:
                return Price(v, True, "manual price (overrides.json)", time.time())
        with self._lock:
            p = self.cards.get(str(int(grp_id)))
        return Price(**p) if p else None

    def fresh(self, grp_id: int) -> bool:
        p = self.get(grp_id)
        return p is not None and time.time() - p.fetched < self._age(p.usd)

    def _age(self, usd) -> float:
        return self.max_age if usd is not None else min(self.max_age, NO_PRICE_AGE)

    # ---- fetching -----------------------------------------------------------------
    def ensure(self, grp_ids, progress=None) -> int:
        """Fetch prices for the cards that have none or a stale one. Returns how many were fetched.
        Network errors leave the old (stale) price in place, if any."""
        need = sorted({int(g) for g in grp_ids if not self.fresh(g)})
        if not need or self.offline:
            return 0
        got: dict[int, Price] = {}
        try:
            got.update(self._exact(need, progress))
            missing = [g for g in need if g not in got]
            for i, g in enumerate(missing):
                got[g] = self._fallback(g)
                if progress and (i + 1) % 10 == 0:
                    progress(f"fallback prices {i + 1}/{len(missing)}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            if progress:
                progress(f"price fetch stopped: {e!r}")
        with self._lock:
            for g, p in got.items():
                self.cards[str(g)] = asdict(p)
        self.save()
        return len(got)

    def ensure_names(self, names, progress=None) -> int:
        """Fill the per-name stand-in prices (for cards whose Arena printing isn't known yet,
        e.g. new cube cards before Arena's card database has them)."""
        need = [n for n in dict.fromkeys(paper_name(n) for n in names)
                if not (self.names.get(n) and time.time() - self.names[n]["fetched"]
                        < self._age(self.names[n]["usd"]))]
        if self.offline:
            return 0
        done = 0
        try:
            for i, n in enumerate(need):
                p = self._search_name(n)
                with self._lock:
                    self.names[n] = asdict(p)
                done += 1
                if progress and (i + 1) % 10 == 0:
                    progress(f"name prices {i + 1}/{len(need)}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            if progress:
                progress(f"price fetch stopped: {e!r}")
        self.save()
        return done

    def by_name(self, name: str) -> Price | None:
        v = self.overrides.get(name, self.overrides.get(paper_name(name)))
        if v is not None:
            return Price(v, True, "manual price (overrides.json)", time.time())
        with self._lock:
            p = self.names.get(paper_name(name))
        return Price(**p) if p else None

    def save(self) -> None:
        with self._lock:
            data = {"version": 1, "source": "Scryfall (TCGplayer market price, USD, non-foil; "
                    "else Cardmarket EUR converted)", "eur_usd": self.rate,
                    "tcg_per_eur": self.tcg_ratio,
                    "cards": self.cards, "names": self.names}
            text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".part")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)

    def _request(self, url: str, body: dict | None = None) -> dict:
        with self._net:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, headers=HEADERS, method="POST" if body else "GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def _exact(self, grp_ids: list[int], progress=None) -> dict[int, Price]:
        """The Arena printings themselves, 75 per request."""
        want: dict[tuple[str, str], list[int]] = {}
        for g in grp_ids:
            c = self.db.get(g)
            if c and c.set_code and c.collector_number and c.collector_number != "0":
                key = (SET_ALIASES.get(c.set_code, c.set_code.lower()), c.collector_number.lower())
                if 3 <= len(key[0]) <= 6 and key[0].isalnum():   # Arena-only codes like "ArenaSUP" are rejected
                    want.setdefault(key, []).append(g)
        keys = list(want)
        out: dict[int, Price] = {}
        now = time.time()
        for i in range(0, len(keys), 75):
            chunk = keys[i:i + 75]
            try:
                r = self._request(f"{API}/cards/collection",
                                  {"identifiers": [{"set": s, "collector_number": n} for s, n in chunk]})
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                if progress:
                    progress(f"Scryfall rejected a batch ({e.read()[:200]!r}); those cards use stand-in prices")
                continue
            for card in r.get("data", []):
                key = (card.get("set", "").lower(), str(card.get("collector_number", "")).lower())
                usd = _usd(card)
                if key not in want or usd is None or not _is_paper(card):
                    continue
                for g in want[key]:
                    c = self.db.get(g)
                    if c and paper_name(c.name).lower() in _face_names(card):
                        out[g] = Price(usd, True, _printing(card), now)
            if progress:
                progress(f"exact prices {min(i + 75, len(keys))}/{len(keys)}")
        return out

    def _fallback(self, grp_id: int) -> Price:
        c = self.db.get(grp_id)
        if c is None:
            return Price(None, False, "", time.time())
        name = paper_name(c.name)
        with self._lock:
            hit = self.names.get(name)
        if hit and time.time() - hit["fetched"] < self._age(hit["usd"]):
            return Price(**hit)
        p = self._search_name(name)
        with self._lock:
            self.names[name] = asdict(p)
        return p

    def _search_name(self, name: str) -> Price:
        q = urllib.parse.quote(f'!"{name}" game:paper')
        url = f"{API}/cards/search?q={q}&unique=prints"
        cards: list[dict] = []
        while url:
            try:
                r = self._request(url)
            except urllib.error.HTTPError as e:
                if e.code == 404:          # no paper printing at all
                    break
                raise
            cards += r.get("data", [])
            url = r.get("next_page") if r.get("has_more") else None
        paper = [c for c in cards if _is_paper(c)]
        for price_of in (_usd, _eur):
            priced = [c for c in paper if price_of(c) is not None]
            pool = [c for c in priced if _is_regular(c)] or priced
            if pool:
                best = min(pool, key=price_of)
                if price_of is _usd:
                    return Price(_usd(best), False, _printing(best), time.time())
                eur = _eur(best)
                ratio = self.tcg_per_eur()
                return Price(round(eur * ratio, 2), False,
                             f"{_printing(best)} (Cardmarket €{eur:,.2f} x {ratio:.2f})", time.time(), eur=True)
        # Only ever printed in foil (e.g. Mystery Booster 2 / Commander playtest cards):
        # the cheapest TCGplayer foil price.
        priced = [c for c in paper if _usd_foil(c) is not None]
        if priced:
            best = min(priced, key=_usd_foil)
            return Price(_usd_foil(best), False, f"{_printing(best)} (foil only)", time.time(), foil=True)
        return Price(None, False, "", time.time())

    def tcg_per_eur(self) -> float:
        """TCGplayer USD per Cardmarket EUR for expensive cards: the median ratio over $100+
        printings with both prices (one Scryfall search page), cached a day."""
        if self.tcg_ratio.get("ratio") and time.time() - self.tcg_ratio.get("fetched", 0) < DAY:
            return float(self.tcg_ratio["ratio"])
        try:
            q = urllib.parse.quote(TCG_RATIO_QUERY)
            r = self._request(f"{API}/cards/search?q={q}&unique=prints")    # by name: a mix of prices
            ratios = sorted(_usd(c) / _eur(c) for c in r.get("data", []) if _usd(c) and _eur(c))
            if len(ratios) >= 20:
                ratio = ratios[len(ratios) // 2]
                self.tcg_ratio = {"ratio": ratio, "n": len(ratios), "fetched": time.time()}
                return ratio
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        return float(self.tcg_ratio.get("ratio") or self.eur_usd())

    def eur_usd(self) -> float:
        """Today's EUR -> USD rate (ECB reference rate via frankfurter.app), cached a day."""
        if self.rate.get("rate") and time.time() - self.rate.get("fetched", 0) < DAY:
            return float(self.rate["rate"])
        try:
            req = urllib.request.Request(RATE_URL, headers={"User-Agent": "mtg-draft-bot/0.1"})
            with urllib.request.urlopen(req, timeout=15) as r:
                rate = float(json.loads(r.read())["rates"]["USD"])
            self.rate = {"rate": rate, "fetched": time.time()}
            return rate
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError):
            return float(self.rate.get("rate") or DEFAULT_EUR_USD)

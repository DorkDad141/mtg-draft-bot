"""Values for cards the deck model has never seen, from 17Lands' live card stats.

The deck model learns each card's value (and its synergy vector) from 17Lands' raw draft
and game data. When a format adds cards and 17Lands has not published raw data for it
yet (e.g. a new Arena Powered Cube run), those cards are unknown to the model. 17Lands'
card-ratings endpoint does cover the live format: per card, how often it is picked when
seen, how late it is still seen, how often it is played when drafted, and its win rate
in decks.

Here those stats are turned into a model value:
  * features (each shrunk toward the format average by its sample size, so a card seen
    a few times doesn't get an extreme value): logit pick rate, average pick it is seen
    at, logit play rate, logit in-deck win rate (and whether that is known yet);
  * target: each known card's *effective* value, i.e. what the mana-aware scorer uses:
    its value plus its synergy with the basics of the lanes it fits, averaged over those
    lanes;
  * a ridge regression from features to target, fitted on the cards both sources know
    (lambda by cross-validation), then applied to the unknown cards.
An unknown card's synergy vector is guessed from its rules text (synergy_text.py: a
ridge regression from text, types and mechanic tags to the synergy vectors of known
cards), and its own value is set so its effective value equals the prediction.

The result is saved to data/models/live.<set>.<event>.json and added to the model by
load_scorer (scorer.py).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

RATINGS_URL = "https://www.17lands.com/card_ratings/data"
LIVE_DIR = Path(__file__).resolve().parents[2] / "data" / "live"
FEATURES = ["pick_rate", "avg_seen", "play_rate", "win_rate", "has_win_rate"]
PRIOR = {"pick": 50.0, "play": 50.0, "win": 200.0}     # pseudo-counts for shrinking to the average


def expansion_name(set_code: str) -> str:
    """Our set code -> 17Lands' expansion name ('Cube_-_Powered' -> 'Cube - Powered')."""
    return set_code.replace("_", " ")


def ratings_path(set_code: str, event: str) -> Path:
    return LIVE_DIR / f"card_ratings.{set_code}.{event}.json"


def fetch_ratings(set_code: str, event: str = "PremierDraft", days: int = 60) -> dict:
    """Download 17Lands' live card stats for a format and save them. 17Lands' cube stats
    cover the current cube version, whatever the date range."""
    end = date.today()
    q = urllib.parse.urlencode({"expansion": expansion_name(set_code), "format": event,
                                "start_date": (end - timedelta(days=days)).isoformat(),
                                "end_date": end.isoformat()})
    req = urllib.request.Request(f"{RATINGS_URL}?{q}", headers={"User-Agent": "mtg-draft-bot/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cards = json.loads(r.read())
    data = {"set": set_code, "event": event, "fetched": time.time(), "fetched_date": end.isoformat(),
            "source": f"17Lands card ratings ({expansion_name(set_code)}, {event})", "cards": cards}
    path = ratings_path(set_code, event)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def live_features(cards: list[dict]) -> dict[str, np.ndarray]:
    """name -> feature vector (see FEATURES), shrunk toward the format average."""
    def tot(key):
        return np.array([c.get(key) or 0 for c in cards], float)
    seen, picks = tot("seen_count"), tot("pick_count")
    pool = tot("pool_count")
    plays = np.array([(c.get("play_rate") or 0) * (c.get("pool_count") or 0) for c in cards])
    games = np.array([c.get("game_count") or 0 if c.get("win_rate") is not None else 0 for c in cards], float)
    wins = np.array([(c.get("win_rate") or 0) * g for c, g in zip(cards, games)])
    pick_avg = picks.sum() / max(seen.sum(), 1)
    play_avg = plays.sum() / max(pool.sum(), 1)
    win_avg = wins.sum() / max(games.sum(), 1)
    pick_rate = (picks + PRIOR["pick"] * pick_avg) / (seen + PRIOR["pick"])
    play_rate = (plays + PRIOR["play"] * play_avg) / (pool + PRIOR["play"])
    win_rate = (wins + PRIOR["win"] * win_avg) / (games + PRIOR["win"])
    avg_seen = np.array([c.get("avg_seen") if c.get("avg_seen") is not None else np.nan for c in cards])
    avg_seen = np.where(np.isnan(avg_seen), np.nanmean(avg_seen), avg_seen)
    X = np.column_stack([_logit(pick_rate), avg_seen, _logit(play_rate), _logit(win_rate), games > 0])
    return {c["name"]: X[i] for i, c in enumerate(cards)}


class Ridge:
    def __init__(self, lam: float = 1.0):
        self.lam = lam

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.b0 = y.mean()
        self.b = np.linalg.solve(Z.T @ Z + self.lam * np.eye(Z.shape[1]), Z.T @ (y - self.b0))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b0 + ((X - self.mu) / self.sd) @ self.b


def fit_ridge(X: np.ndarray, y: np.ndarray, lams=(0.1, 1, 3, 10, 30, 100), folds: int = 5, seed: int = 0):
    """Ridge with lambda by cross-validation. Returns (model, cv rank correlation, lambda)."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % folds
    best = None
    for lam in lams:
        pred = np.zeros(len(y))
        for f in range(folds):
            tr = fold != f
            pred[~tr] = Ridge(lam).fit(X[tr], y[tr]).predict(X[~tr])
        err = float(np.mean((pred - y) ** 2))
        if best is None or err < best[0]:
            best = (err, lam, float(spearmanr(pred, y).correlation))
    return Ridge(best[1]).fit(X, y), best[2], best[1]


def effective_values(scorer) -> np.ndarray:
    """Per card: the mana-aware scorer's lane value (card value + synergy with the lane's
    basics), averaged over the lanes the card fits (all lanes for colorless cards)."""
    fits = ~(scorer._cmask[None, :, :] & ~scorer._main_mask[:, None, :]).any(2)    # (L, n)
    fits[:, ~fits.any(0)] = True
    return (scorer._val * fits).sum(0) / fits.sum(0)


def color_key(info, name: str) -> str:
    c = info.get(name)
    return getattr(c, "colors", "") if c is not None else ""


def build_scorer(fm, names, info, **kw):
    from .mana_scorer import ManaAwareScorer
    from .scorer import MANA_REPLACEMENT_QUANTILE, MANA_TEMPERATURE
    kw = {"temperature": MANA_TEMPERATURE, "replacement_quantile": MANA_REPLACEMENT_QUANTILE, **kw}
    return ManaAwareScorer(fm, list(names), info, **kw)


def impute(fm, names: list[str], info: dict, feats: dict[str, np.ndarray], targets: list[str],
           train: list[str] | None = None, scorer_kw: dict | None = None, synergy: str = "text",
           oracle: dict | None = None, values_override: dict | None = None):
    """Values for `targets` (cards to add or replace), learned from `train` (default: every
    model card with live stats that is not a target).

    synergy: how to guess synergy vectors: "text" (from rules text, synergy_text.py; falls
    back to color_mean for cards without text), "color_mean" or "zero".
    values_override: {name: effective value} to use instead of the live-stat prediction
    (for tests that isolate the synergy guess).

    Returns ({name: {"w": value, "V": synergy vector}}, diagnostics)."""
    from .fm import FactorizationMachine
    scorer_kw = scorer_kw or {}
    idx = {n: i for i, n in enumerate(names)}
    base = build_scorer(fm, names, info, **scorer_kw)
    eff = effective_values(base)
    tset = set(targets)
    train = [n for n in (train if train is not None else names)
             if n in idx and n in feats and n not in tset and not base._is_basic[idx[n]]]
    X = np.array([feats[n] for n in train])
    y = np.array([eff[idx[n]] for n in train])
    model, cv_corr, lam = fit_ridge(X, y)
    have = [n for n in targets if n in feats]
    pred = dict(zip(have, model.predict(np.array([feats[n] for n in have])))) if have else {}
    # No live stats at all: a typical card (the median known value).
    for n in targets:
        pred.setdefault(n, float(np.median(y)))
    if values_override:
        pred.update(values_override)

    # Synergy vectors, guessed from training cards only.
    from . import synergy_text as st
    k = fm.config.k
    new = [n for n in targets if n not in idx]
    aug_names = list(names) + new
    aug_idx = {n: i for i, n in enumerate(aug_names)}
    Vfull = np.vstack([fm.V, np.zeros((len(new), fm.V.shape[1]), fm.V.dtype)]).astype(float) if k else None
    colors = [color_key(info, n) for n in aug_names]
    tr_rows = [aug_idx[n] for n in train]
    tg_rows = [aug_idx[n] for n in targets]
    guess = {}
    if k and synergy != "zero":
        guess_rows = st.predict("color_mean", None, Vfull, colors, tr_rows, tg_rows)
        if synergy == "text":
            oracle = oracle if oracle is not None else st.load_oracle()
            has = [r for r, n in enumerate(targets) if n in oracle]
            tr_txt = [r for r, n in zip(tr_rows, train) if n in oracle]
            if has and tr_txt:
                X = st.text_features(aug_names, oracle)
                guess_rows[has] = st.predict("text", X, Vfull, colors, tr_txt, [tg_rows[r] for r in has])
        guess = {n: guess_rows[r] for r, n in enumerate(targets)}

    # Effective value = w + basic-land synergy; set w so the effective value is the prediction.
    V = Vfull.astype(fm.V.dtype) if k else fm.V
    w = np.concatenate([fm.w_card, np.zeros(len(new), fm.w_card.dtype)])
    for n in targets:
        if k:
            V[aug_idx[n]] = guess.get(n, 0.0)
        w[aug_idx[n]] = 0.0
    tmp = FactorizationMachine(fm.config)
    tmp.bias, tmp.w_cov, tmp.w_card, tmp.V = fm.bias, fm.w_cov, w, V
    syn = effective_values(build_scorer(tmp, aug_names, info, **scorer_kw))
    out = {n: {"w": float(pred[n] - syn[aug_idx[n]]), "V": [float(x) for x in (V[aug_idx[n]] if k else [])],
               "predicted_value": float(pred[n]), "live_stats": n in feats} for n in targets}
    diag = {"train_cards": len(train), "cv_rank_corr": cv_corr, "lambda": lam, "synergy": synergy,
            "coef": dict(zip(FEATURES, map(float, model.b))), "no_stats": [n for n in targets if n not in feats]}
    return out, diag


def apply_values(fm, card_names: list[str], values: dict) -> list[str]:
    """Add (or overwrite) cards in a loaded model in place. Returns the new name list."""
    names = list(card_names)
    idx = {n: i for i, n in enumerate(names)}
    new = [n for n in values if n not in idx]
    if new:
        fm.w_card = np.concatenate([fm.w_card, np.zeros(len(new), fm.w_card.dtype)])
        if fm.config.k:
            fm.V = np.vstack([fm.V, np.zeros((len(new), fm.V.shape[1]), fm.V.dtype)])
        names += new
        idx = {n: i for i, n in enumerate(names)}
    for n, v in values.items():
        fm.w_card[idx[n]] = v["w"]
        if fm.config.k and v.get("V"):
            fm.V[idx[n]] = np.asarray(v["V"], fm.V.dtype)
    return names

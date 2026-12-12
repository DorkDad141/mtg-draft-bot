"""Synergy vectors for cards the deck model has never seen, from their rules text.

The deck model gives every card a value and a synergy vector v (pair synergy = v_a . v_b),
learned from 17Lands raw data. A new card has no data, so its v is guessed from cards the
model knows that *read* like it: rules text (words and word pairs, with the card's own
name masked and reminder text dropped), types and subtypes, keywords, mana value, colors,
and hand-written mechanic tags (graveyard, artifacts, sacrifice, tokens, spells, ...).

Predictors (all fitted only on known cards):
  color_mean   mean v of known cards with the same colors (the old default)
  knn          similarity-weighted mean v of the k known cards with the most similar text
  ridge        kernel ridge regression from text features to v
  color_ridge  color_mean + kernel ridge on the part of v that colors don't explain
  text         ridge on text_features (text + tags), lambda 3: the chosen one
scripts/eval_synergy.py compares them; live_values.py uses the chosen one.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ORACLE_FILE = Path(__file__).resolve().parents[2] / "data" / "live" / "oracle.json"

# Mechanic tags: regexes over lowercased rules text (+ type line). Cube archetypes.
TAGS = {
    "graveyard": r"graveyard|mill|surveil|discard|flashback|escape|unearth|delve",
    "reanimate": r"return target creature card from (?:your|a) graveyard to the battlefield|"
                 r"put (?:target|a) creature card from a graveyard onto the battlefield|reanimat",
    "artifact": r"\bartifacts?\b|treasure|clue|food|equipment|vehicle",
    "sacrifice": r"sacrifice (?:a|another|an)\b|whenever (?:a|another) creature (?:you control )?dies",
    "tokens": r"create[sd]? .*token",
    "spells": r"instant or sorcery|noncreature spell|whenever you cast|prowess|magecraft|storm|copy target",
    "counters": r"\+1/\+1 counter|proliferate",
    "lifegain": r"gain \d+ life|gain life|lifelink|whenever you gain life",
    "draw": r"draw (?:a|two|three|\w+) cards?",
    "ramp": r"add \{|search your library for (?:a|up to \w+) (?:basic )?land|additional land",
    "removal": r"destroy target|exile target|deals? \d+ damage to (?:any|target)|-\d+/-\d+",
    "counterspell": r"counter target",
    "blink": r"exile .* return (?:it|that card|them) to the battlefield|enters? (?:the battlefield)?.*\bagain\b",
    "big": r"\bannihilator\b|emrakul|\bcast this spell\b.*\bfree\b",
    "cheat": r"put (?:a|an) .*(?:creature|artifact).* card .* onto the battlefield|without paying its mana cost",
    "etb": r"when .* enters",
    "lands": r"\blands? you control\b|landfall|play an additional land|land card",
    "tutor": r"search your library for a card",
    "stax": r"can't cast|spells cost \{\d\} more|players can't|doesn't untap",
    "planeswalker": r"planeswalker|loyalty",
    "aggro": r"haste|first strike|double strike|attacks each combat",
}


def load_oracle(path: Path = ORACLE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _tokens(name: str, o: dict) -> list[str]:
    text = o.get("oracle_text", "") or ""
    base = name[2:] if name.startswith("A-") else name
    for nm in {base, base.split(" // ")[0], base.split(",")[0]}:
        if len(nm) > 2:
            text = text.replace(nm, "CARDNAME")
    text = re.sub(r"\([^)]*\)", " ", text).lower()                       # reminder text
    text = re.sub(r"\{[^}]*\}", lambda m: " sym" + re.sub(r"[^a-z0-9]", "", m.group(0)) + " ", text)
    text = re.sub(r"\d+", "N", text)
    words = re.findall(r"[a-zA-Z+/\-]+", text)
    toks = ["w:" + w for w in words] + ["b:" + a + "_" + b for a, b in zip(words, words[1:])]
    tl = (o.get("type_line") or "").lower().replace("—", " ").split("//")[0]
    toks += ["t:" + t for t in tl.split() if t]
    toks += ["k:" + k.lower() for k in o.get("keywords", [])]
    toks += ["c:" + c for c in o.get("colors", [])] or ["c:none"]
    toks.append(f"mv:{min(int(o.get('cmc') or 0), 7)}")
    return toks


def _tags(o: dict) -> list[str]:
    text = ((o.get("oracle_text") or "") + " " + (o.get("type_line") or "")).lower()
    return ["tag:" + t for t, rx in TAGS.items() if re.search(rx, text)]


def features(names: list[str], oracle: dict, kind: str = "text", min_df: int = 3) -> np.ndarray:
    """TF-IDF rows (L2-normalized) for `names`. kind: 'text' (words, pairs, types, keywords,
    colors, mana value), 'tags' (mechanic tags, types, colors, mana value) or 'both'."""
    docs = []
    for n in names:
        o = oracle.get(n, {})
        t = _tokens(n, o) if o else []
        if kind == "tags":
            t = [x for x in t if x[:2] in ("t:", "c:", "mv")] + _tags(o) * 2
        elif kind == "both":
            t = t + _tags(o) * 3
        docs.append(Counter(t))
    df = Counter(tok for d in docs for tok in d)
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}
    X = np.zeros((len(names), len(vocab)))
    idf = {t: np.log((1 + len(names)) / (1 + df[t])) + 1 for t in vocab}
    for r, d in enumerate(docs):
        for t, c in d.items():
            if t in vocab:
                X[r, vocab[t]] = (1 + np.log(c)) * idf[t]
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X


def text_features(names: list[str], oracle: dict, tag_weight: float = 1.0) -> np.ndarray:
    """The chosen features: rules-text TF-IDF next to mechanic-tag TF-IDF, re-normalized.
    (Cross-validated on the 2025 cube model: pair-synergy correlation 0.45 vs 0.27 for
    color_mean; tags or text alone 0.42-0.44.)"""
    X = np.hstack([features(names, oracle, "text"), tag_weight * features(names, oracle, "tags")])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


TEXT_RIDGE_LAMBDA = 3.0


def color_mean(V, colors, train, target):
    """Mean V of training cards with the same color string (all training cards if none)."""
    out = np.zeros((len(target), V.shape[1]))
    for r, i in enumerate(target):
        same = [j for j in train if colors[j] == colors[i]]
        out[r] = V[same or train].mean(0)
    return out


def knn(X, V, train, target, k: int = 10, power: float = 2.0):
    S = X[target] @ X[train].T
    out = np.zeros((len(target), V.shape[1]))
    for r in range(len(target)):
        top = np.argsort(-S[r])[:k]
        wts = np.clip(S[r, top], 1e-6, None) ** power
        out[r] = (wts[:, None] * V[np.asarray(train)[top]]).sum(0) / wts.sum()
    return out


def kernel_ridge(X, Y, train, target, lam: float = 1.0):
    """Linear-kernel ridge (cosine similarity of TF-IDF rows) from features to Y, centered."""
    K = X[train] @ X[train].T
    mu = Y[train].mean(0)
    alpha = np.linalg.solve(K + lam * np.eye(len(train)), Y[train] - mu)
    return mu + (X[target] @ X[train].T) @ alpha


def predict(method: str, X, V, colors, train, target, **kw):
    train, target = list(train), list(target)
    if method == "zero":
        return np.zeros((len(target), V.shape[1]))
    if method == "color_mean":
        return color_mean(V, colors, train, target)
    if method == "knn":
        return knn(X, V, train, target, **kw)
    if method == "ridge":
        return kernel_ridge(X, V, train, target, **kw)
    if method == "text":                                       # the chosen predictor
        return kernel_ridge(X, V, train, target, lam=kw.get("lam", TEXT_RIDGE_LAMBDA))
    if method == "color_ridge":
        base_tr = color_mean(V, colors, train, train)          # (in-sample: includes the card itself)
        resid = V.copy()
        resid[train] = V[train] - base_tr
        return color_mean(V, colors, train, target) + kernel_ridge(X, resid, train, target, **kw)
    if method == "color_knn":
        base_tr = color_mean(V, colors, train, train)
        resid = V.copy()
        resid[train] = V[train] - base_tr
        return color_mean(V, colors, train, target) + knn(X, resid, train, target, **kw)
    raise ValueError(method)

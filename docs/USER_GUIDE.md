# User guide: the two draft apps

You have two separate apps. Run **one at a time**.

| App | What it does | Start it with |
|---|---|---|
| **Draft assistant** | Ranks every pack for win rate and blacks out all but the top N cards | `scripts/draft_assistant.py` |
| **Price overlay** | Shows each card's paper price and price rank in the pack, plus your main deck's total value | `scripts/price_overlay.py` |

Every command below is typed in **PowerShell**, starting in the repo folder. Always do this first:

```powershell
cd $env:USERPROFILE\mtg-draft-bot\repo
```

---

## Before any draft: Arena settings (once)

- **Options > Account > Detailed Logs (Plugin Support)**: on. Without it, picks aren't logged.
- **Options > Graphics**: *Windowed* or *Borderless*. Overlays can't draw over exclusive fullscreen.

---

## 1. Draft assistant (pick advice)

### Get data for a set (new set, or to refresh)

17Lands updates its data every few days. Download it, then retrain the model:

```powershell
.venv\Scripts\python scripts/download_17lands.py --set TRK --event PremierDraft --types draft game
```
```powershell
.venv\Scripts\python scripts/train_deck_model.py --set TRK
```

Replace `TRK` with the set code (e.g. `SOS`, `FDN`). For the cube:

```powershell
.venv\Scripts\python scripts/download_17lands.py --set "Powered Cube" --event PremierDraft --types draft game
```
```powershell
.venv\Scripts\python scripts/train_deck_model.py --set Cube_-_Powered
```

Not sure of a set's name? List what 17Lands has:

```powershell
.venv\Scripts\python scripts/download_17lands.py --list
```

> You can skip this step: if a set has no model yet, the assistant downloads the
> data and trains one by itself when the draft starts (takes a minute or two).
> Run it yourself when you want fresher data for a set you already have.

### Run it

```powershell
.venv\Scripts\python scripts/draft_assistant.py --top 3
```

Start it, then join the draft in Arena. `--top 3` = how many cards stay visible.
Close the advisor window to stop. When the draft ends it builds and rates a deck
and makes a pick-by-pick viewer (path shown in the advisor).

Practice run, no Arena needed:

```powershell
.venv\Scripts\python scripts/draft_assistant.py --top 3 --sim-17lands TRK --fake-screen
```

---

## 2. Price overlay (card values)

### Get prices (optional, makes the first packs instant)

Prices come from Scryfall (TCGplayer market price, USD, non-foil) and are kept for a
day. The overlay fetches missing prices by itself during the draft, so this is optional.

```powershell
.venv\Scripts\python scripts/fetch_prices.py --set TRK
```

For the cube (needs the cube's 17Lands data from section 1):

```powershell
.venv\Scripts\python scripts/fetch_prices.py --cube Cube_-_Powered
```

Add `--force` to refetch prices fetched earlier today.

### Run it

```powershell
.venv\Scripts\python scripts/price_overlay.py
```

Start it, then join the draft in Arena. Close the price window to stop.

- Each card gets a badge: `#1 $12.50` (#1 = most expensive in this pack).
- `≈$` = stand-in price (Arena's version of the card isn't a paper printing, so
  the cheapest regular paper printing is used). `n/a` = no price available.
- **Main deck total:** every pick counts as main deck. **Click a pick in the panel**
  to move it to the sideboard (click again to move it back). Once you submit your
  deck in Arena, Arena's own main deck / sideboard is used instead.

Practice run, no Arena needed:

```powershell
.venv\Scripts\python scripts/price_overlay.py --sim-17lands TRK --fake-screen
```

---

## Quick reference

| I want to... | Command |
|---|---|
| Draft with pick advice | `.venv\Scripts\python scripts/draft_assistant.py --top 3` |
| Draft with prices | `.venv\Scripts\python scripts/price_overlay.py` |
| Refresh a set's 17Lands data | `.venv\Scripts\python scripts/download_17lands.py --set TRK --event PremierDraft --types draft game` |
| Retrain after refreshing | `.venv\Scripts\python scripts/train_deck_model.py --set TRK` |
| Pre-fetch a set's prices | `.venv\Scripts\python scripts/fetch_prices.py --set TRK` |
| Pre-fetch cube prices | `.venv\Scripts\python scripts/fetch_prices.py --cube Cube_-_Powered` |
| Save my Arena logs now | `.venv\Scripts\python scripts/archive_logs.py` |

Both apps save your Arena logs to `logs/archive/` when they start (Arena only keeps the last two sessions).

## If something goes wrong

- **Nothing appears over Arena:** Arena is in exclusive fullscreen; switch to Borderless.
- **"Found 0/14 cards on screen":** Arena is minimized or covered; bring it to the front.
- **No picks show up:** Detailed Logs is off in Arena; turn it on and restart Arena.
- **`.venv\Scripts\python` not found:** you're not in the repo folder; run the `cd` line at the top.
- **First-time setup on a new PC:**
  ```powershell
  python -m venv .venv
  ```
  ```powershell
  .venv\Scripts\python -m pip install -r requirements.txt
  ```

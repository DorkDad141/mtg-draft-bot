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

### Cube: value the new cards (every few days during a cube run)

17Lands hasn't published full data for recent cube runs, so the model doesn't know
cards that are new to the cube. This values them from 17Lands' live stats for the
current run (how often each card is picked, played and wins). Run it after
`fetch_cube_list.py`, then every few days, as more games make it better:

```powershell
.venv\Scripts\python scripts/update_live_values.py
```

If 17Lands ever lists a newer "Powered Cube" dataset (`download_17lands.py --list`),
run the two cube commands above to retrain on it, then this again.

### Pick tweaks (on by default)

- **Play-rate discount.** Cards that drafters often leave in the sideboard even when on
  color (Portal to Phyrexia, Zuran Orb, combo pieces) are discounted, so "only good in the
  right deck" cards don't outrank staples. It uses `data/models/play_rates.<set>.<event>.json`;
  after downloading new 17Lands game data, rebuild it with
  `.venv\Scripts\python scripts/play_rates.py --set Cube_-_Powered`.
- **Early picks follow power.** Your first picks lean on raw card strength; colors phase in.
- **On-color lands.** From P1P5, nonbasic lands that make your likely colors get a small
  boost, fetchlands 1.5x. Make it stronger with `--land-bonus 0.005` (costs a little
  agreement with strong drafters in tests) or turn it off with `--land-bonus 0`.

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

### New cube run? Get the card list first

Each Arena Powered Cube run has an announcement on magic.wizards.com with the full
list. This saves it to `data/cubes/arena_powered_cube.txt` and prints what changed:

```powershell
.venv\Scripts\python scripts/fetch_cube_list.py
```

If Wizards posts the next run under a new address, give it with `--url <article link>`.
Then price every card on the list:

```powershell
.venv\Scripts\python scripts/fetch_prices.py --cube-list
```

and download every cube card's art, so badges appear instantly in both overlays
(about 20 minutes the first time; the art stays in `data/card_images/` for good):

```powershell
.venv\Scripts\python scripts/prefetch_card_images.py --cube-list
```

Start Arena once before this after an Arena update, so its card database knows the new cards.

### Get prices (optional, makes the first packs instant)

Prices come from Scryfall (TCGplayer market price, USD, non-foil) and are kept for a
day. The overlay fetches missing prices by itself during the draft, so this is optional.

```powershell
.venv\Scripts\python scripts/fetch_prices.py --set TRK
```

For the cube, use `--cube-list` (above).

Add `--force` to refetch prices fetched earlier today.

### Run it

```powershell
.venv\Scripts\python scripts/price_overlay.py
```

Start it, then join the draft in Arena. Close the price window to stop.

- Each card gets a badge: `#1 $12.50 · 8 pts` (#1 = most expensive in this pack).
- **Budget points** = floor(8 × log10(price)), never below 0. Under $1.34 = 0 pts,
  $10 = 8, $100 = 16, $1,000 = 24. The panel shows real price and points for every
  card, and both totals for your main deck and sideboard.
- `≈$` = stand-in price (Arena's version of the card isn't a paper printing, so
  the cheapest regular paper printing is used). `n/a` / `?` = no price available.
- `€$` = TCGplayer has no price for the card (it sells too rarely, e.g. Mox Jet), so
  its Cardmarket price is used, converted to what it would likely cost on TCGplayer
  (euros × the TCGplayer/Cardmarket price ratio of other $100+ cards, about 1.3).
- To set a card's price yourself, type it into `data\prices\overrides.json`,
  e.g. `"Mox Jet": 7500`. That beats every other source. Restart the overlay to use it.
- **Main deck total:** every pick counts as main deck. **Click a pick in the panel**
  to move it to the sideboard (click again to move it back). Once you submit your
  deck in Arena, Arena's own main deck / sideboard is used instead.
- **Sorting the picks:** click a column name (pick, card, price, pts) above your picks;
  click it again to flip the order. Sideboard cards always stay at the bottom.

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
| Rebuild play rates after new game data | `.venv\Scripts\python scripts/play_rates.py --set Cube_-_Powered` |
| Value new cube cards (every few days) | `.venv\Scripts\python scripts/update_live_values.py` |
| Get a new cube run's card list | `.venv\Scripts\python scripts/fetch_cube_list.py` |
| Pre-fetch cube prices | `.venv\Scripts\python scripts/fetch_prices.py --cube-list` |
| Pre-fetch cube card art (new cube list) | `.venv\Scripts\python scripts/prefetch_card_images.py --cube-list` |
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

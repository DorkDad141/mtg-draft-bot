"""Price overlay windows: a panel (pack by price + your picks with a clickable main/side
toggle and the main-deck total) and a click-through overlay with a price badge on every
pack card. Built on the draft assistant's OverlayUI (same always-on-top, click-through
and Arena-only gating), with its own panel content and badges.
"""

from __future__ import annotations

import tkinter as tk

from ..overlay.window import OverlayUI

GOLD, PALE, DARK = "#ffd75e", "#f3e3a6", "#2b2b30"


class PriceUI(OverlayUI):
    # Picks list columns (character ranges in a row): "  1-3 M Name...      $12.50   8"
    COLUMNS = (("pick", 0, 8), ("name", 8, 26), ("price", 26, 35), ("pts", 35, 40))

    def __init__(self, on_toggle=None, on_sort=None, **kwargs):
        kwargs.setdefault("title", "Draft prices")
        super().__init__(top_n=0, **kwargs)
        self.on_toggle = on_toggle            # called (in the Tk thread) with a pick row index
        self.on_sort = on_sort                # called (in the Tk thread) with a column name
        sw = self.root.winfo_screenwidth()
        self.root.geometry(f"370x820+{sw - 380}+40")
        mono = ("Consolas", 9)                    # fixed width, so names and prices line up
        self.listbox.config(height=15, font=mono)
        self.listbox.tag_configure("top", foreground=GOLD, font=mono + ("bold",))
        self.lanes.config(wraplength=350)
        self.header.config(wraplength=350)
        self.lanes.config(fg="#cfcfd6")
        self.total = tk.Label(self.root, text="", font=self.f_title, fg="#9fd4a8", bg="#1c1c20",
                              anchor="w", justify="left", wraplength=350)
        self.total.pack(fill="x", padx=10, pady=(4, 0), before=self.status)
        self.hint = tk.Label(self.root, text="Click a pick to move it between main deck and sideboard.",
                             font=self.f_small, fg="#8a8a90", bg="#1c1c20", anchor="w", justify="left",
                             wraplength=350)
        self.hint.pack(fill="x", padx=10, before=self.status)
        self.picks = tk.Text(self.root, font=mono, bg="#232328", fg="#e6e6e6", relief="flat",
                             height=16, wrap="none", cursor="hand2")
        self.picks.pack(fill="both", expand=True, padx=10, pady=6, before=self.status)
        self.picks.tag_configure("side", foreground="#7a7a80", overstrike=True)
        self.picks.tag_configure("main", foreground="#e6e6e6")
        self.picks.tag_configure("hdr", foreground="#9a9aa2")
        self.picks.tag_configure("cols", foreground="#b8b8c0", underline=True)
        self.picks.tag_configure("sorted", foreground=GOLD, underline=True)
        self.picks.bind("<Button-1>", self._click)
        self._pick_rows = 0
        self._pick_offset = 0

    # ---- thread-safe API ------------------------------------------------------
    def show_picks(self, total: str, header: str, rows: list[tuple[str, str, bool]], hint: str = "",
                   sort: tuple[str, bool] = ("pick", False)) -> None:
        """rows: (left text, price text, in main deck); sort: (column, descending) for the header."""
        self.q.put(("picks", total, header, rows, hint, sort))

    def set_price_badges(self, badges: list[tuple[tuple, str, int | None]]) -> None:
        """badges: (box to anchor at (x0, y0, x1, y1), text, price rank or None)."""
        self.q.put(("pbadges", badges))

    # ---- Tk thread --------------------------------------------------------------
    def _do_picks(self, total, header, rows, hint, sort=("pick", False)):
        self.total.config(text=total)
        if hint:
            self.hint.config(text=hint)
        t = self.picks
        top = t.yview()[0]                      # keep the scroll position across redraws
        t.config(state="normal")
        t.delete("1.0", "end")
        t.insert("end", header + "\n", "hdr")
        labels = {"pick": "pick", "name": "card", "price": "price", "pts": "pts"}
        for col, a, b in self.COLUMNS:
            mark = (" ▼" if sort[1] else " ▲") if col == sort[0] else ""
            text = labels[col] + mark
            cell = f"{text:<{b - a}}" if col in ("pick", "name") else f"{text:>{b - a}}"
            t.insert("end", cell, "sorted" if col == sort[0] else "cols")
        t.insert("end", "\n")
        self._pick_offset = 3                   # row i is on text line i + 3
        for left, right, main in rows:
            t.insert("end", f"{left[:26]:<26}{right:>14}\n", "main" if main else "side")
        self._pick_rows = len(rows)
        t.config(state="disabled")
        t.yview_moveto(top)

    def _do_pack(self, header, lanes, rows, status):
        """Like the assistant's panel, but narrower columns for the fixed-width font."""
        self.header.config(text=header)
        self.lanes.config(text=lanes)
        lb = self.listbox
        lb.config(state="normal")
        lb.delete("1.0", "end")
        if rows:
            lb.insert("end", f"{'':<26}{'price':>9}{'pts':>5}\n", "dim")
        for left, right, top in rows:
            lb.insert("end", f"{left[:26]:<26}{right:>14}\n", "top" if top else "")
        lb.config(state="disabled")
        if status:
            self.status.config(text=status)

    def _click(self, e):
        line, char = map(int, self.picks.index(f"@{e.x},{e.y}").split("."))
        if line == self._pick_offset - 1:       # the column header: sort
            for col, a, b in self.COLUMNS:
                if a <= char < b and self.on_sort:
                    self.on_sort(col)
            return "break"
        i = line - self._pick_offset
        if 0 <= i < self._pick_rows and self.on_toggle:
            self.on_toggle(i)
        return "break"

    def _do_pbadges(self, badges):
        if self.overlay is None:
            return
        if self._active:
            self._keep_on_top()
        c = self.canvas
        c.delete("all")
        font = self.f_small + ("bold",)
        for (x0, y0, x1, y1), text, rank in badges:
            w = max(40, 8 * len(text) + 10)
            bg = GOLD if rank == 1 else PALE if rank in (2, 3) else DARK
            fg = "#1a1a1a" if rank in (1, 2, 3) else "#f2f2f2"
            bx, by = x0 + 4, y1 - 28                # bottom-left of the art: keeps name and text box readable
            c.create_rectangle(bx, by, bx + w, by + 24, fill=bg, outline="#111111")
            c.create_text(bx + w / 2, by + 12, text=text, fill=fg, font=font)

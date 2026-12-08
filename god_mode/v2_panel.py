"""GUI for ARTIM v2: tab, world view, symbol buttons, curves.

Buttons only inject raw physics/feelings/symbols. No meaning is assigned.
"""

import tkinter as tk
from tkinter import ttk

V2_CELL_COLORS = {1: "#27ae60", 2: "#8e44ad", 3: "#7f8c8d", 4: "#a0522d", 5: "#d4ac0d", 6: "#1e8449"}
LEVEL_NAMES = ("L0 غذا + حضور", "L1 + سمی، روز/شب", "L2 + شکارچی", "L3 + سنگ/پناه/طوفان", "L4 + دانه/کاشت")


class V2Panel:
    def _build_v2_tab(self, sidebar):
        tab = ttk.Frame(sidebar)
        sidebar.add(tab, text="v2")
        ttk.Button(tab, text="شروع جهان تازهٔ ARTIM v2", command=self.gui_new_v2_world).pack(fill=tk.X, padx=10, pady=(8, 3))
        row = ttk.Frame(tab)
        row.pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(row, text="غذا/نوازش (لذت)", command=self.gui_v2_feed).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row, text="تنبیه (درد)", command=self.gui_v2_punish).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Label(tab, text="نماد بفرستید (بدون معنای از پیش):", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        srow = ttk.Frame(tab)
        srow.pack(fill=tk.X, padx=10, pady=2)
        for k in range(8):
            ttk.Button(srow, text=str(k), width=3, command=lambda k=k: self.gui_v2_symbol(k)).pack(side=tk.LEFT, expand=True, fill=tk.X)
        lrow = ttk.Frame(tab)
        lrow.pack(fill=tk.X, padx=10, pady=2)
        self.v2_level_combo = ttk.Combobox(lrow, state="readonly", values=LEVEL_NAMES, width=24)
        self.v2_level_combo.set(LEVEL_NAMES[0])
        self.v2_level_combo.pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(lrow, text="تنظیم سطح", command=self.gui_v2_set_level).pack(side=tk.LEFT)
        ttk.Button(tab, text="حذف حضور انسان", command=self.gui_v2_clear_presence).pack(fill=tk.X, padx=10, pady=2)
        ttk.Label(tab, text="کلیک روی نقشه = جای حضور شما", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.lbl_v2 = ttk.Label(tab, text="", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_v2.pack(anchor=tk.W, padx=10, pady=4)
        ttk.Label(tab, text="آبی = طول عمر هر زندگی | قرمز = کنجکاوی | سبز = خطای پیش‌بینی", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.v2_chart = tk.Canvas(tab, width=350, height=130, bg="white", highlightthickness=1, highlightbackground="#bbbbbb")
        self.v2_chart.pack(padx=10, pady=3)
        ttk.Label(tab, text="گزارش نمادها:", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.v2_symbol_list = tk.Listbox(tab, height=7)
        self.v2_symbol_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=3)
        self._v2_chart_key = None

    # ------------------------------------------------------------ actions
    def _v2(self):
        return getattr(self.engine, "v2", None) if getattr(self.engine, "v2_mode", False) else None

    def gui_new_v2_world(self):
        try:
            world = self.multiverse.create_world(name="ARTIM v2", config_overrides={"evolution_mode": "v2"}, activate=True)
        except ImportError:
            self.status_message = "برای v2 باید numpy نصب باشد: pip install numpy"
            self.update_stats()
            return
        self.engine = world.engine
        self.god.engine = self.engine
        self.selected_org_id = None
        self.status_message = "جهان v2 با بذر %s ساخته شد" % self.engine.seed
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()

    def gui_v2_feed(self):
        if self._v2():
            self._v2().world.feed()
            self.update_stats()

    def gui_v2_punish(self):
        if self._v2():
            self._v2().world.punish()
            self.update_stats()

    def gui_v2_symbol(self, k):
        if self._v2():
            self._v2().world.send_symbol(k)
            self.status_message = "نماد %d فرستاده شد" % k
            self.update_stats()

    def gui_v2_set_level(self):
        if self._v2():
            name = self.v2_level_combo.get()
            level = LEVEL_NAMES.index(name) if name in LEVEL_NAMES else 0
            self._v2().set_level(level)
            self.update_canvas()
            self.update_stats()

    def gui_v2_clear_presence(self):
        if self._v2():
            self._v2().world.clear_presence()
            self.update_canvas()

    def _v2_cell(self):
        _ws, _hs, view_w, view_h = self._canvas_scale()
        n = self._v2().world.size
        return min(view_w, view_h) / float(n)

    def v2_canvas_click(self, event):
        cell = self._v2_cell()
        w = self._v2().world
        w.set_presence(int(event.x / cell), int(event.y / cell))
        self.status_message = "حضور شما در (%d, %d)" % w.presence
        self.update_canvas()
        self.update_stats()

    # ------------------------------------------------------------- render
    def _draw_v2_world(self):
        import math

        c = self.canvas
        c.delete("all")
        w = self._v2().world
        n = w.size
        cell = self._v2_cell()
        bg = "#2c3e50" if w.is_night() else "#fdfefe"
        c.create_rectangle(0, 0, n * cell, n * cell, fill=bg, outline="")
        if w.storm():
            c.create_rectangle(0, 0, n * cell, 6, fill="#5d6d7e", outline="")
        for i, v in enumerate(w.cells):
            if v:
                x, y = i % n, i // n
                c.create_rectangle(x * cell, y * cell, (x + 1) * cell, (y + 1) * cell, fill=V2_CELL_COLORS.get(v, "#555"), outline="")
        for p in w.predators:
            x, y = p
            c.create_polygon(x * cell + cell / 2, y * cell, (x + 1) * cell, (y + 1) * cell, x * cell, (y + 1) * cell, fill="#c0392b", outline="black")
        if w.presence:
            x, y = w.presence
            c.create_oval(x * cell - cell * .4, y * cell - cell * .4, (x + 1.4) * cell, (y + 1.4) * cell, outline="#e91e63", width=3)
        mx, my = (w.x + 0.5) * cell, (w.y + 0.5) * cell
        for ang, dist, kind in list(w.last_rays or []):
            c.create_line(mx, my, mx + math.cos(ang) * dist * cell, my + math.sin(ang) * dist * cell,
                          fill="#bbbbbb" if kind is None else "#f39c12", dash=(2, 2))
        c.create_rectangle(w.x * cell, w.y * cell, (w.x + 1) * cell, (w.y + 1) * cell, fill="#3498db", outline="black", width=2)
        ang = w.facing * math.pi / 2.0 - math.pi / 2.0
        c.create_line(mx, my, mx + math.cos(ang) * cell, my + math.sin(ang) * cell, fill="black", width=2, arrow=tk.LAST)
        recent = [e for e in w.symbol_log[-3:] if e["who"] == "organism" and w.tick - e["tick"] <= 3]
        for e in recent:
            c.create_text(mx, my - cell * 1.2, text=str(e["symbol"]), fill="#c0392b", font=("Arial", 12, "bold"))

    # -------------------------------------------------------------- stats
    def update_v2_panel(self):
        if not hasattr(self, "lbl_v2"):
            return
        r = self._v2()
        if r is None:
            self.lbl_v2.config(text="این جهان v2 نیست. دکمهٔ بالا را بزنید (نیاز به numpy).")
            self.v2_chart.delete("all")
            self._v2_chart_key = None
            return
        st = r.stats()
        mood = "لذت" if st["feeling"] > 0.05 else ("درد" if st["feeling"] < -0.05 else "خنثی")
        self.lbl_v2.config(text=(
            "سطح فعلی: %s (بیشترین %d)\nزندگی شمارهٔ %d | سن %d | انرژی %.1f\n"
            "احساس: %+.3f (%s) | کنجکاوی: %.4f\nخطای پیش‌بینی %.4f / پایه %.4f\n"
            "عمر ۱۰ زندگی اخیر: %s | طولانی‌ترین: %d | یادگیری: %s"
        ) % (LEVEL_NAMES[st["level"]], st["max_level"], st["life"], st["age"], st["energy"], st["feeling"], mood,
             st["curiosity"], st["pred_err"], st["base_err"], "، ".join(map(str, st["last_lifespans"])) or "—",
             st["longest"], "روشن" if st["learning"] else "خاموش"))
        key = (len(r.lives), st["life"])
        if key != self._v2_chart_key:
            self._v2_chart_key = key
            self._draw_v2_chart(r.lives[-200:])
        self.v2_symbol_list.delete(0, tk.END)
        for e in reversed(r.world.symbol_log[-12:]):
            who = "شما" if e["who"] == "human" else "موجود"
            self.v2_symbol_list.insert(tk.END, "t%d %s: نماد %d" % (e["tick"], who, e["symbol"]))

    def _draw_v2_chart(self, lives):
        ch = self.v2_chart
        ch.delete("all")
        if not lives:
            return
        w, h = 350.0, 130.0
        step = w / max(1, len(lives) - 1)
        for key, color in (("lifespan", "#2980b9"), ("curiosity", "#c0392b"), ("pred_err", "#27ae60")):
            vals = [float(r.get(key, 0.0) or 0.0) for r in lives]
            top = max(vals) or 1.0
            pts = []
            for i, v in enumerate(vals):
                pts.extend((i * step, h - 4 - (h - 8) * v / top))
            if len(pts) >= 4:
                ch.create_line(*pts, fill=color)

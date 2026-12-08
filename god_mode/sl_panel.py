"""GUI pieces for mode ``single_learner`` (v0.17): tab, camera view, minimap.

Buttons only inject raw physics/feelings (pleasure, pain, pulse patterns,
a presence point). Nothing here tells the organism what to do.
"""

import math
import tkinter as tk
from tkinter import ttk

SL_OBJECT_COLORS = {"stone": "#7f8c8d", "wood": "#a0522d", "wall": "#2c3e50", "gate": "#34495e", "switch": "#16a085"}
SL_FOOD_COLORS = {"food": "#27ae60", "rich": "#f1c40f", "toxic": "#8e44ad"}
SL_TERRAIN_COLORS = {1: "#d5f5e3", 2: "#f5e6d3", 3: "#fadbd8"}
SL_SOUND_COLORS = {"sound_a": "#2980b9", "sound_b": "#e67e22", "sound_c": "#c0392b"}


class SingleLearnerPanel:
    # ---------------------------------------------------------------- layout
    def _build_sl_tab(self, sidebar):
        tab = ttk.Frame(sidebar)
        sidebar.add(tab, text="یادگیرنده")
        self.sl_zoom = 40
        self.sl_show_rays = tk.BooleanVar(value=True)
        ttk.Button(tab, text="شروع جهان تازهٔ یک موجود یادگیرنده", command=self.gui_new_single_world).pack(fill=tk.X, padx=10, pady=(8, 3))
        row = ttk.Frame(tab)
        row.pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(row, text="غذا/نوازش (لذت)", command=self.gui_sl_feed).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row, text="تنبیه (درد)", command=self.gui_sl_punish).pack(side=tk.LEFT, expand=True, fill=tk.X)
        row2 = ttk.Frame(tab)
        row2.pack(fill=tk.X, padx=10, pady=2)
        for kind, label in (("short", "پالس کوتاه"), ("long", "پالس بلند"), ("rhythm", "پالس ریتمیک")):
            ttk.Button(row2, text=label, command=lambda k=kind: self.gui_sl_pulse(k)).pack(side=tk.LEFT, expand=True, fill=tk.X)
        row3 = ttk.Frame(tab)
        row3.pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(row3, text="بزرگ‌نمایی +", command=lambda: self.gui_sl_zoom(-8)).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row3, text="کوچک‌نمایی −", command=lambda: self.gui_sl_zoom(8)).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row3, text="حذف حضور انسان", command=self.gui_sl_clear_presence).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Checkbutton(tab, text="نمایش پرتوهای چشم", variable=self.sl_show_rays, command=self.update_canvas).pack(anchor=tk.W, padx=10)
        ttk.Label(tab, text="کلیک روی نقشه = جای حضور شما (موجود جهت و فاصله را حس می‌کند)", font=("Arial", 8), wraplength=350).pack(anchor=tk.W, padx=10)
        self.lbl_sl = ttk.Label(tab, text="", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_sl.pack(anchor=tk.W, padx=10, pady=4)
        ttk.Label(tab, text="نمودار طول عمر هر زندگی (آبی) و میانگین متحرک (قرمز)", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.sl_chart = tk.Canvas(tab, width=350, height=120, bg="white", highlightthickness=1, highlightbackground="#bbbbbb")
        self.sl_chart.pack(padx=10, pady=3)
        ttk.Label(tab, text="صداهای موجود:", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.sl_sound_list = tk.Listbox(tab, height=6)
        self.sl_sound_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=3)
        self._sl_chart_key = None

    # ---------------------------------------------------------------- actions
    def gui_new_single_world(self):
        world = self.multiverse.create_world(
            name="یک موجود یادگیرنده", config_overrides={"evolution_mode": "single_learner"}, activate=True,
        )
        self.engine = world.engine
        self.god.engine = self.engine
        self.selected_org_id = None
        self.status_message = "جهان یادگیرنده با بذر %s ساخته شد" % self.engine.seed
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()

    def _sl_ready(self):
        return bool(getattr(self.engine, "single_mode", False))

    def gui_sl_feed(self):
        if self._sl_ready():
            self.engine.sl_feed()
            self.status_message = "لذت/غذا داده شد"
            self.update_stats()

    def gui_sl_punish(self):
        if self._sl_ready():
            self.engine.sl_punish()
            self.status_message = "درد داده شد"
            self.update_stats()

    def gui_sl_pulse(self, kind):
        if self._sl_ready():
            self.engine.sl_pulse(kind)
            self.status_message = "پالس %s فرستاده شد" % kind
            self.update_stats()

    def gui_sl_clear_presence(self):
        if self._sl_ready():
            self.engine.sl_clear_presence()
            self.update_canvas()

    def gui_sl_zoom(self, delta):
        self.sl_zoom = max(12, min(200, int(getattr(self, "sl_zoom", 40)) + int(delta)))
        self.update_canvas()

    def _sl_view(self):
        """Camera window: (origin x, origin y, cells across, cells down, px per cell)."""
        _ws, _hs, view_w, view_h = self._canvas_scale()
        env = self.engine.env
        cells_x = min(env.width, int(getattr(self, "sl_zoom", 40)))
        cell = view_w / float(cells_x)
        cells_y = min(env.height, max(1, int(view_h / cell)))
        org = getattr(self.engine, "sl_organism", None)
        cx, cy = (org.x, org.y) if org is not None else (env.width // 2, env.height // 2)
        return cx - cells_x // 2, cy - cells_y // 2, cells_x, cells_y, cell, view_w, view_h

    def sl_canvas_click(self, event):
        ox, oy, _cx, _cy, cell, _vw, _vh = self._sl_view()
        x, y = self.engine.env.normalize_pos((ox + int(event.x / cell), oy + int(event.y / cell)))
        self.engine.sl_set_presence(x, y)
        self.status_message = "حضور شما در (%d, %d)" % (x, y)
        self.update_canvas()
        self.update_stats()

    # ----------------------------------------------------------------- render
    def _draw_single_world(self):
        c = self.canvas
        c.delete("all")
        engine = self.engine
        env = engine.env
        slw = engine.sl_world
        ox, oy, cells_x, cells_y, cell, view_w, view_h = self._sl_view()
        topo = env.topology

        def screen(pos):
            dx = (pos[0] - ox) % env.width
            dy = (pos[1] - oy) % env.height
            if dx >= cells_x or dy >= cells_y:
                return None
            return dx * cell, dy * cell

        if env.terrain and self.show_terrain.get():
            for gy in range(cells_y):
                for gx in range(cells_x):
                    wx, wy = topo.normalize(ox + gx, oy + gy)
                    code = env.terrain[wy][wx]
                    if code and (code != 3 or self.show_hazards.get()):
                        c.create_rectangle(gx * cell, gy * cell, (gx + 1) * cell, (gy + 1) * cell,
                                           fill=SL_TERRAIN_COLORS.get(code, "#eee"), outline="")
        if env.storm_active():
            c.create_rectangle(0, 0, view_w, 8, fill="#5d6d7e", outline="")
        for pos in env.resources:
            p = screen(pos)
            if p:
                c.create_oval(p[0] + cell * .15, p[1] + cell * .15, p[0] + cell * .85, p[1] + cell * .85,
                              fill=SL_FOOD_COLORS.get(env.resource_kinds.get(pos, "food"), "green"), outline="")
        for pos, kind in env.objects.items():
            p = screen(pos)
            if p:
                c.create_rectangle(p[0], p[1], p[0] + cell, p[1] + cell, fill=SL_OBJECT_COLORS.get(kind, "#555"), outline="")
        if slw is not None:
            for pos in slw.seeds:
                p = screen(pos)
                if p:
                    c.create_oval(p[0] + cell * .35, p[1] + cell * .35, p[0] + cell * .65, p[1] + cell * .65, fill="#d4ac0d", outline="")
            for pos in slw.plants:
                p = screen(pos)
                if p:
                    c.create_line(p[0] + cell / 2, p[1] + cell, p[0] + cell / 2, p[1] + cell * .2, fill="#1e8449", width=2)
            for threat in slw.threats:
                p = screen((threat["x"], threat["y"]))
                if p:
                    c.create_polygon(p[0] + cell / 2, p[1], p[0] + cell, p[1] + cell, p[0], p[1] + cell, fill="#c0392b", outline="black")
            if slw.presence is not None:
                p = screen(slw.presence)
                if p:
                    c.create_oval(p[0] - cell * .3, p[1] - cell * .3, p[0] + cell * 1.3, p[1] + cell * 1.3, outline="#e91e63", width=3)
        org = engine.sl_organism
        if org is not None:
            p = screen((org.x, org.y))
            if p:
                mx, my = p[0] + cell / 2, p[1] + cell / 2
                if slw is not None and self.sl_show_rays.get():
                    for angle, end, kind in list(slw.last_rays or []):
                        d = topo.delta(org.x, org.y, end[0], end[1])
                        length = max(0.5, math.hypot(d[0], d[1]))
                        color = "#bbbbbb" if kind is None else "#f39c12"
                        c.create_line(mx, my, mx + math.cos(angle) * length * cell, my + math.sin(angle) * length * cell,
                                      fill=color, dash=(2, 2))
                c.create_rectangle(p[0], p[1], p[0] + cell, p[1] + cell, fill="#3498db", outline="black", width=2)
                face = float(getattr(org, "sl_facing", 0.0) or 0.0)
                c.create_line(mx, my, mx + math.cos(face) * cell, my + math.sin(face) * cell, fill="black", width=2, arrow=tk.LAST)
                if slw is not None:
                    for entry in slw.sound_log[-5:]:
                        if engine.tick_count - int(entry.get("tick", 0)) <= 3:
                            color = SL_SOUND_COLORS.get(entry.get("kind"), "#000")
                            c.create_oval(mx - cell * 1.5, my - cell * 1.5, mx + cell * 1.5, my + cell * 1.5, outline=color, width=2)
        self._draw_sl_minimap(view_w, ox, oy, cells_x, cells_y)

    def _draw_sl_minimap(self, view_w, ox, oy, cells_x, cells_y):
        c = self.canvas
        env = self.engine.env
        size = 140.0
        x0, y0 = view_w - size - 6, 6
        sx, sy = size / env.width, size / env.height
        c.create_rectangle(x0, y0, x0 + size, y0 + size, fill="white", outline="black", tags=("minimap",))
        for (x, y) in env.resources:
            c.create_rectangle(x0 + x * sx, y0 + y * sy, x0 + x * sx + 1, y0 + y * sy + 1, outline="", fill="#82e0aa", tags=("minimap",))
        for (x, y) in env.objects:
            c.create_rectangle(x0 + x * sx, y0 + y * sy, x0 + x * sx + 1, y0 + y * sy + 1, outline="", fill="#566573", tags=("minimap",))
        slw = self.engine.sl_world
        if slw is not None:
            for t in slw.threats:
                c.create_oval(x0 + t["x"] * sx - 2, y0 + t["y"] * sy - 2, x0 + t["x"] * sx + 2, y0 + t["y"] * sy + 2, fill="#c0392b", outline="", tags=("minimap",))
            if slw.presence is not None:
                px, py = slw.presence
                c.create_oval(x0 + px * sx - 3, y0 + py * sy - 3, x0 + px * sx + 3, y0 + py * sy + 3, outline="#e91e63", width=2, tags=("minimap",))
        org = self.engine.sl_organism
        if org is not None:
            c.create_oval(x0 + org.x * sx - 3, y0 + org.y * sy - 3, x0 + org.x * sx + 3, y0 + org.y * sy + 3, fill="#3498db", outline="black", tags=("minimap",))
        c.create_rectangle(x0 + (ox % env.width) * sx, y0 + (oy % env.height) * sy,
                           x0 + (ox % env.width + cells_x) * sx, y0 + (oy % env.height + cells_y) * sy,
                           outline="#e67e22", tags=("minimap",))

    # ------------------------------------------------------------------ stats
    def update_sl_panel(self):
        if not hasattr(self, "lbl_sl"):
            return
        engine = self.engine
        if not getattr(engine, "single_mode", False):
            self.lbl_sl.config(text="این جهان در حالت یادگیرنده نیست. دکمهٔ بالا را بزنید.")
            self.sl_chart.delete("all")
            self._sl_chart_key = None
            return
        st = engine.single_learner_stats()
        feeling = st["feeling"]
        mood = "لذت" if feeling > 0.05 else ("درد" if feeling < -0.05 else "خنثی")
        counters = st["counters"]
        self.lbl_sl.config(text=(
            "زندگی شمارهٔ %d | سن %d | انرژی %.1f\n"
            "احساس فعلی: %+.3f (%s)\n"
            "عمر ۱۰ زندگی اخیر: %s\n"
            "طولانی‌ترین عمر: %d | حمل: %s | یادگیری: %s\n"
            "ساخت %d | کاشت %d | رشد گیاه %d | برخورد شکارچی %d | پناه %d"
        ) % (st["life"], st["age"], st["energy"], feeling, mood,
             "، ".join(str(v) for v in st["last_lifespans"]) or "—", st["longest"],
             st["carry"] or "—", "روشن" if st["learning"] else "خاموش",
             counters.get("build", 0), counters.get("plant", 0), counters.get("plant_grown", 0),
             counters.get("threat_contact", 0), counters.get("enclosed_ticks", 0)))
        lives = engine.sl_lives
        key = (len(lives), st["life"])
        if key != self._sl_chart_key:
            self._sl_chart_key = key
            self._draw_sl_chart([r["lifespan"] for r in lives[-200:]])
        self.sl_sound_list.delete(0, tk.END)
        for entry in reversed(st["sounds"]):
            self.sl_sound_list.insert(tk.END, "t%s %s @%s" % (entry.get("tick"), entry.get("kind"), entry.get("pos")))

    def _draw_sl_chart(self, values):
        ch = self.sl_chart
        ch.delete("all")
        if not values:
            return
        w, h = 350.0, 120.0
        top = float(max(values)) or 1.0
        n = len(values)
        step = w / max(1, n - 1)
        pts = []
        for i, v in enumerate(values):
            pts.extend((i * step, h - 4 - (h - 8) * v / top))
        if len(pts) >= 4:
            ch.create_line(*pts, fill="#2980b9")
        avg = []
        for i in range(n):
            window = values[max(0, i - 9): i + 1]
            avg.extend((i * step, h - 4 - (h - 8) * (sum(window) / len(window)) / top))
        if len(avg) >= 4:
            ch.create_line(*avg, fill="#c0392b", width=2)
        ch.create_text(4, 4, anchor=tk.NW, text="max %d" % top, font=("Arial", 7))

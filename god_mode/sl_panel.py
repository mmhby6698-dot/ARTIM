"""GUI pieces for the «یادگیرنده» tab (single organism, v0.17): status, controls, camera view.

Buttons only inject raw physics / feelings (pleasure, pain, pulse patterns,
a presence point). Nothing here tells the organism what to do.
"""

import math
import tkinter as tk
from tkinter import ttk

from god_mode import ui_common as ui

SL_OBJECT_COLORS = {"stone": ui.C_STONE, "wood": ui.C_WOOD, "wall": ui.C_WALL, "gate": "#34495e", "switch": "#16a085"}
SL_FOOD_COLORS = {"food": ui.C_FOOD, "rich": ui.C_RICH, "toxic": ui.C_TOXIC}
SL_TERRAIN_COLORS = {1: "#d5f5e3", 2: "#f5e6d3", 3: "#fadbd8"}
SL_SOUND_COLORS = {"sound_a": "#2980b9", "sound_b": "#e67e22", "sound_c": "#c0392b"}
SL_SOUND_NAMES = {"sound_a": "صدای الف", "sound_b": "صدای ب", "sound_c": "صدای ج"}
SL_LEGEND = (
    ("organism", ui.C_ORGANISM, "موجود، پیکانش جهت نگاه است"),
    ("circle", ui.C_FOOD, "غذا"),
    ("circle", ui.C_RICH, "غذای پرانرژی"),
    ("circle", ui.C_TOXIC, "غذای سمی"),
    ("triangle", ui.C_PREDATOR, "شکارچی"),
    ("square", ui.C_STONE, "سنگ"),
    ("square", ui.C_WOOD, "چوب"),
    ("square", ui.C_WALL, "دیوار"),
    ("dot", ui.C_SEED, "دانه"),
    ("square", "#d5f5e3", "زمین حاصلخیز"),
    ("square", "#fadbd8", "زمین خطرناک"),
    ("ring", ui.C_PRESENCE, "نقطهٔ حضور شما"),
)


class SingleLearnerPanel:
    # ---------------------------------------------------------------- layout
    def _build_sl_tab(self, parent):
        sf = ui.ScrollFrame(parent)
        body = sf.body
        self.sl_zoom = 40
        self.sl_show_rays = tk.BooleanVar(value=True)
        ui.rtl_label(body, "یادگیرنده: نسخهٔ قدیمی‌تر با چشم، درد و لذت و جهانی بزرگ‌تر", style="Title.TLabel").pack(fill=tk.X, padx=8, pady=(8, 2))
        box = ttk.LabelFrame(body, text="وضعیت موجود")
        box.pack(fill=tk.X, padx=8, pady=4)
        g = self.sl_grid = ui.ValueGrid(box)
        g.add("energy", "انرژی", "مثل سوخت است. اگر صفر شود موجود می‌میرد.", bar=True, maximum=300)
        g.add("age", "سن این زندگی (گام)")
        g.add("life", "شمارهٔ زندگی", "هر بار که می‌میرد زندگی تازه‌ای شروع می‌شود و یادگیری‌اش می‌ماند.")
        g.add("feeling", "احساس لحظه‌ای", "عدد مثبت یعنی لذت و منفی یعنی درد.")
        g.add("mood", "حال او")
        g.add("carry", "در دست دارد", "چیزی که حمل می‌کند.")
        g.add("learning", "یادگیری", "روشن یعنی از لذت و درد یاد می‌گیرد.")
        g.frame.pack(fill=tk.X, padx=6, pady=4)
        lf = ttk.LabelFrame(body, text="عمر زندگی‌ها")
        lf.pack(fill=tk.X, padx=8, pady=4)
        lg = self.sl_lives = ui.ValueGrid(lf)
        lg.add("last", "عمر آخرین زندگی", "بر حسب گام.")
        lg.add("mean10", "میانگین عمر ۱۰ زندگی اخیر")
        lg.add("best", "طولانی‌ترین عمر")
        lg.add("done", "زندگی‌های تمام‌شده")
        lg.frame.pack(fill=tk.X, padx=6, pady=4)
        self.sl_status_line = ui.rtl_label(lf, "", wraplength=390)
        self.sl_status_line.pack(fill=tk.X, padx=8, pady=(2, 6))
        cf = ttk.LabelFrame(body, text="کارهایی که انجام داده")
        cf.pack(fill=tk.X, padx=8, pady=4)
        cg = self.sl_counts = ui.ValueGrid(cf)
        cg.add("build", "ساختن")
        cg.add("plant", "کاشتن")
        cg.add("grown", "گیاه رشد‌کرده")
        cg.add("threat", "برخورد با شکارچی")
        cg.add("shelter", "گام‌های داخل پناه", "چند گام در جایی بوده که دورش بسته است.")
        cg.frame.pack(fill=tk.X, padx=6, pady=4)

        inter = ttk.LabelFrame(body, text="تعامل با موجود")
        inter.pack(fill=tk.X, padx=8, pady=4)
        row = ttk.Frame(inter)
        row.pack(fill=tk.X, padx=6, pady=3)
        b1 = ttk.Button(row, text="غذا و نوازش", command=self.gui_sl_feed)
        b2 = ttk.Button(row, text="تنبیه", command=self.gui_sl_punish)
        b1.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        b2.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        ui.tip(b1, "به او لذت می‌دهد.")
        ui.tip(b2, "به او درد می‌دهد.")
        ui.rtl_label(inter, "الگوی صدا بفرستید (بی‌معنی؛ او باید خودش یاد بگیرد):", style="Hint.TLabel").pack(fill=tk.X, padx=8)
        row2 = ttk.Frame(inter)
        row2.pack(fill=tk.X, padx=6, pady=2)
        for kind, label in (("rhythm", "ریتمیک"), ("long", "بلند"), ("short", "کوتاه")):
            b = ttk.Button(row2, text=label, command=lambda k=kind: self.gui_sl_pulse(k))
            b.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
            ui.tip(b, "یک الگوی صوتی %s می‌فرستد." % label)
        row3 = ttk.Frame(inter)
        row3.pack(fill=tk.X, padx=6, pady=2)
        ttk.Button(row3, text="نزدیک‌تر", command=lambda: self.gui_sl_zoom(-8)).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row3, text="دورتر", command=lambda: self.gui_sl_zoom(8)).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        bp = ttk.Button(row3, text="حذف نقطهٔ حضور", command=self.gui_sl_clear_presence)
        bp.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        c = ttk.Checkbutton(inter, text="نمایش پرتوهای چشم", variable=self.sl_show_rays, command=self.update_canvas)
        c.pack(anchor="e", padx=8)
        ui.tip(c, "خطوط خاکستری و نارنجی همان چیزهایی است که چشم موجود می‌بیند.")
        ui.rtl_label(inter, "روی نقشه کلیک کنید تا نقطهٔ حضور شما همان‌جا بیفتد؛ موجود جهت و فاصلهٔ آن را حس می‌کند.", style="Hint.TLabel").pack(fill=tk.X, padx=8, pady=(0, 4))

        sf2 = ttk.LabelFrame(body, text="صداهای خود موجود")
        sf2.pack(fill=tk.X, padx=8, pady=(4, 8))
        ui.rtl_label(sf2, "موجود می‌تواند سه صدای مختلف بسازد. این فهرست می‌گوید چه زمانی، چه صدایی. "
                          "در ابتدا تصادفی‌اند.", style="Hint.TLabel", wraplength=390).pack(fill=tk.X, padx=8, pady=2)
        self.sl_sound_tree = ttk.Treeview(sf2, columns=("sound", "ago"), show="headings", height=5)
        for col, head, width in (("sound", "صدا", 130), ("ago", "چند گام پیش", 120)):
            self.sl_sound_tree.heading(col, text=head)
            self.sl_sound_tree.column(col, width=width, anchor="center")
        self.sl_sound_tree.pack(fill=tk.X, padx=8, pady=4)
        parent.add(sf, text="یادگیرنده")

    # ---------------------------------------------------------------- actions
    def _sl_ready(self):
        eng = self.engines.get("single_learner")
        return eng is not None and getattr(eng, "single_mode", False)

    def gui_new_single_world(self):
        self.new_world("single_learner")

    def gui_sl_feed(self):
        if self._sl_ready():
            self.engines["single_learner"].sl_feed()
            self.status_message = "به او لذت دادید."
            self.update_stats()

    def gui_sl_punish(self):
        if self._sl_ready():
            self.engines["single_learner"].sl_punish()
            self.status_message = "به او درد دادید."
            self.update_stats()

    def gui_sl_pulse(self, kind):
        if self._sl_ready():
            self.engines["single_learner"].sl_pulse(kind)
            self.status_message = "الگوی صدا فرستاده شد."
            self.update_stats()

    def gui_sl_clear_presence(self):
        if self._sl_ready():
            self.engines["single_learner"].sl_clear_presence()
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
        self.status_message = "نقطهٔ حضور شما گذاشته شد."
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

        if env.terrain:
            for gy in range(cells_y):
                for gx in range(cells_x):
                    wx, wy = topo.normalize(ox + gx, oy + gy)
                    code = env.terrain[wy][wx]
                    if code:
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
                    c.create_oval(p[0] + cell * .35, p[1] + cell * .35, p[0] + cell * .65, p[1] + cell * .65, fill=ui.C_SEED, outline="")
            for pos in slw.plants:
                p = screen(pos)
                if p:
                    c.create_line(p[0] + cell / 2, p[1] + cell, p[0] + cell / 2, p[1] + cell * .2, fill=ui.C_PLANT, width=2)
            for threat in slw.threats:
                p = screen((threat["x"], threat["y"]))
                if p:
                    c.create_polygon(p[0] + cell / 2, p[1], p[0] + cell, p[1] + cell, p[0], p[1] + cell, fill=ui.C_PREDATOR, outline="black")
            if slw.presence is not None:
                p = screen(slw.presence)
                if p:
                    c.create_oval(p[0] - cell * .3, p[1] - cell * .3, p[0] + cell * 1.3, p[1] + cell * 1.3, outline=ui.C_PRESENCE, width=3)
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
                c.create_rectangle(p[0], p[1], p[0] + cell, p[1] + cell, fill=ui.C_ORGANISM, outline="black", width=2)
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
                c.create_oval(x0 + t["x"] * sx - 2, y0 + t["y"] * sy - 2, x0 + t["x"] * sx + 2, y0 + t["y"] * sy + 2, fill=ui.C_PREDATOR, outline="", tags=("minimap",))
            if slw.presence is not None:
                px, py = slw.presence
                c.create_oval(x0 + px * sx - 3, y0 + py * sy - 3, x0 + px * sx + 3, y0 + py * sy + 3, outline=ui.C_PRESENCE, width=2, tags=("minimap",))
        org = self.engine.sl_organism
        if org is not None:
            c.create_oval(x0 + org.x * sx - 3, y0 + org.y * sy - 3, x0 + org.x * sx + 3, y0 + org.y * sy + 3, fill=ui.C_ORGANISM, outline="black", tags=("minimap",))
        c.create_rectangle(x0 + (ox % env.width) * sx, y0 + (oy % env.height) * sy,
                           x0 + (ox % env.width + cells_x) * sx, y0 + (oy % env.height + cells_y) * sy,
                           outline="#e67e22", tags=("minimap",))

    # ------------------------------------------------------------------ stats
    def update_sl_panel(self):
        engine = self.engines.get("single_learner")
        if engine is None or not getattr(engine, "single_mode", False):
            return
        st = engine.single_learner_stats()
        feeling = st["feeling"]
        g = self.sl_grid
        g.set("energy", ui.num(st["energy"], 1), bar=st["energy"])
        g.set("age", ui.integer(st["age"]))
        g.set("life", ui.integer(st["life"]))
        g.set("feeling", ui.num(feeling, 3, signed=True))
        g.set("mood", "لذت" if feeling > 0.05 else ("درد" if feeling < -0.05 else "خنثی"),
              "Good.TLabel" if feeling > 0.05 else ("Bad.TLabel" if feeling < -0.05 else "Value.TLabel"))
        g.set("carry", str(st["carry"]) if st["carry"] else "هیچ‌چیز")
        g.set("learning", "روشن" if st["learning"] else "خاموش")
        lg = self.sl_lives
        lasts = st["last_lifespans"]
        lg.set("last", ui.integer(lasts[-1]) if lasts else "—")
        lg.set("mean10", ui.integer(sum(lasts) / len(lasts)) if lasts else "—")
        lg.set("best", ui.integer(st["longest"]))
        lg.set("done", ui.integer(st["lives_done"]))
        trend, _style = self.v2_trend([{"lifespan": r["lifespan"]} for r in engine.sl_lives]) if hasattr(self, "v2_trend") else ("", None)
        self.sl_status_line.config(text="روند عمر: " + trend)
        counters = st["counters"]
        cg = self.sl_counts
        for key, name in (("build", "build"), ("plant", "plant"), ("grown", "plant_grown"), ("threat", "threat_contact"), ("shelter", "enclosed_ticks")):
            cg.set(key, ui.integer(counters.get(name, 0)))
        tree = self.sl_sound_tree
        tree.delete(*tree.get_children())
        for entry in reversed(st["sounds"]):
            tree.insert("", tk.END, values=(SL_SOUND_NAMES.get(entry.get("kind"), "صدا"),
                                            ui.integer(max(0, engine.tick_count - int(entry.get("tick", 0))))))

    def update_sl_charts(self, force=False):
        engine = self.engines.get("single_learner")
        if engine is None or not getattr(engine, "single_mode", False):
            return
        lives = engine.sl_lives
        key = ("sl", len(lives), engine.sl_life)
        if key == self._chart_key and not force:
            return
        self._chart_key = key
        spans = [float(r["lifespan"]) for r in lives[-400:]]
        ui.draw_chart(self.chart1, "عمر هر زندگی", [
            ("عمر", "#2980b9", ui.downsample(spans), None),
            ("میانگین ۱۰ تای اخیر", "#c0392b", ui.downsample(ui.moving_average(spans)), None),
        ], "شمارهٔ زندگی (از چپ: قدیمی‌تر)", "عمر (گام)", family=self.font_family)
        rewards = [float(r.get("reward", 0.0)) for r in lives[-400:]]
        shifted = [x - min(rewards) for x in rewards] if rewards else []
        ui.draw_chart(self.chart2, "پاداش جمع‌شدهٔ هر زندگی", [
            ("پاداش (از کمترین)", "#27ae60", ui.downsample(shifted), None),
        ], "شمارهٔ زندگی", "پاداش نسبی", family=self.font_family)

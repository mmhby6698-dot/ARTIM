"""GUI for ARTIM v2 (the default organism): status, learning indicator, controls, charts.

Buttons only inject raw physics / feelings / symbols. No meaning is assigned.
All numbers are shown in their own labels (see ``ui_common``).
"""

import math
import tkinter as tk
from tkinter import ttk

from god_mode import ui_common as ui

V2_CELL_COLORS = {1: ui.C_FOOD, 2: ui.C_TOXIC, 5: ui.C_SEED, 6: ui.C_PLANT, 7: "#1abc9c"}
ORG_UI_COLORS = ("#3498db", "#e67e22", "#9b59b6")
ORG_MARKER_MIN_PX = 20.0   # alpha.13: organisms never shrink below this on screen
ORG_OUTLINE = "#111111"
ORG_SELECTED_RING = "#f1c40f"   # gold ring around the selected organism
LEVEL_NAMES = ("سطح ۰", "سطح ۱", "سطح ۲", "سطح ۳", "سطح ۴")
LEVEL_MEANING = (
    "فقط غذا و شما در جهان هستید؛ ساده‌ترین جهان.",
    "غذای سمی و شب و روز هم اضافه شده است.",
    "شکارچی‌ها آمده‌اند و باید از آن‌ها دور بماند.",
    "طوفان‌ها هم شروع می‌شوند.",
    "دانه‌ها را می‌شود کاشت و غذا ساخت؛ سخت‌ترین جهان.",
)
V2_LEGEND = (
    ("organism", ORG_UI_COLORS[0], "موجود ۱"),
    ("organism", ORG_UI_COLORS[1], "موجود ۲"),
    ("organism", ORG_UI_COLORS[2], "موجود ۳"),
    ("circle", ui.C_FOOD, "غذا"),
    ("circle", "#1abc9c", "غذای مشترک (با هم باز می‌شود)"),
    ("circle", ui.C_TOXIC, "غذای سمی"),
    ("triangle", ui.C_PREDATOR, "شکارچی"),
    ("dot", ui.C_SEED, "دانه"),
    ("square", ui.C_PLANT, "گیاه در حال رشد"),
    ("ring", ui.C_PRESENCE, "نقطهٔ حضور شما"),
    ("square", "#d9f0cf", "زمین حاصلخیز، جای رویش غذا"),
    ("square", "#f6dcd2", "زمین خشک و خطرناک"),
    ("square", ui.C_NIGHT, "زمینهٔ تیره یعنی شب"),
)


class V2Panel:
    # ------------------------------------------------------------- layout
    def _build_v2_tab(self, parent):
        sf = ui.ScrollFrame(parent)
        body = sf.body
        ui.rtl_label(body, "سه موجود روی یک زمین؛ ارتباط و با هم بودن شانس زنده ماندن را بیشتر می‌کند", style="Title.TLabel").pack(fill=tk.X, padx=8, pady=(8, 2))

        box = ttk.LabelFrame(body, text="وضعیت موجود")
        box.pack(fill=tk.X, padx=8, pady=4)
        g = self.v2_grid = ui.ValueGrid(box)
        g.add("energy", "انرژی", "مثل سوخت است. اگر صفر شود موجود می‌میرد.", bar=True, maximum=200)
        g.add("health", "سلامت", "از روی انرژی و نزدیکی شکارچی حدس زده می‌شود.")
        g.add("age", "سن این زندگی (گام)", "چند گام است که در این زندگی زنده مانده.")
        g.add("life", "شمارهٔ زندگی", "هر بار که می‌میرد زندگی تازه‌ای شروع می‌شود و یادگیری‌اش می‌ماند.")
        g.add("level", "سطح جهان", "سختی جهان؛ خودکار بالا و پایین می‌شود.")
        g.add("maxlevel", "بالاترین سطحی که رسیده", "بیشترین سختی که تا حالا از پسش برآمده.")
        g.add("memory", "رویدادهای به‌یادمانده", "چند لحظهٔ غافلگیرکننده یا مهم را به یاد دارد و گاهی مرورشان می‌کند.")
        g.add("neurons", "تعداد نورون‌ها", "نورون‌های حافظهٔ موجود (و داخل پرانتز، نورون‌های بخش پیش‌بینی جهان). "
              "وقتی یادگیری‌اش مدتی جلو نرود، خودش چند نورون تازه می‌گیرد؛ حداکثر ۱۲۸.")
        g.add("which", "موجود انتخاب‌شده", "وضعیت و ذخیره/بارگذاری مغز برای همین موجود است.")
        g.add("time", "روز یا شب", "شب‌ها دید موجود ضعیف‌تر است.")
        g.add("feeling", "احساس لحظه‌ای", "عدد مثبت یعنی لذت و منفی یعنی درد.")
        g.add("mood", "حال او", "خلاصهٔ احساس لحظه‌ای.")
        g.frame.pack(fill=tk.X, padx=6, pady=4)
        self.v2_level_hint = ui.rtl_label(box, "", style="Hint.TLabel")
        self.v2_level_hint.pack(fill=tk.X, padx=8, pady=(0, 4))

        # alpha.13: stats of all three organisms side by side
        allbox = ttk.LabelFrame(body, text="آمار هر سه موجود")
        allbox.pack(fill=tk.X, padx=8, pady=4)
        self.v2_all_rows = (
            ("energy", "انرژی"),
            ("age", "سن این زندگی (گام)"),
            ("life", "شمارهٔ زندگی"),
            ("deaths", "تعداد مرگ‌ها"),
            ("neurons", "نورون‌ها"),
            ("pred_err", "خطای پیش‌بینی"),
            ("eat", "غذای خورده‌شده"),
            ("emit", "نمادهای فرستاده‌شده"),
            ("eat_shared", "غذای مشترک خورده‌شده"),
            ("together_eat", "غذا خوردن کنار بقیه"),
            ("group_blocked_predator", "جلوگیری از شکارچی با کنار هم بودن"),
        )
        tbl = ttk.Frame(allbox)
        tbl.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(tbl, text="", width=22, anchor="e").grid(row=0, column=3, sticky="e")
        self.v2_all_headers = []
        for oi in range(3):
            h = tk.Label(tbl, text="موجود %d" % (oi + 1), fg="white", bg=ORG_UI_COLORS[oi],
                         font=(self.font_family, 10, "bold"), padx=4, pady=2)
            h.grid(row=0, column=2 - oi, sticky="ew", padx=1)
            self.v2_all_headers.append(h)
        self.v2_all_cells = {}
        for ri, (key, label) in enumerate(self.v2_all_rows, start=1):
            ui.rtl_label(tbl, label, style="Hint.TLabel", wraplength=170).grid(row=ri, column=3, sticky="e", padx=(4, 2), pady=1)
            for oi in range(3):
                lab = tk.Label(tbl, text="—", anchor="center", fg=ORG_UI_COLORS[oi],
                               font=(self.font_family, 10, "bold"))
                lab.grid(row=ri, column=2 - oi, sticky="ew", padx=1)
                self.v2_all_cells[(key, oi)] = lab
        tbl.columnconfigure(3, weight=2)
        for c in range(3):
            tbl.columnconfigure(c, weight=1)
        ui.rtl_label(allbox, "شمارنده‌ها از ابتدای این جهان یا از آخرین بارگذاری شمرده می‌شوند. "
                             "انتخابگر پایین فقط برای نمایش وضعیت بالا و ذخیره/بارگذاری مغز است.",
                     style="Hint.TLabel", wraplength=390).pack(fill=tk.X, padx=8, pady=(0, 4))

        learn = ttk.LabelFrame(body, text="چه چیزی یاد می‌گیرد؟")
        learn.pack(fill=tk.X, padx=8, pady=4)
        lg = self.v2_learn = ui.ValueGrid(learn)
        lg.add("pred", "پیش‌بینی جهان", "آیا حدس او دربارهٔ لحظهٔ بعد از یک حدس ساده بهتر است؟")
        lg.add("err", "خطای پیش‌بینی او", "هرچه کمتر، بهتر.")
        lg.add("base", "خطای حدس ساده", "حدس ساده یعنی «همه‌چیز همان‌طور می‌ماند».")
        lg.add("trend", "آموزش‌پذیری", "عمر زندگی‌های اخیر نسبت به قبل بهتر شده یا نه.")
        lg.add("curious", "کنجکاوی", "چقدر چیز غیرمنتظره دیده است.")
        lg.add("last", "عمر آخرین زندگی", "بر حسب گام.")
        lg.add("mean10", "میانگین عمر ۱۰ زندگی اخیر", "بر حسب گام.")
        lg.add("best", "طولانی‌ترین عمر", "بر حسب گام.")
        lg.frame.pack(fill=tk.X, padx=6, pady=4)
        self.v2_status_line = ui.rtl_label(learn, "", wraplength=390)
        self.v2_status_line.pack(fill=tk.X, padx=8, pady=(2, 6))
        self.v2_growth_line = ui.rtl_label(learn, "", style="Hint.TLabel", wraplength=390)
        self.v2_growth_line.pack(fill=tk.X, padx=8, pady=(0, 6))
        ui.tip(self.v2_growth_line, "هر بار که مغز رشد کرده: در کدام گام، از چند نورون به چند نورون، و چرا.")

        inter = ttk.LabelFrame(body, text="تعامل با موجود")
        inter.pack(fill=tk.X, padx=8, pady=4)
        row = ttk.Frame(inter)
        row.pack(fill=tk.X, padx=6, pady=3)
        b1 = ttk.Button(row, text="غذا و نوازش", command=self.gui_v2_feed)
        b2 = ttk.Button(row, text="تنبیه", command=self.gui_v2_punish)
        b1.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        b2.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        ui.tip(b1, "به او لذت و کمی انرژی می‌دهد. معنای از پیش ندارد؛ او خودش باید رابطه را یاد بگیرد.")
        ui.tip(b2, "به او کمی درد می‌دهد.")
        ui.rtl_label(inter, "نماد بفرستید (هشت صدای بی‌معنی):", style="Hint.TLabel").pack(fill=tk.X, padx=8)
        srow = ttk.Frame(inter)
        srow.pack(fill=tk.X, padx=6, pady=2)
        for k in reversed(range(8)):
            b = ttk.Button(srow, text=str(k), width=3, command=lambda k=k: self.gui_v2_symbol(k))
            b.pack(side=tk.RIGHT, expand=True, fill=tk.X)
            ui.tip(b, "نماد %d را برای موجود می‌فرستد؛ هنوز هیچ معنایی ندارد." % k)
        self.v2_presence_var = tk.BooleanVar(value=True)
        c = ttk.Checkbutton(inter, text="حضور من برای موجود دیده شود", variable=self.v2_presence_var,
                            command=self.gui_v2_toggle_presence)
        c.pack(anchor="e", padx=8, pady=2)
        ui.tip(c, "اگر خاموش باشد، نقطهٔ حضور شما برای موجود نامرئی می‌شود (برای آزمون نماد لازم است).")
        prow = ttk.Frame(inter)
        prow.pack(fill=tk.X, padx=6, pady=2)
        bp = ttk.Button(prow, text="حذف نقطهٔ حضور", command=self.gui_v2_clear_presence)
        bp.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        ui.rtl_label(inter, "روی نقشه کلیک کنید تا نقطهٔ حضور شما همان‌جا بیفتد.", style="Hint.TLabel").pack(fill=tk.X, padx=8)
        self.v2_memory_var = tk.BooleanVar(value=False)
        c = ttk.Checkbutton(inter, text="حافظهٔ رویدادهای مهم", variable=self.v2_memory_var,
                            command=self.gui_v2_toggle_memory)
        c.pack(anchor="e", padx=8, pady=2)
        ui.tip(c, "لحظه‌هایی که غافلگیرکننده بوده‌اند یا درد و لذت زیادی داشته‌اند نگه داشته می‌شوند و در موقعیت مشابه "
                  "دوباره مرور می‌شوند، فقط برای بهتر فهمیدن جهان، نه برای دستور دادن به رفتار.")
        brow = ttk.Frame(inter)
        brow.pack(fill=tk.X, padx=6, pady=3)
        self.v2_org_names = ("موجود ۱", "موجود ۲", "موجود ۳")
        self.v2_org_combo = ttk.Combobox(brow, state="readonly", values=self.v2_org_names, width=12, justify="right")
        self.v2_org_combo.set(self.v2_org_names[0])
        self.v2_org_combo.pack(side=tk.RIGHT)
        self.v2_org_combo.bind("<<ComboboxSelected>>", lambda _e: self.gui_v2_select_org())
        ui.rtl_label(brow, "موجود برای وضعیت و مغز:").pack(side=tk.RIGHT, padx=4)
        ui.tip(self.v2_org_combo, "وضعیت، ذخیره و بارگذاری مغز برای همین موجود است. نقشه هر سه را نشان می‌دهد.")
        bb = ttk.Button(brow, text="مغز تازه برای این موجود", command=self.gui_v2_fresh_brain)
        bb.pack(side=tk.LEFT, padx=2)
        ui.tip(bb, "مغز موجود انتخاب‌شده را از صفر می‌سازد. بقیهٔ موجودها دست نمی‌خورند.")
        lrow = ttk.Frame(inter)
        lrow.pack(fill=tk.X, padx=6, pady=3)
        bl = ttk.Button(lrow, text="تنظیم سطح", command=self.gui_v2_set_level)
        bl.pack(side=tk.LEFT)
        self.v2_level_combo = ttk.Combobox(lrow, state="readonly", values=LEVEL_NAMES, width=10, justify="right")
        self.v2_level_combo.set(LEVEL_NAMES[0])
        self.v2_level_combo.pack(side=tk.RIGHT)
        ui.tip(bl, "سطح جهان را دستی عوض می‌کند. جهان خودش هم بر اساس عملکرد موجود سطح را تغییر می‌دهد.")
        ui.rtl_label(lrow, "سطح:").pack(side=tk.RIGHT, padx=4)

        test = ttk.LabelFrame(body, text="آزمون نماد")
        test.pack(fill=tk.X, padx=8, pady=4)
        ui.rtl_label(test, "هر ۲۵۰ گام یک نماد می‌فرستیم. اگر نماد ۳ باشد، ۸ گام بعد غذا همان‌جایی ظاهر می‌شود که موجود بود؛ "
                           "اگر نماد ۵ باشد هیچ اتفاقی نمی‌افتد. نقطهٔ حضور شما نامرئی می‌شود تا فقط نماد راهنما باشد.",
                     style="Hint.TLabel", wraplength=390).pack(fill=tk.X, padx=8, pady=2)
        trow = ttk.Frame(test)
        trow.pack(fill=tk.X, padx=6, pady=2)
        self.v2_test_btn = ttk.Button(trow, text="اجرای آزمون نماد", command=self.gui_v2_toggle_test)
        self.v2_test_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)
        ui.tip(self.v2_test_btn, "آزمون را شروع یا متوقف می‌کند. برای دیدن نتیجه برنامه را با سرعت بالا اجرا کنید.")
        tg = self.v2_test_grid = ui.ValueGrid(test)
        tg.add("state", "وضعیت آزمون")
        tg.add("trials", "تعداد دورها")
        tg.add("rate_a", "رسیدن پس از نماد ۳ که پاداش دارد", "درصد دورهایی که موجود به جای غذا رسید.")
        tg.add("rate_b", "رسیدن پس از نماد ۵ که پاداش ندارد", "اگر این با نماد ۳ فرق کند، موجود نماد را فهمیده است.")
        tg.frame.pack(fill=tk.X, padx=6, pady=3)

        sym = ttk.LabelFrame(body, text="صداهای خود موجود")
        sym.pack(fill=tk.X, padx=8, pady=(4, 8))
        ui.rtl_label(sym, "موجود گاهی خودش یکی از هشت نماد را می‌فرستد. این فهرست می‌گوید چه زمانی و کدام نماد. "
                          "در ابتدا این صداها تصادفی‌اند و معنایی ندارند؛ اگر بعداً با اتفاق مشخصی هم‌زمان شدند، "
                          "یعنی شاید دارد چیزی را «می‌گوید».", style="Hint.TLabel", wraplength=390).pack(fill=tk.X, padx=8, pady=2)
        cols = ("sym", "who", "ago")
        self.v2_symbol_tree = ttk.Treeview(sym, columns=cols, show="headings", height=6)
        for col, head, width in (("sym", "نماد", 70), ("who", "فرستنده", 110), ("ago", "چند گام پیش", 110)):
            self.v2_symbol_tree.heading(col, text=head)
            self.v2_symbol_tree.column(col, width=width, anchor="center")
        self.v2_symbol_tree.pack(fill=tk.X, padx=8, pady=4)
        self.v2_path_label = ui.rtl_label(sym, "", style="Hint.TLabel", wraplength=390)
        self.v2_path_label.pack(fill=tk.X, padx=8, pady=(0, 6))
        parent.add(sf, text="موجود اصلی")
        self._v2_chart_key = None

    # ------------------------------------------------------------ actions
    def _v2(self):
        eng = self.engines.get("v2")
        return getattr(eng, "v2", None) if eng is not None else None

    def gui_new_v2_world(self):
        self.new_world("v2")

    def gui_v2_feed(self):
        if self._v2():
            self._v2().world.feed()
            self.status_message = "به او غذا و نوازش دادید."
            self.update_stats()

    def gui_v2_punish(self):
        if self._v2():
            self._v2().world.punish()
            self.status_message = "او را تنبیه کردید."
            self.update_stats()

    def gui_v2_symbol(self, k):
        if self._v2():
            self._v2().world.send_symbol(k)
            self.status_message = "نماد %d فرستاده شد." % k
            self.update_stats()

    def gui_grow_brain(self):
        r = self._v2()
        if r is None:
            return
        ev = r.grow_brain(reason="manual")
        if ev is None:
            self.status_message = "مغز به سقف اندازه رسیده است و بیشتر رشد نمی‌کند."
        else:
            self.status_message = "مغز رشد کرد: از %d به %d نورون. رفتار فعلی‌اش دست نخورد." % (ev["old_hidden"], ev["new_hidden"])
        self.update_stats()

    @staticmethod
    def v2_growth_text(events, limit=3):
        from core.v2_runner import GROWTH_REASONS_FA

        if not events:
            return "رشد مغز: هنوز رشدی نداشته است."
        parts = []
        for e in events[-limit:][::-1]:
            parts.append("گام %s: از %s به %s نورون (%s)" % (
                ui.integer(e.get("tick", 0)), ui.integer(e.get("old_hidden", 0)), ui.integer(e.get("new_hidden", 0)),
                GROWTH_REASONS_FA.get(e.get("reason"), e.get("reason", ""))))
        return "رشد مغز (%s بار):\n" % ui.integer(len(events)) + "\n".join(parts)

    def gui_v2_toggle_memory(self):
        r = self._v2()
        if r is not None:
            on = bool(self.v2_memory_var.get())
            r.set_episodic(on)
            self.status_message = "حافظهٔ رویدادها روشن شد." if on else "حافظهٔ رویدادها خاموش شد."
            self.update_stats()

    def gui_v2_select_org(self):
        r = self._v2()
        if r is None:
            return
        name = self.v2_org_combo.get() if hasattr(self, "v2_org_combo") else self.v2_org_names[0]
        idx = self.v2_org_names.index(name) if name in self.v2_org_names else 0
        r.select(idx)
        self.status_message = "موجود %d انتخاب شد." % (idx + 1)
        self.update_stats()
        self.update_canvas()

    def gui_v2_fresh_brain(self):
        """Replace the selected organism's brain with a fresh one."""
        r = self._v2()
        if r is not None:
            r.start_fresh_brain()
            self.status_message = "مغز تازه برای موجود %d ساخته شد." % (r.selected + 1)
            self.update_stats()

    @staticmethod
    def energy_text(energy, max_energy):
        """"x / max" as one left-to-right run, clamped to [0, max] and rounded down, so it can
        never read as more than the maximum (also on Windows, where Tk does not reorder RTL)."""
        top = max(1.0, float(max_energy))
        shown = int(math.floor(min(top, max(0.0, float(energy)))))
        return ui.LRM + "%d / %d" % (shown, int(round(top))) + ui.LRM, shown

    def gui_v2_set_level(self):
        if self._v2():
            name = self.v2_level_combo.get()
            level = LEVEL_NAMES.index(name) if name in LEVEL_NAMES else 0
            self._v2().set_level(level)
            self.status_message = "سطح جهان روی %d تنظیم شد." % level
            self.update_canvas()
            self.update_stats()

    def gui_v2_clear_presence(self):
        if self._v2():
            self._v2().world.clear_presence()
            self.update_canvas()

    def gui_v2_toggle_presence(self):
        if self._v2():
            self._v2().world.cfg["v2_presence_visible"] = bool(self.v2_presence_var.get())
            self.update_canvas()

    def gui_v2_toggle_test(self):
        r = self._v2()
        if r is None:
            return
        if getattr(self, "_v2_test", None) is not None:
            self._stop_v2_test()
            return
        from core.v2_symbol_test import SymbolGroundingTest

        self._v2_saved_presence = bool(r.world.cfg.get("v2_presence_visible", True))
        r.world.cfg["v2_presence_visible"] = False
        self.v2_presence_var.set(False)
        self._v2_test = SymbolGroundingTest(r.world, rewarded=3, decoy=5, period=250, delay=8)
        self.v2_test_btn.config(text="توقف آزمون نماد")
        self.status_message = "آزمون نماد شروع شد؛ برنامه را اجرا کنید."

    def _stop_v2_test(self):
        r = self._v2()
        self._v2_test_last = self._v2_test.summary() if self._v2_test is not None else None
        self._v2_test = None
        if r is not None:
            r.world.cfg["v2_presence_visible"] = getattr(self, "_v2_saved_presence", True)
            self.v2_presence_var.set(r.world.cfg["v2_presence_visible"])
        self.v2_test_btn.config(text="اجرای آزمون نماد")
        self.status_message = "آزمون نماد متوقف شد."

    def v2_advance(self, n):
        """Run ``n`` ticks (feeding the scripted test when it is on)."""
        eng = self.engines["v2"]
        test = getattr(self, "_v2_test", None)
        for _ in range(n):
            if test is not None:
                test.before_step(eng.v2.tick)
            eng.step()

    def v2_canvas_click(self, event):
        cam = self.camera
        w = self._v2().world
        x, y = cam.screen_to_world(event.x, event.y)
        w.set_presence(int(x), int(y))
        self.status_message = "نقطهٔ حضور شما در خانهٔ %d از %d گذاشته شد." % (w.presence[0] + 1, w.presence[1] + 1)
        self.update_canvas()
        self.update_stats()

    # ------------------------------------------------------------- render
    def _terrain(self, w):
        """Visual-only ground tint: fertile around food patches, a few dry/danger patches.

        It is derived from the patch positions with its own generator, so the
        simulation's random stream is untouched and nothing changes in physics.
        """
        import random as _random

        key = (id(w), w.size, tuple(map(tuple, w.patches)))
        if getattr(self, "_terrain_key", None) == key:
            return self._terrain_map
        n = w.size
        terr = bytearray(n * n)
        rng = _random.Random(12345 + n)
        fertile_r = max(3.0, n * 0.11)
        for px, py in w.patches:
            r = int(fertile_r) + 1
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= fertile_r * fertile_r:
                        terr[((py + dy) % n) * n + ((px + dx) % n)] = 1
        danger_r = max(3.0, n * 0.07)
        for _ in range(max(3, len(w.patches) // 2)):
            px, py = rng.randrange(n), rng.randrange(n)
            r = int(danger_r) + 1
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= danger_r * danger_r:
                        terr[((py + dy) % n) * n + ((px + dx) % n)] = 2
        self._terrain_key = key
        self._terrain_map = terr
        return terr

    def _item(self, key, kind, coords, **opts):
        """Create a canvas item once and afterwards only move/recolour it."""
        c = self.canvas
        pool = self._map_pool
        item = pool.get(key)
        if item is None:
            item = getattr(c, "create_" + kind)(*coords, **opts)
            pool[key] = item
        else:
            c.coords(item, *coords)
            if opts:
                c.itemconfigure(item, **opts)
        self._map_used.add(key)
        return item

    def _draw_v2_world(self):
        c = self.canvas
        w = self._v2().world
        n = w.size
        cam = self.camera
        if cam.n != n:
            cam.n = n
        vw, vh = c.winfo_width(), c.winfo_height()
        if vw <= 1:
            vw, vh = self.canvas_width, self.canvas_height
        cam.set_viewport(vw, vh)
        if cam.follow:
            cam.center_on(w.x, w.y)
        if not hasattr(self, "_map_pool"):
            self._map_pool = {}
            self._map_used = set()
        self._map_used = set()
        s = cam.scale
        night = w.is_night()
        if night:
            bg, fertile, danger, grid = "#1f2a36", "#243d33", "#3b2a2c", "#2b3846"
        else:
            bg, fertile, danger, grid = "#f6f4ea", "#d9f0cf", "#f6dcd2", "#e6e2d3"
        self._item(("bg",), "rectangle", (0, 0, vw, vh), fill=bg, outline="")

        terr = self._terrain(w)
        half_x, half_y = cam.visible_cells()
        base_x = int(math.floor(cam.cx))
        base_y = int(math.floor(cam.cy))
        rx = int(math.ceil(half_x)) + 1
        ry = int(math.ceil(half_y)) + 1
        rx = min(rx, n // 2 + 1)
        ry = min(ry, n // 2 + 1)
        cells = w.cells
        show_grid = s >= 9
        outline = grid if show_grid else ""
        seen = set()
        for oy in range(-ry, ry + 1):
            wy = (base_y + oy) % n
            for ox in range(-rx, rx + 1):
                wx = (base_x + ox) % n
                if (wx, wy) in seen:
                    continue
                seen.add((wx, wy))
                x0, y0 = cam.world_to_screen(wx, wy)
                x1, y1 = x0 + s, y0 + s
                if x1 < 0 or y1 < 0 or x0 > vw or y0 > vh:
                    continue
                t = terr[wy * n + wx]
                if t or show_grid:
                    self._item(("g", wx, wy), "rectangle", (x0, y0, x1, y1),
                               fill=(fertile if t == 1 else danger if t == 2 else bg), outline=outline)
        # objects
        pad = s * 0.12
        for wy in range(n):
            row = wy * n
            for wx in range(n):
                v = cells[row + wx]
                if not v:
                    continue
                x0, y0 = cam.world_to_screen(wx, wy)
                if x0 + s < 0 or y0 + s < 0 or x0 > vw or y0 > vh:
                    continue
                col = V2_CELL_COLORS.get(v, "#555")
                if v in (1, 2, 7):  # food / toxic / shared: circle
                    self._item(("o", wx, wy), "oval", (x0 + pad, y0 + pad, x0 + s - pad, y0 + s - pad),
                               fill=col, outline="#1b1b1b" if s >= 8 else col)
                elif v == 5:  # seed: small dot
                    m = s * 0.3
                    self._item(("o", wx, wy), "oval", (x0 + m, y0 + m, x0 + s - m, y0 + s - m), fill=col, outline="")
                else:  # plant (and any unknown item): square
                    self._item(("o", wx, wy), "rectangle", (x0 + pad / 2, y0 + pad / 2, x0 + s - pad / 2, y0 + s - pad / 2),
                               fill=col, outline="#1b1b1b" if s >= 8 else col)
        for i, p in enumerate(w.predators):
            x0, y0 = cam.world_to_screen(p[0], p[1])
            self._item(("p", i), "polygon", (x0 + s / 2, y0 + pad, x0 + s - pad, y0 + s - pad, x0 + pad, y0 + s - pad),
                       fill=ui.C_PREDATOR, outline="black")
        if w.presence:
            x0, y0 = cam.world_to_screen(w.presence[0], w.presence[1])
            visible = bool(w.cfg.get("v2_presence_visible", True))
            m = s * 0.35
            self._item(("presence",), "oval", (x0 - m, y0 - m, x0 + s + m, y0 + s + m),
                       outline=ui.C_PRESENCE, width=3, dash="" if visible else (3, 3))
        # organisms + eye rays of the selected one
        orgs = getattr(w, "orgs", None) or []
        sel = getattr(w, "selected", 0)
        if orgs:
            sel_org = orgs[sel]
            mx, my = cam.world_to_screen(sel_org.x + 0.5, sel_org.y + 0.5)
            for i, (ang, dist, kind) in enumerate(list(sel_org.last_rays or [])):
                self._item(("ray", i), "line", (mx, my, mx + math.cos(ang) * dist * s, my + math.sin(ang) * dist * s),
                           fill="#9aa5ad" if kind is None else "#f39c12", dash=(2, 2))
        # alpha.13: organisms are drawn big enough to see at every zoom (at least
        # ORG_MARKER_MIN_PX across), in their own colour with a dark outline and
        # their number, and lifted above everything else at the end.
        top_items = []
        for oi, org in enumerate(orgs):
            if not org.alive:
                continue
            col = ORG_UI_COLORS[oi % len(ORG_UI_COLORS)]
            mx, my = cam.world_to_screen(org.x + 0.5, org.y + 0.5)
            m = max(s * 1.15, ORG_MARKER_MIN_PX)
            h = m / 2.0
            ow = 3 if oi == sel else 2
            if oi == sel:  # gold ring marks the selected organism
                self._item(("orghalo", oi), "oval", (mx - h - 4, my - h - 4, mx + h + 4, my + h + 4),
                           fill="", outline=ORG_SELECTED_RING, width=3)
                top_items.append(("orghalo", oi))
            self._item(("org", oi), "oval", (mx - h, my - h, mx + h, my + h),
                       fill=col, outline=ORG_OUTLINE, width=ow)
            # facing arrow just outside the marker
            ang = org.facing * math.pi / 2.0 - math.pi / 2.0
            self._item(("arrow", oi), "line",
                       (mx + math.cos(ang) * (h + 1), my + math.sin(ang) * (h + 1),
                        mx + math.cos(ang) * (h + max(7.0, s * 0.7)), my + math.sin(ang) * (h + max(7.0, s * 0.7))),
                       fill=ORG_OUTLINE, width=3, arrow=tk.LAST, arrowshape=(9, 11, 4))
            fsize = max(8, int(m * 0.5))
            self._item(("orgnum", oi), "text", (mx, my), text=str(oi + 1), fill="white",
                       font=(self.font_family, fsize, "bold"))
            top_items.extend([("org", oi), ("arrow", oi), ("orgnum", oi)])
        if orgs:
            mx, my = cam.world_to_screen(orgs[sel].x + 0.5, orgs[sel].y + 0.5)
            recent = [e for e in w.symbol_log[-5:] if e["who"] == "organism" and w.tick - e["tick"] <= 3]
            for i, e in enumerate(recent):
                self._item(("sym", i), "text", (mx, my - s * 1.2 - i * 10),
                           text="%s:%s" % (e.get("org", "?"), e["symbol"]),
                           fill=ui.C_PREDATOR, font=(self.font_family, 11, "bold"))
        if w.storm():
            self._item(("storm",), "rectangle", (0, 0, vw, 6), fill="#5d6d7e", outline="")
        for key in top_items:
            item = self._map_pool.get(key)
            if item is not None:
                c.tag_raise(item)
        # drop items that are no longer visible
        for key in list(self._map_pool):
            if key not in self._map_used:
                c.delete(self._map_pool.pop(key))
        if hasattr(self, "lbl_zoom"):
            self.lbl_zoom.config(text=ui.LRM + "%d%%" % cam.percent() + ui.LRM)
            if self.follow_var.get() != cam.follow:
                self.follow_var.set(cam.follow)

    # -------------------------------------------------------------- stats
    @staticmethod
    def v2_learning_assessment(st, ticks, lives):
        """(headline key, status sentence) in plain Persian; pure function for tests."""
        pred, base = st["pred_err"], st["base_err"]
        ratio = pred / base if base > 1e-9 else None
        if ratio is None or ticks < 3000 or (ratio > 1.05 and ticks < 200000):
            return ("early", "هنوز در حال یادگیری اول کار است. پیش‌بینی‌اش هنوز از حدس ساده بدتر است و این در شروع کاملاً طبیعی است؛ "
                             "بگذارید مدتی اجرا شود.")
        if ratio <= 0.95:
            return ("better", "پیش‌بینی‌اش از حدس ساده بهتر شده است؛ یعنی دارد جهان را می‌فهمد.")
        if ratio > 1.05:
            return ("worse", "پیش‌بینی‌اش هنوز از حدس ساده بدتر است؛ اگر مدت زیادی گذشته، شاید جهان برایش سخت است.")
        return ("equal", "پیش‌بینی‌اش تقریباً هم‌سطح حدس ساده است؛ هنوز چیز تازه‌ای نفهمیده یا تازه دارد می‌فهمد.")

    @staticmethod
    def v2_trend(lives):
        spans = [r["lifespan"] for r in lives]
        if len(spans) < 12:
            return "هنوز دادهٔ کافی نیست", None
        recent = sum(spans[-10:]) / 10.0
        before = sum(spans[-20:-10]) / max(1, len(spans[-20:-10])) if len(spans) >= 20 else sum(spans[:-10]) / max(1, len(spans[:-10]))
        if recent > before * 1.15:
            return "رو به بهبود", "Good.TLabel"
        if recent < before * 0.85:
            return "رو به بدتر شدن", "Bad.TLabel"
        return "تقریباً ثابت", "Warn.TLabel"

    def _update_all_org_stats(self, r):
        if not hasattr(self, "v2_all_cells"):
            return
        rows = r.org_stats_table() if hasattr(r, "org_stats_table") else []
        for oi in range(3):
            if oi >= len(rows):
                for key, _ in self.v2_all_rows:
                    self.v2_all_cells[(key, oi)].config(text="—")
                continue
            d = rows[oi]
            vals = {
                "energy": ui.num(d["energy"], 1) + ("" if d["alive"] else " (مرده)"),
                "age": ui.integer(d["age"]),
                "life": ui.integer(d["life"]),
                "deaths": ui.integer(d["deaths"]),
                "neurons": ui.integer(d["neurons"]),
                "pred_err": ui.num(d["pred_err"], 4),
                "eat": ui.integer(d["eat"]),
                "emit": ui.integer(d["emit"]),
                "eat_shared": ui.integer(d["eat_shared"]),
                "together_eat": ui.integer(d["together_eat"]),
                "group_blocked_predator": ui.integer(d["group_blocked_predator"]),
            }
            for key, _ in self.v2_all_rows:
                self.v2_all_cells[(key, oi)].config(text=ui.LRM + str(vals[key]) + ui.LRM)
            self.v2_all_headers[oi].config(
                text=("▶ " if oi == int(getattr(r, "selected", 0)) else "") + "موجود %d" % (oi + 1))

    def update_v2_panel(self):
        r = self._v2()
        if r is None:
            return
        st = r.stats()
        w = r.world
        g = self.v2_grid
        max_e = float(w.cfg.get("v2_max_energy", 200.0))
        frac = st["energy"] / max_e
        near = any(abs(p[0] - w.x) + abs(p[1] - w.y) <= int(w.cfg.get("v2_predator_radius", 5)) for p in w.predators)
        text, shown = self.energy_text(st["energy"], max_e)
        if g.values["energy"]["bar"] is not None:
            g.values["energy"]["bar"]["maximum"] = max_e
        g.set("energy", text, bar=shown)
        if near:
            g.set("health", "در خطر: شکارچی نزدیک است", "Bad.TLabel")
        elif frac > 0.5:
            g.set("health", "خوب", "Good.TLabel")
        elif frac > 0.2:
            g.set("health", "متوسط", "Warn.TLabel")
        else:
            g.set("health", "ضعیف", "Bad.TLabel")
        g.set("age", ui.integer(st["age"]))
        g.set("life", ui.integer(st["life"]))
        g.set("level", LEVEL_NAMES[st["level"]])
        g.set("maxlevel", LEVEL_NAMES[st["max_level"]])
        g.set("neurons", "%s (پیش‌بینی: %s)%s" % (ui.integer(st["hidden"]), ui.integer(st["wm_hidden"]),
                                                  "، به سقف رسیده" if not r.can_grow() else ""))
        sel_i = int(st.get("selected", 0))
        g.set("which", "موجود %d" % (sel_i + 1))
        if hasattr(self, "v2_org_combo"):
            want = self.v2_org_names[sel_i] if sel_i < len(self.v2_org_names) else self.v2_org_names[0]
            if self.v2_org_combo.get() != want:
                self.v2_org_combo.set(want)
        self.v2_growth_line.config(text=self.v2_growth_text(r.growth_events))
        self._update_all_org_stats(r)
        g.set("memory", ui.integer(st["episodic"]) if st["episodic_on"] else "خاموش")
        if bool(self.v2_memory_var.get()) != st["episodic_on"]:
            self.v2_memory_var.set(st["episodic_on"])
        self.v2_level_hint.config(text="معنی این سطح: " + LEVEL_MEANING[st["level"]])
        g.set("time", ("شب" if w.is_night() else "روز") + (" و طوفان" if w.storm() else ""))
        g.set("feeling", ui.num(st["feeling"], 3, signed=True))
        feeling = st["feeling"]
        g.set("mood", "لذت" if feeling > 0.05 else ("درد" if feeling < -0.05 else "خنثی"),
              "Good.TLabel" if feeling > 0.05 else ("Bad.TLabel" if feeling < -0.05 else "Value.TLabel"))
        lg = self.v2_learn
        key, sentence = self.v2_learning_assessment(st, r.tick, len(r.lives))
        words = {"early": ("هنوز در آغاز راه", "Warn.TLabel"), "better": ("بهتر از حدس ساده", "Good.TLabel"),
                 "worse": ("بدتر از حدس ساده", "Bad.TLabel"), "equal": ("برابر با حدس ساده", "Warn.TLabel")}
        lg.set("pred", *words[key])
        lg.set("err", ui.num(st["pred_err"], 4))
        lg.set("base", ui.num(st["base_err"], 4))
        trend, style = self.v2_trend(r.lives)
        lg.set("trend", trend, style or "Value.TLabel")
        lg.set("curious", ui.num(st["curiosity"], 4))
        lasts = st["last_lifespans"]
        lg.set("last", ui.integer(lasts[-1]) if lasts else "—")
        lg.set("mean10", ui.integer(sum(lasts) / len(lasts)) if lasts else "—")
        lg.set("best", ui.integer(st["longest"]))
        self.v2_status_line.config(text=sentence)
        # scripted symbol test
        tg = self.v2_test_grid
        test = getattr(self, "_v2_test", None)
        summ = test.summary() if test is not None else getattr(self, "_v2_test_last", None)
        tg.set("state", "در حال اجرا" if test is not None else ("متوقف‌شده" if summ else "اجرا نشده"))
        if summ:
            ra, rb = summ[str(summ["rewarded"])], summ[str(summ["decoy"])]
            tg.set("trials", ui.integer(ra["n"] + rb["n"]))
            tg.set("rate_a", ui.num(100 * ra["rate"], 0) + "٪" if ra["n"] else "—")
            tg.set("rate_b", ui.num(100 * rb["rate"], 0) + "٪" if rb["n"] else "—")
        else:
            for k in ("trials", "rate_a", "rate_b"):
                tg.set(k, "—")
        # own symbols
        tree = self.v2_symbol_tree
        tree.delete(*tree.get_children())
        for e in reversed(w.symbol_log[-14:]):
            if e["who"] == "human":
                who = "شما"
            else:
                who = "موجود %d" % (int(e.get("org", 0)) + 1)
            tree.insert("", tk.END, values=(ui.LRM + str(e["symbol"]), who, ui.integer(max(0, w.tick - e["tick"]))))
        from core import brain_io

        self.v2_path_label.config(text="پوشهٔ ذخیرهٔ مغزها: " + ui.LRM + brain_io.default_brain_dir(create=False) + ui.LRM)

    # ------------------------------------------------------------- charts
    def update_v2_charts(self, force=False):
        r = self._v2()
        if r is None:
            return
        key = ("v2", len(r.lives), r.life)
        if key == self._chart_key and not force:
            return
        self._chart_key = key
        lives = r.lives[-400:]
        spans = [float(x["lifespan"]) for x in lives]
        ui.draw_chart(self.chart1, "عمر هر زندگی", [
            ("عمر", "#2980b9", ui.downsample(spans), None),
            ("میانگین ۱۰ تای اخیر", "#c0392b", ui.downsample(ui.moving_average(spans)), None),
        ], "شمارهٔ زندگی (از چپ: قدیمی‌تر)", "عمر (گام)", family=self.font_family)
        pred = [float(x.get("pred_err", 0.0)) for x in lives]
        base = [float(x.get("base_err", 0.0)) for x in lives]
        top = max(pred + base + [1e-6])
        ui.draw_chart(self.chart2, "یادگیری در طول زمان: خطای پیش‌بینی", [
            ("موجود", "#27ae60", ui.downsample(pred), None),
            ("حدس ساده", "#7f8c8d", ui.downsample(base), (4, 3)),
        ], "شمارهٔ زندگی", "خطا؛ کمتر یعنی بهتر", y_max=ui.nice_max(top), family=self.font_family)

import logging
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

from core.version import __version__
from evaluation.benchmark import evaluate_architecture
from god_mode.controller import GodController
from god_mode.sl_panel import SingleLearnerPanel
from god_mode.v2_panel import V2Panel
from multiverse.manager import MultiverseManager
from security.sandbox import SecuritySandbox


def wrapped_ring_centers(cx, cy, radius, width, height, wraps):
    """Centres to draw a ring of ``radius`` cells at (cx, cy) on a torus.

    On a torus a ring that crosses an edge re-appears on the opposite side, so
    extra copies shifted by +-width / +-height are returned (the canvas clips
    whatever falls outside). Bounded worlds return only the original centre.
    """
    centres = [(cx, cy)]
    if not wraps:
        return centres
    xs = [0]
    ys = [0]
    if cx - radius < 0:
        xs.append(width)
    if cx + radius > width:
        xs.append(-width)
    if cy - radius < 0:
        ys.append(height)
    if cy + radius > height:
        ys.append(-height)
    for ox in xs:
        for oy in ys:
            if ox or oy:
                centres.append((cx + ox, cy + oy))
    return centres

LOGGER = logging.getLogger(__name__)
MAX_CONSECUTIVE_LOOP_ERRORS = 5

_ARCH_COLORS = {
    "graph": "#2f5fd0",
    "rule_table": "#8e44ad",
    "state_machine": "#1f8a70",
    "reflex": "#b8860b",
    "composite": "#c0392b",
}


class BazoShoGUI(SingleLearnerPanel, V2Panel):
    def __init__(self, root):
        self.root = root
        self.root.title("باز شو (BazoSho) — آزمایشگاه تکامل شناختی نسخه %s" % __version__)
        self.root.geometry("1180x760")

        self.multiverse = MultiverseManager()
        self.engine = self.multiverse.active_engine
        self.god = GodController(self.engine)
        self.world_ids = []

        self.is_running = False
        try:
            self.tick_delay = int(self.engine.config.get("tick_interval_ms", 200))
        except (TypeError, ValueError):
            self.tick_delay = 200
        self.selected_org_id = None
        self.status_message = ""
        self.loop_errors = 0
        self.show_terrain = tk.BooleanVar(value=True)
        self.show_hazards = tk.BooleanVar(value=True)
        self.show_resource_kinds = tk.BooleanVar(value=True)

        self._setup_ui()
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()

    # ------------------------------------------------------------------ layout
    def _setup_ui(self):
        ctrl_frame = ttk.LabelFrame(self.root, text="کنترل‌های اصلی و خالق (God Mode)")
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        ttk.Button(ctrl_frame, text="اجرا (Start)", command=self.start_simulation).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="توقف (Pause)", command=self.pause_simulation).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="قدم‌به‌قدم (Step)", command=self.step_simulation).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="افزودن منبع", command=self.gui_add_resource).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="افزودن موجود", command=self.gui_spawn_organism).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="تنظیم قوانین", command=self.gui_laws_window).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="ذخیره جهان", command=self.gui_save).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="بارگذاری جهان", command=self.gui_load).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        ttk.Checkbutton(ctrl_frame, text="زمین", variable=self.show_terrain, command=self.update_canvas).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(ctrl_frame, text="خطر", variable=self.show_hazards, command=self.update_canvas).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(ctrl_frame, text="انواع غذا", variable=self.show_resource_kinds, command=self.update_canvas).pack(side=tk.LEFT, padx=2)

        body_frame = ttk.Frame(self.root)
        body_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        canvas_frame = ttk.LabelFrame(body_frame, text="نمایش جهان شبیه‌سازی")
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas_width = 660
        self.canvas_height = 580
        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        sidebar = ttk.Notebook(body_frame, width=380)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)

        tab_stats = ttk.Frame(sidebar)
        sidebar.add(tab_stats, text="وضعیت و موجودات")

        self.lbl_stats = ttk.Label(tab_stats, text="وضعیت در حال بارگذاری...", font=("Arial", 10), justify=tk.LEFT)
        self.lbl_stats.pack(anchor=tk.W, padx=10, pady=10)

        list_frame = ttk.LabelFrame(tab_stats, text="فهرست موجودات فعال")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.org_listbox = tk.Listbox(list_frame, height=15)
        self.org_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.org_listbox.bind("<<ListboxSelect>>", self.on_org_select)

        org_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.org_listbox.yview)
        org_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.org_listbox.configure(yscrollcommand=org_scroll.set)

        tab_org = ttk.Frame(sidebar)
        sidebar.add(tab_org, text="جزئیات شناخت")
        self.lbl_org_details = ttk.Label(tab_org, text="موجودی را انتخاب کنید.", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_org_details.pack(anchor=tk.W, padx=10, pady=10)

        # v0.2: architecture laboratory
        tab_arch = ttk.Frame(sidebar)
        sidebar.add(tab_arch, text="آزمایشگاه معماری")

        ttk.Label(tab_arch, text="نوع معماری شناختی:").pack(anchor=tk.W, padx=10, pady=(10, 2))
        self.arch_types = self.god.architecture_types()
        self.arch_combo = ttk.Combobox(tab_arch, state="readonly", values=self.arch_types)
        if self.arch_types:
            self.arch_combo.set("graph" if "graph" in self.arch_types else self.arch_types[0])
        self.arch_combo.pack(fill=tk.X, padx=10)

        ttk.Button(tab_arch, text="افزودن موجود با این معماری", command=self.gui_spawn_with_arch).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="جایگزینی معماری موجود انتخاب‌شده", command=self.gui_replace_architecture).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="ذخیره معماری موجود انتخاب‌شده", command=self.gui_save_architecture).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="بارگذاری معماری از کتابخانه", command=self.gui_load_architecture).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="بازگردانی نسخه قبلی معماری", command=self.gui_revert_architecture).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="مقایسه معماری‌ها (آزمایشگاه)", command=self.gui_compare_architectures).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="فهرست معماری‌های ذخیره‌شده", command=self.gui_list_architectures).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="سنجش شناختی (۰.۸)", command=self.gui_evaluate_architecture).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="تغییر سازوکار پایه با آزمایش (۰.۷)", command=self.gui_metacognitive_replacement).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="جهش ساختاری با آزمایش (۰.۷)", command=self.gui_metacognitive_variant).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="تاریخچه فراشناخت", command=self.gui_metacognition_history).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="بازگشت کامل آخرین تغییر", command=self.gui_metacognition_rollback).pack(fill=tk.X, padx=10, pady=4)
        ttk.Button(tab_arch, text="آزمون ایزوله امنیت", command=self.gui_security_probe).pack(fill=tk.X, padx=10, pady=4)

        self.lbl_arch_hint = ttk.Label(
            tab_arch,
            text="هر موجود می‌تواند معماری مستقل داشته باشد؛ نمونه‌ها: graph، rule_table، state_machine، reflex.",
            font=("Arial", 8),
            justify=tk.LEFT,
            wraplength=350,
        )
        self.lbl_arch_hint.pack(anchor=tk.W, padx=10, pady=10)

        # v0.3: species and genealogy
        tab_species = ttk.Frame(sidebar)
        sidebar.add(tab_species, text="گونه‌ها و شجره")

        self.lbl_diversity = ttk.Label(tab_species, text="تنوع گونه‌ها: —", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_diversity.pack(anchor=tk.W, padx=10, pady=(10, 4))

        self.species_listbox = tk.Listbox(tab_species, height=11)
        self.species_listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        self.species_signatures = []

        ttk.Button(tab_species, text="به‌روزرسانی فهرست گونه‌ها", command=self.gui_refresh_species).pack(fill=tk.X, padx=10, pady=3)
        ttk.Button(tab_species, text="بازیابی گونه انتخاب‌شده", command=self.gui_restore_species).pack(fill=tk.X, padx=10, pady=3)
        ttk.Button(tab_species, text="نمایش شجره موجود انتخاب‌شده", command=self.gui_show_genealogy).pack(fill=tk.X, padx=10, pady=3)
        ttk.Button(tab_species, text="نمایش تغییرات هر نسل", command=self.gui_generation_changes).pack(fill=tk.X, padx=10, pady=3)

        # v0.10: champion species, rebirth, colours
        tab_champion = ttk.Frame(sidebar)
        sidebar.add(tab_champion, text="گونهٔ برتر")
        self.lbl_champion = ttk.Label(tab_champion, text="", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_champion.pack(anchor=tk.W, padx=10, pady=(10, 4))
        ttk.Button(tab_champion, text="ذخیرهٔ گونهٔ برتر", command=self.gui_save_champion).pack(fill=tk.X, padx=10, pady=3)
        ttk.Label(tab_champion, text="گونه‌های برتر ذخیره‌شده:").pack(anchor=tk.W, padx=10, pady=(8, 2))
        self.champion_listbox = tk.Listbox(tab_champion, height=8)
        self.champion_listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        self.saved_champions = []
        ttk.Button(tab_champion, text="انتخاب به‌عنوان بذر نسل بعد", command=self.gui_select_champion_seed).pack(fill=tk.X, padx=10, pady=3)
        ttk.Button(tab_champion, text="شروع نسل جدید از گونهٔ برتر", command=self.gui_rebirth).pack(fill=tk.X, padx=10, pady=3)
        ttk.Button(tab_champion, text="به‌روزرسانی فهرست", command=self.gui_refresh_champions).pack(fill=tk.X, padx=10, pady=3)
        self.gui_refresh_champions()

        # v0.11: open-ended evolution (single founder, no goal)
        tab_open = ttk.Frame(sidebar)
        sidebar.add(tab_open, text="تکامل آزاد")
        ttk.Button(tab_open, text="شروع جهان تازهٔ تکامل آزاد", command=self.gui_new_open_world).pack(fill=tk.X, padx=10, pady=(10, 3))
        self.lbl_open = ttk.Label(tab_open, text="", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_open.pack(anchor=tk.W, padx=10, pady=4)
        ttk.Label(tab_open, text="نمودار هر دوره: آبی = بیشترین عمر، نارنجی = اندازهٔ مغز (اتصال‌ها)", font=("Arial", 8)).pack(anchor=tk.W, padx=10)
        self.open_chart = tk.Canvas(tab_open, width=350, height=190, bg="white", highlightthickness=1, highlightbackground="#bbbbbb")
        self.open_chart.pack(padx=10, pady=4)
        self.lbl_open_tree = ttk.Label(tab_open, text="", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_open_tree.pack(anchor=tk.W, padx=10, pady=4)
        ttk.Button(tab_open, text="خروجی CSV آمار دوره‌ها", command=self.gui_export_open_csv).pack(fill=tk.X, padx=10, pady=3)
        self._open_chart_key = None

        # v0.17: single learner (one organism, pain/pleasure, eye, world objects)
        self._build_sl_tab(sidebar)
        # v2.0: ARTIM v2
        self._build_v2_tab(sidebar)

        # v0.12: human ↔ organism communication channel (physics only)
        tab_comm = ttk.Frame(sidebar)
        sidebar.add(tab_comm, text="ارتباط")
        ttk.Label(
            tab_comm,
            text="پالس عددی به جهان بفرستید و سیگنال‌های موجودات را ببینید.\n"
                 "هیچ پاداشی برای ارتباط وجود ندارد — فقط فیزیک.",
            font=("Arial", 8), justify=tk.LEFT, wraplength=350,
        ).pack(anchor=tk.W, padx=10, pady=(10, 4))
        row = ttk.Frame(tab_comm)
        row.pack(fill=tk.X, padx=10, pady=2)
        ttk.Label(row, text="مقدار پالس (−۱ تا ۱):").pack(side=tk.LEFT)
        self.comm_value = tk.StringVar(value="1.0")
        ttk.Entry(row, textvariable=self.comm_value, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(tab_comm, text="ارسال پالس سراسری (همه می‌شنوند)", command=self.gui_send_broadcast).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_comm, text="ارسال پالس نزدیک موجود انتخاب‌شده", command=self.gui_send_near_selected).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_comm, text="انتخاب موجود با کلیک بعدی روی نقشه", command=self.gui_arm_select_organism).pack(fill=tk.X, padx=10, pady=2)
        self.lbl_comm_focus = ttk.Label(tab_comm, text="موجود متمرکز: —", font=("Arial", 9), justify=tk.LEFT, wraplength=350)
        self.lbl_comm_focus.pack(anchor=tk.W, padx=10, pady=4)
        ttk.Label(tab_comm, text="سیگنال‌های اخیر (موجود / انسان):").pack(anchor=tk.W, padx=10, pady=(6, 2))
        self.comm_log = tk.Listbox(tab_comm, height=10)
        self.comm_log.pack(fill=tk.BOTH, expand=True, padx=10, pady=2)
        ttk.Button(tab_comm, text="به‌روزرسانی فهرست سیگنال‌ها", command=self.gui_refresh_comm_log).pack(fill=tk.X, padx=10, pady=3)
        self._select_on_click = False

        # v0.8: independent parallel worlds
        tab_worlds = ttk.Frame(sidebar)
        sidebar.add(tab_worlds, text="جهان‌های موازی")

        ttk.Label(tab_worlds, text="جهان‌ها (هر جهان مستقل است):").pack(anchor=tk.W, padx=10, pady=(10, 2))
        self.world_listbox = tk.Listbox(tab_worlds, height=10)
        self.world_listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        self.world_listbox.bind("<<ListboxSelect>>", self.on_world_select)

        self.lbl_world_hint = ttk.Label(
            tab_worlds,
            text="هر جهان قوانین، زمان و تاریخچه مستقل دارد؛ انتقال فقط پس از بررسی سازگاری انجام می‌شود.",
            font=("Arial", 8),
            justify=tk.LEFT,
            wraplength=350,
        )
        self.lbl_world_hint.pack(anchor=tk.W, padx=10, pady=4)

        ttk.Button(tab_worlds, text="فعال‌سازی جهان انتخاب‌شده", command=self.gui_activate_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="ایجاد جهان تازه", command=self.gui_create_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="یک گام برای جهان انتخاب‌شده", command=self.gui_step_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="توقف/ادامه جهان انتخاب‌شده", command=self.gui_toggle_world_pause).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="تنظیم سرعت زمانی", command=self.gui_set_world_speed).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="شاخه‌سازی از جهان انتخاب‌شده", command=self.gui_branch_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="ذخیره جهان انتخاب‌شده", command=self.gui_save_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="بارگذاری جهان از فایل", command=self.gui_load_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="مقایسه انتخاب‌شده با جهان فعال", command=self.gui_compare_worlds).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="انتقال موجود انتخاب‌شده به جهان انتخاب‌شده", command=self.gui_transfer_world).pack(fill=tk.X, padx=10, pady=2)
        ttk.Button(tab_worlds, text="یک گام برای همه جهان‌ها", command=self.gui_step_all_worlds).pack(fill=tk.X, padx=10, pady=2)

    # ------------------------------------------------------------------ loop
    def start_simulation(self):
        if not self.is_running:
            self.is_running = True
            self.loop_simulation()

    def pause_simulation(self):
        self.is_running = False

    def step_simulation(self):
        self.multiverse.step_world(self.multiverse.active_id, 1)
        self.update_canvas()
        self.update_stats()

    def loop_simulation(self):
        """One scheduled tick. An exception never kills the loop silently.

        The error is logged and shown in the stats panel. The loop keeps running
        (the next tick may well succeed); after ``MAX_CONSECUTIVE_LOOP_ERRORS``
        failures in a row it pauses cleanly instead of spamming the same error.
        """
        if not self.is_running:
            return
        try:
            self.multiverse.advance_world(self.multiverse.active_id)
            self.update_canvas()
            self.loop_errors = 0
            self.status_message = ""
            self.update_stats()
        except Exception as exc:  # noqa: BLE001 - keep the UI alive, report the error
            self.loop_errors = getattr(self, "loop_errors", 0) + 1
            LOGGER.exception("simulation tick failed (%d in a row)", self.loop_errors)
            self.status_message = "خطا در تیک: %s: %s" % (type(exc).__name__, exc)
            if self.loop_errors >= MAX_CONSECUTIVE_LOOP_ERRORS:
                self.is_running = False
                self.status_message += " — شبیه‌سازی پس از %d خطای پیاپی متوقف شد" % self.loop_errors
            try:
                self.update_stats()
            except Exception:  # noqa: BLE001 - the stats panel itself may be what is failing
                LOGGER.exception("could not refresh the stats panel after a tick error")
        if self.is_running:
            self.root.after(self.tick_delay, self.loop_simulation)

    # ----------------------------------------------------------------- render
    def _arch_color(self, organism):
        # v0.10: colour by species (stable, distinct), not by architecture type.
        engine = self.engine
        if hasattr(engine, "species_color"):
            return engine.species_color(organism.species_signature)
        return _ARCH_COLORS.get(organism.arch_type, "#555555")


    def _canvas_scale(self):
        """Pixels per world cell, based on the *actual* canvas widget size.

        The canvas is packed with expand=True, so its real size differs from the
        requested 660x580. Drawing with the requested size pushed the right and
        bottom edges (and any organism standing there) outside the visible area
        on smaller windows.
        """
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 1:
            width = self.canvas_width
        if height <= 1:
            height = self.canvas_height
        return width / float(self.engine.env.width), height / float(self.engine.env.height), width, height

    def update_canvas(self):
        if getattr(self, "_drawing_canvas", False):
            return
        self._drawing_canvas = True
        try:
            self._draw_world()
        finally:
            self._drawing_canvas = False

    def _draw_world(self):
        if getattr(self.engine, "v2_mode", False) and getattr(self.engine, "v2", None) is not None:
            return self._draw_v2_world()
        if getattr(self.engine, "single_mode", False):
            return self._draw_single_world()
        self.canvas.delete("all")
        w_scale, h_scale, view_w, view_h = self._canvas_scale()
        env = self.engine.env

        # v0.13 terrain / hazard overlay
        if getattr(env, "rich_world", False) and env.terrain and self.show_terrain.get():
            colors = {0: "#f7f7f7", 1: "#d5f5e3", 2: "#f5e6d3", 3: "#fadbd8"}
            show_hazard = self.show_hazards.get()
            for y, row in enumerate(env.terrain):
                for x, code in enumerate(row):
                    if code == 0:
                        continue
                    if code == 3 and not show_hazard:
                        continue
                    self.canvas.create_rectangle(
                        x * w_scale, y * h_scale, (x + 1) * w_scale, (y + 1) * h_scale,
                        fill=colors.get(code, "#eeeeee"), outline="",
                    )
        if getattr(env, "rich_world", False) and getattr(env, "storm_active", lambda: False)():
            self.canvas.create_rectangle(0, 0, view_w, 8, fill="#5d6d7e", outline="")

        for pos in env.resources:
            x1 = pos[0] * w_scale
            y1 = pos[1] * h_scale
            fill = "green"
            if self.show_resource_kinds.get():
                kind = env.resource_kind_at(pos) if hasattr(env, "resource_kind_at") else "food"
                fill = {"food": "#27ae60", "rich": "#f1c40f", "toxic": "#8e44ad"}.get(kind, "green")
            self.canvas.create_oval(x1, y1, x1 + w_scale * 0.8, y1 + h_scale * 0.8, fill=fill, outline="")

        signals = getattr(self.engine.env, "signals", None)
        if signals is not None:
            for pulse in list(signals.pulses):
                if pulse.get("x") is None or pulse.get("y") is None:
                    continue
                px = pulse["x"] * w_scale
                py = pulse["y"] * h_scale
                color = pulse.get("color") or ("#c0392b" if str(pulse.get("kind", "")).startswith("human") else "#7f8c8d")
                self.canvas.create_oval(px, py, px + w_scale * 0.7, py + h_scale * 0.7, outline=color, width=2)
                # v0.16: hearing range ring; on a torus it wraps across edges
                radius = float(getattr(signals, "sense_radius", 0.0) or 0.0)
                if radius > 0:
                    cx, cy = pulse["x"] + 0.5, pulse["y"] + 0.5
                    for rx, ry in wrapped_ring_centers(cx, cy, radius, env.width, env.height, env.topology.wraps):
                        self.canvas.create_oval(
                            (rx - radius) * w_scale, (ry - radius) * h_scale,
                            (rx + radius) * w_scale, (ry + radius) * h_scale,
                            outline=color, dash=(2, 3), tags=("signal_ring",),
                        )

        for organism in self.engine.organisms:
            if not organism.alive:
                continue
            x1 = organism.x * w_scale
            y1 = organism.y * h_scale
            outline = "black" if organism.energy > 50 else "red"
            if organism.id == self.selected_org_id:
                outline = "#e67e22"
            self.canvas.create_rectangle(
                x1,
                y1,
                x1 + w_scale * 0.9,
                y1 + h_scale * 0.9,
                fill=self._arch_color(organism),
                outline=outline,
                width=2 if organism.id == self.selected_org_id else 1,
            )

    def update_stats(self):
        alive_count = sum(1 for organism in self.engine.organisms if organism.alive)
        dead_count = len(self.engine.dead_organisms)
        resource_total = sum(self.engine.env.resources.values())
        populations = self.engine.population_by_arch()
        evolution = self.engine.evolution_stats() if hasattr(self.engine, "evolution_stats") else {}
        population_text = "، ".join("%s=%d" % (name, count) for name, count in sorted(populations.items())) or "—"

        text = (
            "شماره تیک (Tick): %d\n"
            "موجودات زنده: %d\n"
            "موجودات مرده (آرشیو): %d\n"
            "مجموع منابع جهان: %s\n"
            "جمعیت به تفکیک معماری: %s\n"
            "گونه‌های زنده: %d | شاخص تنوع: %s\n"
            "خطاهای ثبت‌شده: %d\n"
            "زمان آخرین تیک: %.2f ms\n"
            "تکامل: انواع معماری زنده %d | بیشترین نسل %s | میانگین نرخ جهش %s\n"
            "دوره (Era): %d | گونهٔ برتر: %s | بذر نسل بعد: %s\n"
            "نسخه: %s (تکامل و ترکیب معماری‌ها)%s"
        ) % (
            self.engine.tick_count,
            alive_count,
            dead_count,
            resource_total,
            population_text,
            len(self.engine.species.alive()),
            self.engine.diversity_index(),
            len(self.engine.error_log),
            self.engine.last_step_seconds * 1000.0,
            len(populations),
            evolution.get("max_generation", 0),
            "—" if evolution.get("mean_mutation_rate") is None else "%.3f" % evolution["mean_mutation_rate"],
            getattr(self.engine, "era", 1),
            self._champion_text(getattr(self.engine, "best_ever", None)),
            self._champion_text(getattr(self.engine, "active_champion", None)),
            __version__,
            ("\nوضعیت: %s" % self.status_message) if self.status_message else "",
        )
        if getattr(self.engine, "open_mode", False):
            text += "\nتکامل آزاد | بذر (seed): %s | بیشترین عمر تاکنون: %s" % (
                self.engine.seed, (self.engine.open_best_ever or {}).get("lifespan", "—"))
        if getattr(self.engine.env, "rich_world", False):
            text += "\nجهان پیشرفته: %s | فاز روز: %.2f%s" % (
                "شب" if self.engine.env.is_night() else "روز",
                self.engine.env.day_phase(),
                " | طوفان" if self.engine.env.storm_active() else "",
            )
        self.lbl_stats.config(text=text)
        self.update_open_panel()
        self.update_comm_panel()
        self.update_sl_panel()
        self.update_v2_panel()

        self.org_listbox.delete(0, tk.END)
        alive = [organism for organism in self.engine.organisms if organism.alive]
        for organism in alive:
            self.org_listbox.insert(
                tk.END,
                "ID: %s | %s | Gen: %s | En: %s | Age: %s"
                % (organism.id, organism.arch_type, organism.generation, organism.energy, organism.age),
            )
        if self.selected_org_id is not None and all(organism.id != self.selected_org_id for organism in alive):
            self.selected_org_id = None

    # ------------------------------------------------------- open evolution
    def update_open_panel(self):
        engine = self.engine
        if not hasattr(self, "lbl_open"):
            return
        if not getattr(engine, "open_mode", False):
            self.lbl_open.config(text="این جهان در حالت کلاسیک است. برای تکامل آزاد دکمهٔ بالا را بزنید.")
            self.lbl_open_tree.config(text="")
            self.open_chart.delete("all")
            self._open_chart_key = None
            return
        current = engine.open_current_era_stats()
        done = engine.open_era_stats
        best_ever = engine.open_best_ever or {}
        living = [o for o in engine.organisms if o.alive]
        mean_conn = sum(o.cognition.connection_count() for o in living) / len(living) if living else 0.0
        mem = engine.open_memory_stats() if hasattr(engine, "open_memory_stats") else {}
        obs = engine.open_observation_stats() if hasattr(engine, "open_observation_stats") else {}
        self.lbl_open.config(text=(
            "حالت: تکامل آزاد | بذر تصادفی (seed): %s\n"
            "دوره (Era): %d | تیک‌های این دوره: %d | زنده: %d | تولدها: %d\n"
            "بیشترین عمر این دوره: %d | میانگین عمر این دوره: %s\n"
            "بیشترین عمر تاکنون: %s | بیشترین نسل: %d\n"
            "اندازهٔ مغز (میانگین زنده‌ها): %.1f اتصال | دوره‌های پایان‌یافته: %d\n"
            "حافظهٔ کوتاه‌مدت (مشاهده): میانگین اسلات %.2f | با حافظه: %s | فعالیت %.3f | نوشتن %.3f\n"
            "—— مشاهده (بدون اثر روی انتخاب) ——\n"
            "خطای پیش‌بینی میانگین: %.3f | اثر: %s | علامت: %s | هل: %s | اشتراک: %s | آموزش: %s\n"
            "سیگنال‌ها: %s (نرخ %.3f) | گونه‌های زنده: %s | ردپا روی زمین: %s\n"
            "جهان: %s | زمان روی لبه‌های سابق: %s%% (پایه %s%%) | تنوع گونه H=%s e^H=%s\n"
            "حافظه: خواندن %s / نوشتن %s | خطای پیش‌بینی ÷ پایهٔ ساده: %s | پاسخ به سیگنال r=%s"
        ) % (
            engine.seed, current["era"], current["duration"], len(living), current["births"],
            current["max_lifespan"], current["mean_lifespan"], best_ever.get("lifespan", "—"),
            current["max_generation"], mean_conn, len(done),
            float(mem.get("mean_stm_size", 0.0)), int(mem.get("with_stm", 0)),
            float(mem.get("mean_stm_activity", 0.0)), float(mem.get("mean_stm_write", 0.0)),
            float(obs.get("mean_pred_err", 0.0)),
            int(obs.get("emit_count", 0)), int(obs.get("mark_count", 0)),
            int(obs.get("push_count", 0)), int(obs.get("share_count", 0)), int(obs.get("teach_count", 0)),
            int(obs.get("emit_count", 0)), float(obs.get("signal_rate", 0.0)),
            int(obs.get("species_alive", 0)), int(obs.get("trace_marks", 0)),
            {"torus": "چنبره (بدون لبه)", "bounded": "بسته", "reflective": "بازتابی"}.get(
                obs.get("topology", ""), obs.get("topology", "—")),
            obs.get("edge_time_pct", "—"), obs.get("edge_baseline_pct", "—"),
            obs.get("species_H", "—"), obs.get("species_eH", "—"),
            obs.get("stm_reads", 0), obs.get("stm_writes", 0),
            obs.get("pred_vs_baseline", "—"), obs.get("signal_response_r", "—"),
        ))
        tree = engine.open_species_tree_summary()
        self.lbl_open_tree.config(text=(
            "درخت گونه‌ها: ریشه = %s (نیای %s)\n"
            "همهٔ گونه‌ها از همین یک نیا: %d گونه، %d گونهٔ نوادگان، عمیق‌ترین شاخه %d | گونه‌های زنده: %d"
        ) % (", ".join(tree["roots"]) or "—", tree["root_id"] or "—", tree["species_total"],
             tree["descended"], tree["max_depth"], len(tree["alive_species"])))
        key = (id(engine), len(done))
        if key != self._open_chart_key:
            self._open_chart_key = key
            self.draw_open_chart(done)

    def draw_open_chart(self, rows):
        chart = self.open_chart
        chart.delete("all")
        width, height, pad = 350, 190, 24
        chart.create_line(pad, height - pad, width - 6, height - pad, fill="#888888")
        chart.create_line(pad, 6, pad, height - pad, fill="#888888")
        rows = list(rows)[-200:]
        if len(rows) < 2:
            chart.create_text(width // 2, height // 2, text="پس از چند دوره نمودار رسم می‌شود", fill="#777777")
            return
        series = [
            ([float(r.get("max_lifespan", 0)) for r in rows], "#1f5fd0"),
            ([float(r.get("best_connections", 0)) for r in rows], "#e67e22"),
        ]
        span_x = (width - pad - 10) / float(len(rows) - 1)
        for values, color in series:
            top = max(values) or 1.0
            points = []
            for index, value in enumerate(values):
                points += [pad + index * span_x, height - pad - (value / top) * (height - pad - 12)]
            chart.create_line(*points, fill=color, width=2)
            chart.create_text(width - 8, 10 if color == "#1f5fd0" else 22, anchor=tk.NE, fill=color,
                              text="max %d" % max(values))
        chart.create_text(pad, height - 8, anchor=tk.W, text="دوره %s" % rows[0].get("era"), fill="#555555")
        chart.create_text(width - 8, height - 8, anchor=tk.E, text="دوره %s" % rows[-1].get("era"), fill="#555555")

    def gui_new_open_world(self):
        world = self.multiverse.create_world(
            name="تکامل آزاد", config_overrides={"evolution_mode": "open"}, activate=True,
        )
        self.engine = world.engine
        self.god.engine = self.engine
        self.selected_org_id = None
        self.status_message = "جهان تکامل آزاد با بذر %s ساخته شد" % self.engine.seed
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()

    def gui_export_open_csv(self):
        if not getattr(self.engine, "open_mode", False):
            messagebox.showwarning("توجه", "جهان فعال در حالت تکامل آزاد نیست.")
            return
        try:
            path = self.engine.export_open_era_csv()
        except OSError as exc:
            messagebox.showerror("خطا", "ذخیرهٔ CSV ممکن نشد: %s" % exc)
            return
        messagebox.showinfo("ذخیره شد", "آمار دوره‌ها در این فایل ذخیره شد:\n%s" % path)

    # -------------------------------------------------------------- selection
    
    # ------------------------------------------------------- communication
    def _parse_comm_value(self):
        try:
            value = float(self.comm_value.get())
        except (TypeError, ValueError, AttributeError):
            value = 0.0
        return max(-1.0, min(1.0, value))

    def gui_arm_select_organism(self):
        self._select_on_click = True
        self.status_message = "روی نقشه کلیک کنید تا موجود انتخاب شود"
        self.update_stats()

    def gui_send_broadcast(self):
        value = self._parse_comm_value()
        pulse = self.engine.inject_human_stimulus(value, broadcast=True)
        self.status_message = "پالس سراسری %.2f ارسال شد (تا تیک %s)" % (value, pulse.get("expires"))
        self.update_comm_panel()
        self.update_stats()

    def gui_send_near_selected(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست یا با کلیک انتخاب کنید.")
            return
        value = self._parse_comm_value()
        pulse = self.engine.inject_human_stimulus(value, x=organism.x, y=organism.y)
        self.status_message = "پالس %.2f کنار موجود %s ارسال شد (تا تیک %s)" % (value, organism.id, pulse.get("expires"))
        self.update_comm_panel()
        self.update_canvas()
        self.update_stats()

    def gui_refresh_comm_log(self):
        self.update_comm_panel()

    def update_comm_panel(self):
        if not hasattr(self, "comm_log"):
            return
        engine = self.engine
        focus = self._selected_org()
        if focus is None:
            self.lbl_comm_focus.config(text="موجود متمرکز: — (از فهرست موجودات یا دکمهٔ انتخاب)")
        else:
            # one sense pass for the readout (does not advance the world)
            engine._publish_social_state()
            sensors = focus._sense(engine.env)
            stm = focus.cognition.stm_stats() if hasattr(focus.cognition, "stm_stats") else {}
            pred = focus.cognition.prediction_stats() if hasattr(focus.cognition, "prediction_stats") else {}
            self.lbl_comm_focus.config(text=(
                "موجود متمرکز: %s | گونه: %s | انرژی: %.1f | سن: %s\n"
                "همسایه‌ها: %s | نزدیک‌ترین: فاصله %s\n"
                "سیگنال محلی: مقدار %.2f شدت %.2f | پالس انسان: %.2f (سراسری %.2f)\n"
                "حافظهٔ کوتاه‌مدت: %s اسلات | فعالیت %.3f | نوشتن %.3f | decay %.2f\n"
                "پیش‌بینی: خطا %.3f | حمل بار: %s | علامت محلی: %.2f"
            ) % (
                focus.id, focus.species_signature, focus.energy, focus.age,
                int(sensors.get("nearby_organisms", 0)),
                ("—" if sensors.get("nearest_organism_dist", 999) >= 999 else "%.1f" % sensors["nearest_organism_dist"]),
                sensors.get("signal_value", 0.0), sensors.get("signal_strength", 0.0),
                sensors.get("human_value", 0.0), sensors.get("human_broadcast", 0.0),
                stm.get("stm_size", 0), stm.get("stm_activity", 0.0),
                stm.get("stm_write_activity", 0.0), stm.get("stm_decay", 0.0),
                float(pred.get("pred_err_mean", 0.0)),
                ("بله" if float(getattr(focus, "carrying_amount", 0.0) or 0.0) > 0 else "خیر"),
                float(sensors.get("mark_here_value", sensors.get("mark_value", 0.0)) or 0.0),
            ))
        self.comm_log.delete(0, tk.END)
        for entry in reversed(engine.recent_signals(60)):
            kind = entry.get("kind") or "?"
            who = entry.get("source_id") or "?"
            pos = "(%s,%s)" % (entry.get("x"), entry.get("y")) if entry.get("x") is not None else "سراسری"
            self.comm_log.insert(
                tk.END,
                "t%s %s %s val=%.2f @%s" % (entry.get("tick", entry.get("born", "?")), kind, who, float(entry.get("value") or 0.0), pos),
            )

    # -------------------------------------------------------------- selection
    def on_canvas_click(self, event):
        if getattr(self.engine, "v2_mode", False) and not getattr(self, "_select_on_click", False):
            return self.v2_canvas_click(event)
        if getattr(self.engine, "single_mode", False) and not getattr(self, "_select_on_click", False):
            return self.sl_canvas_click(event)
        w_scale, h_scale, _vw, _vh = self._canvas_scale()
        world_x, world_y = self.engine.env.normalize_pos((int(event.x / w_scale), int(event.y / h_scale)))
        if getattr(self, "_select_on_click", False):
            self._select_on_click = False
            picked = None
            best = 1e9
            for organism in self.engine.organisms:
                if not organism.alive:
                    continue
                dist = self.engine.env.topology.manhattan((organism.x, organism.y), (world_x, world_y))
                if dist < best:
                    best = dist
                    picked = organism
            if picked is not None and best <= 2:
                self.selected_org_id = picked.id
                self.status_message = "موجود %s انتخاب شد" % picked.id
            else:
                self.status_message = "موجودی نزدیک نقطهٔ کلیک نبود"
            self.update_canvas()
            self.update_stats()
            return
        arch_type = self.arch_combo.get() or None
        self.god.spawn_organism(world_x, world_y, arch_type=arch_type)
        self.update_canvas()
        self.update_stats()

    def _selected_org(self):
        if self.selected_org_id is None:
            return None
        organism = self.engine.get_organism(self.selected_org_id)
        if organism is None or not organism.alive:
            return None
        return organism

    def on_org_select(self, event):
        selection = self.org_listbox.curselection()
        if not selection:
            return
        alive = [organism for organism in self.engine.organisms if organism.alive]
        index = selection[0]
        if index >= len(alive):
            return
        organism = alive[index]
        self.selected_org_id = organism.id
        summary = organism.architecture_summary()

        lines = [
            "شناسه: %s" % organism.id,
            "نسل: %s | سن: %s" % (organism.generation, organism.age),
            "انرژی: %s | موقعیت: (%s, %s)" % (organism.energy, organism.x, organism.y),
            "والد: %s" % organism.parent_id,
            "نوع معماری: %s" % summary.get("arch_type"),
            "اجزا: %s | اتصال‌ها: %s | نسخه معماری: %s"
            % (summary.get("components"), summary.get("connections"), summary.get("arch_version")),
            "حجم سریال‌شده: %s بایت" % summary.get("serialized_bytes"),
            "تاریخچه معماری: %s" % summary.get("history_versions"),
        ]
        for key, label in (
            ("memory_structure", "ساختار حافظه"),
            ("decision", "روش تصمیم"),
            ("learning", "روش یادگیری"),
            ("combine", "ترکیب قوانین"),
            ("states", "تعداد حالت‌ها"),
            ("current_state", "حالت فعلی"),
        ):
            if key in summary:
                lines.append("%s: %s" % (label, summary[key]))
        lines.append("تاریخچه تصمیمات اخیر: %s" % (organism.history[-3:] if organism.history else "ندارد"))
        self.lbl_org_details.config(text="\n".join(lines))

    # ------------------------------------------------------------ god actions
    def gui_add_resource(self):
        self.engine.env.spawn_resources(count=5)
        self.update_canvas()
        self.update_stats()

    def gui_spawn_organism(self):
        import random

        world_x = random.randint(0, self.engine.env.width - 1)
        world_y = random.randint(0, self.engine.env.height - 1)
        arch_type = self.arch_combo.get() or None
        self.god.spawn_organism(world_x, world_y, arch_type=arch_type)
        self.update_canvas()
        self.update_stats()

    def gui_spawn_with_arch(self):
        arch_type = self.arch_combo.get()
        if not arch_type:
            messagebox.showwarning("توجه", "ابتدا یک نوع معماری انتخاب کنید.")
            return
        import random

        world_x = random.randint(0, self.engine.env.width - 1)
        world_y = random.randint(0, self.engine.env.height - 1)
        self.god.spawn_organism(world_x, world_y, arch_type=arch_type)
        self.update_canvas()
        self.update_stats()

    def gui_replace_architecture(self):
        organism = self._selected_org()
        arch_type = self.arch_combo.get()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
            return
        if not arch_type:
            return
        try:
            self.god.replace_architecture(organism.id, arch_type, reason="god_replace:%s" % arch_type)
            messagebox.showinfo("انجام شد", "معماری موجود به %s تغییر کرد." % arch_type)
            self.update_canvas()
            self.update_stats()
        except Exception as exc:  # noqa: BLE001 - report to the creator
            messagebox.showerror("خطا", str(exc))

    def gui_save_architecture(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
            return
        name = simpledialog.askstring("ذخیره معماری", "نام معماری:")
        if not name:
            return
        try:
            path = self.god.save_architecture(organism.id, name)
            messagebox.showinfo("ذخیره شد", "معماری در %s ذخیره شد." % path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))

    def gui_load_architecture(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
            return
        entries = self.god.library_entries()
        if not entries:
            messagebox.showinfo("کتابخانه خالی", "هنوز معماری‌ای ذخیره نشده است.")
            return
        name = simpledialog.askstring("بارگذاری معماری", "نام معماری:\n%s" % ", ".join(entry["name"] for entry in entries))
        if not name:
            return
        try:
            self.god.load_architecture(organism.id, name)
            messagebox.showinfo("انجام شد", "معماری %s روی موجود اعمال شد." % name)
            self.update_stats()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))

    def gui_revert_architecture(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
            return
        versions = [entry["version"] for entry in organism.arch_history.versions()]
        if len(versions) < 2:
            messagebox.showinfo("تاریخچه", "نسخه قبلی برای بازگردانی وجود ندارد.")
            return
        version = simpledialog.askinteger(
            "بازگردانی معماری", "شماره نسخه (%s):" % ", ".join(str(v) for v in versions), initialvalue=versions[-2]
        )
        if version is None:
            return
        try:
            self.god.revert_architecture(organism.id, version)
            messagebox.showinfo("انجام شد", "معماری به نسخه %s بازگشت." % version)
            self.update_stats()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))

    @staticmethod
    def _champion_text(champion):
        if not champion:
            return "—"
        return "%s (%s) امتیاز %.1f" % (
            champion.get("species_label") or champion.get("species"),
            champion.get("arch_type"),
            float(champion.get("fitness") or 0.0),
        )

    def gui_refresh_champions(self):
        self.saved_champions = self.engine.saved_champions()
        self.champion_listbox.delete(0, tk.END)
        for item in self.saved_champions:
            champion = item["champion"]
            self.champion_listbox.insert(
                tk.END,
                "■ %s | امتیاز %.1f | تیک %s | نسل %s"
                % (
                    champion.get("species_label") or champion.get("species"),
                    float(champion.get("fitness") or 0.0),
                    champion.get("tick"),
                    champion.get("generation"),
                ),
            )
            if champion.get("color"):
                self.champion_listbox.itemconfig(tk.END, foreground=champion["color"])
        lines = [
            "دوره فعلی: %d (تولد دوباره: %d)" % (self.engine.era, self.engine.rebirths),
            "بهترین تاکنون: %s" % self._champion_text(self.engine.best_ever),
            "بذر نسل بعد (انتخاب‌شده): %s" % self._champion_text(self.engine.active_champion),
            "پوشه: %s" % self.engine.champion_store.directory,
        ]
        if self.engine.last_rebirth:
            lines.append(
                "آخرین تولد دوباره: تیک %s، %d موجود"
                % (self.engine.last_rebirth.get("tick"), self.engine.last_rebirth.get("spawned", 0))
            )
        self.lbl_champion.config(text="\n".join(lines))

    def gui_save_champion(self):
        champion = self.engine.champion_for_saving()
        if champion is None:
            messagebox.showwarning("گونهٔ برتر", "هنوز موجودی برای انتخاب گونهٔ برتر وجود ندارد.")
            return
        path = self.engine.save_champion(champion)
        if path:
            self.gui_refresh_champions()
            messagebox.showinfo("گونهٔ برتر", "ذخیره شد:\n%s\n%s" % (self._champion_text(champion), path))
        else:
            messagebox.showerror("گونهٔ برتر", "ذخیره انجام نشد.")

    def gui_select_champion_seed(self):
        selection = self.champion_listbox.curselection()
        if not selection or selection[0] >= len(self.saved_champions):
            messagebox.showwarning("توجه", "ابتدا یک گونهٔ برتر ذخیره‌شده را انتخاب کنید.")
            return
        item = self.saved_champions[selection[0]]
        self.engine.set_active_champion(item["champion"], item["path"])
        self.gui_refresh_champions()
        self.update_stats()
        messagebox.showinfo("بذر نسل بعد", "بذر نسل بعد: %s" % self._champion_text(item["champion"]))

    def gui_rebirth(self):
        result = self.engine.rebirth_from_champion(reason="manual")
        self.gui_refresh_champions()
        self.update_canvas()
        self.update_stats()
        if result.get("ok"):
            messagebox.showinfo(
                "نسل جدید",
                "دوره %d آغاز شد: %d موجود از گونهٔ برتر." % (result.get("era"), result.get("spawned", 0)),
            )
        else:
            reasons = {
                "no_champion": "هنوز گونهٔ برتری وجود ندارد.",
                "bad_champion": "فایل گونهٔ برتر خراب است.",
                "world_full": "جهان پر است.",
            }
            messagebox.showwarning("نسل جدید", reasons.get(result.get("reason"), str(result.get("reason"))))

    def gui_refresh_species(self):
        self.species_signatures = []
        self.species_listbox.delete(0, tk.END)
        for record in self.god.species_list():
            self.species_signatures.append(record.get("signature"))
            state = "منقرض" if record.get("extinct") else "زنده"
            self.species_listbox.insert(
                tk.END,
                "■ %s | %s | جمعیت: %s | %s"
                % (record.get("label"), record.get("arch_type"), record.get("population", 0), state),
            )
            if hasattr(self.engine, "species_color"):
                self.species_listbox.itemconfig(
                    tk.END, foreground=self.engine.species_color(record.get("signature"))
                )
        self.lbl_diversity.config(
            text="شاخص تنوع (شانون): %s | گونه‌های زنده: %d\nگانه‌های ثبت‌شده در آرشیو: %d"
            % (
                self.god.diversity_index(),
                len(self.engine.species.alive()),
                len(self.engine.species.species),
            )
        )

    def gui_restore_species(self):
        selection = self.species_listbox.curselection()
        if not selection or selection[0] >= len(self.species_signatures):
            messagebox.showwarning("توجه", "ابتدا یک گونه را از فهرست انتخاب کنید.")
            return
        signature = self.species_signatures[selection[0]]
        if not messagebox.askyesno("بازیابی گونه", "گونه %s در جهان بازگردانده شود؟" % signature):
            return
        try:
            organism = self.god.restore_species(signature)
            self.update_canvas()
            self.update_stats()
            self.gui_refresh_species()
            messagebox.showinfo("انجام شد", "گونه در موجود %s بازیابی شد." % organism.id)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))

    def gui_show_genealogy(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
            return
        summary = self.god.genealogy_summary(organism.id)
        if not summary:
            messagebox.showinfo("شجره", "برای این موجود شجره‌ای ثبت نشده است.")
            return
        node = summary["node"]
        text = (
            "شناسه: %s\nنسل: %s | روش تولد: %s\nوالدین: %s\nگونه: %s\n"
            "اجداد: %d | نوادگان: %d\nمنشأ معماری: %s"
            % (
                node.get("id"),
                node.get("generation"),
                node.get("method"),
                ", ".join(node.get("parents") or []) or "—",
                node.get("species"),
                len(summary["ancestors"]),
                len(summary["descendants"]),
                node.get("origin"),
            )
        )
        messagebox.showinfo("شجره‌نامه", text)

    def gui_generation_changes(self):
        generations = self.god.genealogy_by_generation()
        if not generations:
            messagebox.showinfo("نسل‌ها", "هنوز تغییری ثبت نشده است.")
            return
        lines = []
        for generation in sorted(generations, reverse=True)[:6]:
            nodes = generations[generation]
            methods = {}
            for node in nodes:
                methods[node.get("method")] = methods.get(node.get("method"), 0) + 1
            lines.append("نسل %s: %d تولد | %s" % (generation, len(nodes), methods))
        messagebox.showinfo("تغییرات هر نسل", "\n".join(lines))

    def gui_compare_architectures(self):
        try:
            results = self.god.compare_architectures(ticks=100, seeds=(0, 1))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))
            return
        lines = ["نتیجه مقایسه (۱۰۰ تیک، دو بذر تصادفی):"]
        for result in results:
            lines.append(
                "%s | انرژی Δ=%s | بقا=%s | منابع=%s | اجزا=%s | بایت=%s"
                % (
                    result["arch_type"],
                    result["avg_energy_delta"],
                    result["avg_survival_ticks"],
                    result["avg_consumed_resources"],
                    result["avg_components"],
                    result["avg_serialized_bytes"],
                )
            )
        messagebox.showinfo("آزمایشگاه معماری", "\n".join(lines))

    def gui_list_architectures(self):
        entries = self.god.library_entries()
        if not entries:
            messagebox.showinfo("کتابخانه", "هنوز معماری‌ای ذخیره نشده است.")
            return
        lines = ["%s — %s" % (entry["name"], entry["arch_type"]) for entry in entries]
        messagebox.showinfo("کتابخانه معماری", "\n".join(lines))

    def gui_laws_window(self):
        laws_win = tk.Toplevel(self.root)
        laws_win.title("تنظیم قوانین جهان")
        laws_win.geometry("340x430")

        fields = [
            ("نرخ بازتولید منابع:", "resource_spawn_rate", int),
            ("نرخ جهش (Mutation):", "mutation_rate", float),
            ("آستانه انرژی تولیدمثل:", "reproduction_energy_threshold", float),
            ("شانس تکثیر چندوالدی:", "multi_parent_chance", float),
        ]
        entries = {}
        for label, key, _kind in fields:
            ttk.Label(laws_win, text=label).pack(anchor=tk.W, padx=10, pady=3)
            entry = ttk.Entry(laws_win)
            entry.insert(0, str(self.engine.laws.get_law(key)))
            entry.pack(padx=10, pady=3)
            entries[key] = entry

        ttk.Label(laws_win, text="حداقل گونه‌های زنده (حفظ تنوع):").pack(anchor=tk.W, padx=10, pady=3)
        e_species_floor = ttk.Entry(laws_win)
        e_species_floor.insert(0, str(self.engine.species_floor))
        e_species_floor.pack(padx=10, pady=3)

        def save_laws():
            try:
                for _label, key, kind in fields:
                    self.engine.laws.set_law(key, kind(entries[key].get()))
                self.god.set_species_floor(int(e_species_floor.get()))
                laws_win.destroy()
                messagebox.showinfo("موفقیت", "قوانین جهان به‌روزرسانی شد.")
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("خطا", "مقادیر نامعتبر: %s" % exc)

        ttk.Button(laws_win, text="ذخیره قوانین", command=save_laws).pack(padx=10, pady=15)

    # ------------------------------------------------------------ multiverse
    def _selected_world_id(self):
        selection = self.world_listbox.curselection() if hasattr(self, "world_listbox") else ()
        if not selection or selection[0] >= len(self.world_ids):
            return None
        return self.world_ids[selection[0]]

    def gui_refresh_worlds(self):
        if not hasattr(self, "world_listbox"):
            return
        self.world_listbox.delete(0, tk.END)
        self.world_ids = []
        for record in self.multiverse.list_worlds():
            self.world_ids.append(record["id"])
            marker = "●" if record.get("active") else "○"
            state = "متوقف" if record.get("paused") else "روشن"
            metrics = record.get("metrics") or {}
            self.world_listbox.insert(
                tk.END,
                "%s %s | تیک %s | جمعیت %s | گونه %s | سرعت %s | %s"
                % (
                    marker,
                    record.get("name"),
                    record.get("tick"),
                    metrics.get("population"),
                    metrics.get("species"),
                    record.get("speed"),
                    state,
                ),
            )

    def on_world_select(self, _event=None):
        world_id = self._selected_world_id()
        if world_id:
            self.lbl_world_hint.config(text="جهان انتخاب‌شده: %s" % self.multiverse.get(world_id).name)

    def gui_activate_world(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        world = self.multiverse.activate(world_id)
        self.engine = world.engine
        self.god.engine = self.engine
        self.selected_org_id = None
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()
        if hasattr(self, "lbl_world_hint"):
            self.lbl_world_hint.config(text="جهان فعال: %s" % world.name)

    def gui_create_world(self):
        name = simpledialog.askstring("جهان تازه", "نام جهان:")
        if not name:
            return
        world = self.multiverse.create_world(name=name)
        self.gui_refresh_worlds()
        messagebox.showinfo("ایجاد شد", "جهان %s با شناسه %s ساخته شد." % (world.name, world.id))

    def gui_step_world(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        stepped = self.multiverse.step_world(world_id, 1)
        if stepped and world_id == self.multiverse.active_id:
            self.update_canvas()
            self.update_stats()
        self.gui_refresh_worlds()

    def gui_toggle_world_pause(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        world = self.multiverse.toggle_pause(world_id)
        self.gui_refresh_worlds()
        messagebox.showinfo("وضعیت جهان", "%s اکنون %s است." % (world.name, "متوقف" if world.paused else "روشن"))

    def gui_set_world_speed(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        world = self.multiverse.get(world_id)
        speed = simpledialog.askfloat("سرعت زمانی", "تیک در هر چرخه (۰ تا ۱۰):", initialvalue=world.speed)
        if speed is None:
            return
        self.multiverse.set_speed(world_id, speed)
        self.gui_refresh_worlds()

    def gui_branch_world(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        source = self.multiverse.get(world_id)
        if not messagebox.askyesno("شاخه‌سازی", "از جهان %s در تیک %s شاخه ساخته شود؟" % (source.name, source.engine.tick_count)):
            return
        branch = self.multiverse.branch_world(world_id)
        self.gui_refresh_worlds()
        messagebox.showinfo("شاخه ساخته شد", "جهان %s از تیک %s جدا شد." % (branch.name, branch.branch_tick))

    def gui_save_world(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        path = self.multiverse.save_world(world_id)
        if path:
            messagebox.showinfo("ذخیره شد", "جهان در %s ذخیره شد." % path)
        else:
            messagebox.showerror("خطا", "ذخیره جهان ناموفق بود.")

    def gui_load_world(self):
        filepath = filedialog.askopenfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not filepath:
            return
        world = self.multiverse.load_world_file(filepath)
        if world is None:
            messagebox.showerror("خطا", "فایل جهان معتبر نیست.")
            return
        self.gui_refresh_worlds()
        messagebox.showinfo("بازیابی شد", "جهان %s در تیک %s بازگردانی شد." % (world.name, world.engine.tick_count))

    def gui_compare_worlds(self):
        world_id = self._selected_world_id()
        if not world_id:
            messagebox.showwarning("توجه", "ابتدا یک جهان را انتخاب کنید.")
            return
        if world_id == self.multiverse.active_id:
            messagebox.showinfo("مقایسه", "جهان انتخاب‌شده همان جهان فعال است.")
            return
        report = self.multiverse.compare_worlds(self.multiverse.active_id, world_id)
        first, second = report["a"], report["b"]
        lines = [
            "%s ← → %s" % (first["name"], second["name"]),
            "جمعیت: %s → %s" % (first["metrics"]["population"], second["metrics"]["population"]),
            "گونه: %s → %s" % (first["metrics"]["species"], second["metrics"]["species"]),
            "تنوع: %s → %s" % (first["metrics"]["diversity"], second["metrics"]["diversity"]),
            "تیک: %s → %s" % (first["metrics"]["tick"], second["metrics"]["tick"]),
            "میانگین نسل: %s → %s" % (first["metrics"]["mean_generation"], second["metrics"]["mean_generation"]),
            "خطاها: %s → %s" % (first["metrics"]["errors"], second["metrics"]["errors"]),
        ]
        messagebox.showinfo("مقایسه جهان‌ها", "\n".join(lines))

    def gui_transfer_world(self):
        target_id = self._selected_world_id()
        organism = self._selected_org()
        if not target_id or organism is None:
            messagebox.showwarning("توجه", "یک موجود و یک جهان مقصد را انتخاب کنید.")
            return
        if target_id == self.multiverse.active_id:
            messagebox.showinfo("انتقال", "موجود از جهان فعال به همان جهان منتقل نمی‌شود.")
            return
        report = self.multiverse.check_transfer(organism, target_id)
        if not report["accepted"]:
            messagebox.showwarning("انتقال رد شد", "\n".join(report["reasons"]))
            return
        if not messagebox.askyesno("انتقال", "موجود %s به جهان مقصد منتقل شود؟" % organism.id):
            return
        report = self.multiverse.transfer_organism(self.multiverse.active_id, target_id, organism.id)
        self.selected_org_id = None
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()
        if report.get("accepted"):
            messagebox.showinfo("انتقال انجام شد", "موجود %s در جهان مقصد ثبت شد." % report.get("organism_id"))
        else:
            messagebox.showwarning("انتقال رد شد", "\n".join(report.get("reasons") or []))

    def gui_step_all_worlds(self):
        stepped = self.multiverse.scheduler_tick()
        self.update_canvas()
        self.update_stats()
        self.gui_refresh_worlds()
        messagebox.showinfo("اجرای همه", "گام‌های اجراشده: %s" % stepped)

    def gui_evaluate_architecture(self):
        arch_type = self.arch_combo.get()
        if not arch_type:
            return
        try:
            report = evaluate_architecture(arch_type, seeds=(0, 1))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("خطا", str(exc))
            return
        lines = [
            "معماری %s | موفقیت کل: %s | CPU: %s ms | حافظه: %s B | تعمیم: %s"
            % (
                arch_type,
                report["overall_success_rate"],
                report["avg_cpu_ms"],
                report["avg_memory_bytes"],
                report["generalization"],
            )
        ]
        for task, data in report["tasks"].items():
            lines.append("%s: موفقیت %s | خورده %s | CPU %s ms" % (task, data["success_rate"], data["avg_eaten"], data["avg_cpu_ms"]))
        messagebox.showinfo("سنجش شناختی ۰.۸", "\n".join(lines))

    # -------------------------------------------------------- metacognition
    def _selected_org_or_warn(self):
        organism = self._selected_org()
        if organism is None:
            messagebox.showwarning("توجه", "ابتدا یک موجود را از فهرست انتخاب کنید.")
        return organism

    def _format_meta_result(self, result):
        if result.get("error") and "baseline" not in result:
            return "رد شد: %s" % result.get("error")
        baseline = result.get("baseline") or {}
        trial = result.get("experiment") or {}
        return (
            "%s → %s\nامتیاز پایه: %s | امتیاز آزمایش: %s | آستانه: %s\nپذیرش: %s | بازگشت: %s\n%s"
            % (
                result.get("before_type"),
                result.get("after_type") or result.get("candidate_type"),
                baseline.get("score"),
                trial.get("score"),
                result.get("threshold"),
                "بله" if result.get("accepted") else "خیر",
                "بله" if result.get("rolled_back") else "خیر",
                result.get("explanation") or result.get("error") or "",
            )
        )

    def gui_metacognitive_replacement(self):
        organism = self._selected_org_or_warn()
        if organism is None:
            return
        arch_type = self.arch_combo.get()
        if not arch_type:
            return
        if not messagebox.askyesno(
            "فراشناخت",
            "تغییر سازوکار پایه موجود %s به %s در یک جهان کلون‌شده آزمایش شود؟" % (organism.id, arch_type),
        ):
            return
        result = self.god.propose_base_change(organism.id, arch_type)
        messagebox.showinfo("نتیجه آزمایش فراشناختی", self._format_meta_result(result))
        self.update_canvas()
        self.update_stats()

    def gui_metacognitive_variant(self):
        organism = self._selected_org_or_warn()
        if organism is None:
            return
        result = self.god.propose_structural_change(organism.id)
        messagebox.showinfo("نتیجه جهش ساختاری", self._format_meta_result(result))
        self.update_canvas()
        self.update_stats()

    def gui_metacognition_history(self):
        entries = self.god.metacognition_history(20)
        if not entries:
            messagebox.showinfo("فراشناخت", "هنوز پیشنهادی ثبت نشده است.")
            return
        lines = []
        for entry in entries:
            lines.append(
                "%s | %s → %s | پذیرش: %s | بازگشت: %s"
                % (
                    entry.get("organism_id"),
                    entry.get("before_type"),
                    entry.get("after_type") or entry.get("candidate_type"),
                    "بله" if entry.get("accepted") else "خیر",
                    "بله" if entry.get("rolled_back") else "خیر",
                )
            )
        messagebox.showinfo("تاریخچه فراشناخت", "\n".join(lines))

    def gui_metacognition_rollback(self):
        organism = self._selected_org_or_warn()
        if organism is None:
            return
        if not messagebox.askyesno("بازگشت کامل", "آخرین تغییر پذیرفته‌شده فراشناختی موجود %s برگردانده شود؟" % organism.id):
            return
        result = self.god.rollback_metacognition(organism.id)
        messagebox.showinfo(
            "بازگشت",
            "بازگشت انجام شد: %s\n%s → %s"
            % (
                "بله" if result.get("rolled_back") else "خیر",
                result.get("before_type"),
                result.get("after_type") or "—",
            ),
        )
        self.update_stats()

    def gui_add_object(self):
        kind = simpledialog.askstring("افزودن شیء", "نوع شیء (wall/switch/gate):")
        if not kind:
            return
        x = simpledialog.askinteger("افزودن شیء", "X:", initialvalue=0)
        y = simpledialog.askinteger("افزودن شیء", "Y:", initialvalue=0)
        if x is None or y is None:
            return
        try:
            self.god.add_object(int(x), int(y), kind)
        except ValueError as exc:
            messagebox.showerror("شیء", str(exc))

    def gui_security_probe(self):
        sandbox = SecuritySandbox(timeout=float(self.engine.config.get("security_timeout", 2.0)))
        lines = []
        for kind in ("open", "socket", "subprocess"):
            result = sandbox.probe(kind)
            lines.append(
                "%s: %s | زمان %.0fms"
                % (kind, "مسدود" if result.blocked else "اجرا شد", result.duration_ms)
            )
        messagebox.showinfo("ایزوله‌سازی ۰.۷", "\n".join(lines))

    def gui_save(self):
        filepath = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if filepath:
            if self.engine.save_snapshot(filepath):
                messagebox.showinfo("موفقیت", "جهان با موفقیت ذخیره شد.")
            else:
                messagebox.showerror("خطا", "خطا در ذخیره جهان.")

    def gui_load(self):
        filepath = filedialog.askopenfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if filepath:
            if self.engine.load_snapshot(filepath):
                self.selected_org_id = None
                self.update_canvas()
                self.update_stats()
                messagebox.showinfo("موفقیت", "جهان با موفقیت بازیابی شد.")
            else:
                messagebox.showerror("خطا", "خطا در بارگذاری جهان.")

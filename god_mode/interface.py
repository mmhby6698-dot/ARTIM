"""Main window of ARTIM (one organism). Persian, simple, grouped controls."""

import logging
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from core.engine import SimulationEngine
from core.version import __version__
from god_mode import ui_common as ui
from god_mode.help_text import HELP_SECTIONS
from god_mode.sl_panel import SL_LEGEND, SingleLearnerPanel
from god_mode.v2_panel import V2_LEGEND, V2Panel

LOGGER = logging.getLogger(__name__)
MAX_CONSECUTIVE_LOOP_ERRORS = 5
# speed level -> (ticks per frame, milliseconds between frames)
SPEEDS = {1: (1, 200), 2: (1, 60), 3: (3, 30), 4: (10, 30), 5: (40, 30), 6: (150, 30)}
MODES = ("v2", "single_learner")


def wrapped_ring_centers(cx, cy, radius, width, height, wraps):
    """Centres to draw a ring of ``radius`` cells at (cx, cy) on a torus."""
    centres = [(cx, cy)]
    if not wraps:
        return centres
    xs, ys = [0], [0]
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


class ArtimGUI(SingleLearnerPanel, V2Panel):
    def __init__(self, root):
        self.root = root
        self.root.title(ui.APP_TITLE)
        self.root.geometry("1280x800")
        self.root.minsize(1000, 640)
        self.font_family = ui.setup_fonts(root)

        self.engines = {mode: None for mode in MODES}
        self.mode = "v2"
        self.engines["v2"] = self._make_engine("v2")
        self.is_running = False
        self.speed = tk.IntVar(value=3)
        self.tick_delay = SPEEDS[3][1]
        self.status_message = ""
        self.loop_errors = 0
        self._chart_key = None
        self._v2_test = None
        self._v2_test_last = None

        self._setup_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._rebuild_legend()
        self.update_canvas()
        self.update_stats()
        self._schedule_autosave()

    # ------------------------------------------------------------ engines
    @property
    def engine(self):
        return self.engines[self.mode]

    def _make_engine(self, mode):
        return SimulationEngine(seed=None, config_overrides={"evolution_mode": mode})

    def new_world(self, mode):
        try:
            self.engines[mode] = self._make_engine(mode)
        except ImportError:
            self.status_message = "برای این حالت باید numpy نصب باشد."
            self.update_stats()
            return
        if mode == "v2":
            self._v2_test = None
            self._v2_test_last = None
            self.v2_test_btn.config(text="اجرای آزمون نماد")
            self.v2_presence_var.set(True)
        self._chart_key = None
        self.status_message = "جهان تازه ساخته شد."
        self.update_canvas()
        self.update_stats()

    # ------------------------------------------------------------- layout
    def _setup_ui(self):
        bar = ttk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(6, 2))

        run = ttk.LabelFrame(bar, text="اجرا")
        run.pack(side=tk.RIGHT, padx=4)
        self.btn_start = ttk.Button(run, text="شروع", command=self.start_simulation)
        self.btn_pause = ttk.Button(run, text="توقف", command=self.pause_simulation)
        self.btn_step = ttk.Button(run, text="یک گام", command=self.step_simulation)
        for b, hint in ((self.btn_start, "شبیه‌سازی را پیوسته اجرا می‌کند."), (self.btn_pause, "اجرا را متوقف می‌کند."),
                        (self.btn_step, "فقط یک گام جلو می‌رود.")):
            b.pack(side=tk.RIGHT, padx=3, pady=3)
            ui.tip(b, hint)
        sp = ttk.Frame(run)
        sp.pack(side=tk.RIGHT, padx=6)
        ttk.Label(sp, text="سرعت").pack(side=tk.TOP)
        scale = ttk.Scale(sp, from_=1, to=6, orient=tk.HORIZONTAL, length=110, command=self._on_speed)
        scale.set(3)
        scale.pack(side=tk.TOP)
        self.lbl_speed = ttk.Label(sp, text="", style="Hint.TLabel")
        self.lbl_speed.pack(side=tk.TOP)
        ui.tip(scale, "از آهسته (چپ) تا بسیار سریع (راست). برای دیدن یادگیری از سرعت بالا استفاده کنید.")
        self._on_speed(3)

        brain = ttk.LabelFrame(bar, text="مغز")
        brain.pack(side=tk.RIGHT, padx=4)
        for text, cmd, hint in (
            ("ذخیره مغز", self.gui_save_brain, "آنچه موجود یاد گرفته را در یک فایل می‌گذارد. به‌روزرسانی برنامه آن را خراب نمی‌کند."),
            ("بارگذاری مغز", self.gui_load_brain, "یک فایل مغز را باز می‌کند. اگر فایل قدیمی یا ناسازگار باشد، هر بخشی که بشود نگه داشته می‌شود."),
            ("بارگذاری مغز آموزش‌دیده", self.gui_load_trained_brain, "مغزی که همراه برنامه است تا رفتار آموزش‌دیده را بی‌انتظار ببینید."),
        ):
            b = ttk.Button(brain, text=text, command=cmd)
            b.pack(side=tk.RIGHT, padx=3, pady=3)
            ui.tip(b, hint)

        misc = ttk.LabelFrame(bar, text="جهان")
        misc.pack(side=tk.RIGHT, padx=4)
        b = ttk.Button(misc, text="جهان تازه", command=lambda: self.new_world(self.mode))
        b.pack(side=tk.RIGHT, padx=3, pady=3)
        ui.tip(b, "جهان و موجود تازه می‌سازد (مغز فعلی از دست می‌رود؛ اگر می‌خواهید اول ذخیره‌اش کنید).")
        b = ttk.Button(misc, text="راهنما", command=self.show_help)
        b.pack(side=tk.RIGHT, padx=3, pady=3)
        ui.tip(b, "توضیح ساده دربارهٔ برنامه و طرز کار با آن.")

        status = ttk.Frame(self.root)
        status.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=3)
        self.lbl_message = ttk.Label(status, text="", anchor="e", justify=tk.RIGHT)
        self.lbl_message.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        self.lbl_version = ttk.Label(status, text=ui.LRM + __version__ + ui.LRM, style="Hint.TLabel")
        self.lbl_version.pack(side=tk.LEFT)
        ttk.Label(status, text="نسخه", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self.lbl_tick = ttk.Label(status, text="", style="Value.TLabel")
        self.lbl_tick.pack(side=tk.LEFT, padx=(10, 2))
        ttk.Label(status, text="گام شمار:", style="Hint.TLabel").pack(side=tk.LEFT)

        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        side = ttk.Notebook(body, width=440)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
        self.sidebar = side
        self._build_v2_tab(side)
        self._build_sl_tab(side)
        self._build_help_tab(side)
        side.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        charts = ttk.Frame(left)
        charts.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        self.chart2 = tk.Canvas(charts, width=330, height=180, bg="white", highlightthickness=1, highlightbackground="#bbbbbb")
        self.chart2.pack(side=tk.LEFT, padx=(0, 4))
        self.chart1 = tk.Canvas(charts, width=330, height=180, bg="white", highlightthickness=1, highlightbackground="#bbbbbb")
        self.chart1.pack(side=tk.RIGHT, padx=(4, 0))
        self.legend_frame = ttk.LabelFrame(left, text="راهنمای رنگ‌ها و شکل‌ها")
        self.legend_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        map_frame = ttk.LabelFrame(left, text="نقشهٔ جهان")
        map_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_width, self.canvas_height = 600, 300
        self.canvas = tk.Canvas(map_frame, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

    def _build_help_tab(self, parent):
        frame = ttk.Frame(parent)
        text = tk.Text(frame, wrap=tk.WORD, width=44, height=30, padx=8, pady=6, relief=tk.FLAT, cursor="arrow")
        scroll = ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.tag_configure("h", justify="right", font=(self.font_family, 12, "bold"), spacing1=10, spacing3=3, foreground="#1f4e79")
        text.tag_configure("p", justify="right", font=(self.font_family, 10), spacing3=4, rmargin=4)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.insert(tk.END, "راهنمای ARTIM\n", "h")
        for title, para in HELP_SECTIONS:
            text.insert(tk.END, title + "\n", "h")
            text.insert(tk.END, para + "\n", "p")
        text.config(state=tk.DISABLED)
        parent.add(frame, text="راهنما")
        self.help_text = text

    def show_help(self):
        self.sidebar.select(2)

    def _on_tab_changed(self, _event=None):
        index = self.sidebar.index(self.sidebar.select())
        if index >= len(MODES):
            return
        mode = MODES[index]
        if mode == self.mode:
            return
        if self.engines[mode] is None:
            try:
                self.engines[mode] = self._make_engine(mode)
            except ImportError:
                self.status_message = "برای این حالت باید numpy نصب باشد."
                return
        self.mode = mode
        self._chart_key = None
        self._rebuild_legend()
        self.update_canvas()
        self.update_stats()

    def _rebuild_legend(self):
        for child in self.legend_frame.winfo_children():
            child.destroy()
        items = V2_LEGEND if self.mode == "v2" else SL_LEGEND
        per_row = 4
        for start in range(0, len(items), per_row):
            row = ttk.Frame(self.legend_frame)
            row.pack(fill=tk.X, anchor="e", padx=6, pady=1)
            for shape, color, text in items[start:start + per_row]:
                ui.legend_swatch(row, shape, color, text).pack(side=tk.RIGHT, padx=8)

    # --------------------------------------------------------------- loop
    def _on_speed(self, value):
        level = max(1, min(6, int(round(float(value)))))
        self.speed.set(level)
        ticks, delay = SPEEDS[level]
        self.tick_delay = delay
        self.ticks_per_frame = ticks
        if hasattr(self, "lbl_speed"):
            self.lbl_speed.config(text="حدود %s گام در ثانیه" % ui.integer(ticks * 1000 // delay))

    def start_simulation(self):
        if not self.is_running:
            self.is_running = True
            self.loop_simulation()

    def pause_simulation(self):
        self.is_running = False

    def _advance(self, n):
        if self.mode == "v2":
            self.v2_advance(n)
        else:
            for _ in range(n):
                self.engine.step()

    def step_simulation(self):
        self._advance(1)
        self.update_canvas()
        self.update_stats()

    def loop_simulation(self):
        """One scheduled frame. An exception never kills the loop silently.

        The error is logged and shown in the status bar. The loop keeps running;
        after ``MAX_CONSECUTIVE_LOOP_ERRORS`` failures in a row it pauses.
        """
        if not self.is_running:
            return
        try:
            self._advance(getattr(self, "ticks_per_frame", 1))
            self.update_canvas()
            self.loop_errors = 0
            self.status_message = ""
            self.update_stats()
        except Exception as exc:  # noqa: BLE001 - keep the UI alive, report the error
            self.loop_errors = getattr(self, "loop_errors", 0) + 1
            LOGGER.exception("simulation tick failed (%d in a row)", self.loop_errors)
            self.status_message = "خطا در شبیه‌سازی: %s: %s" % (type(exc).__name__, exc)
            if self.loop_errors >= MAX_CONSECUTIVE_LOOP_ERRORS:
                self.is_running = False
                self.status_message += " — پس از %d خطای پیاپی متوقف شد" % self.loop_errors
            try:
                self.update_stats()
            except Exception:  # noqa: BLE001
                LOGGER.exception("could not refresh the panels after a tick error")
        if self.is_running:
            self.root.after(self.tick_delay, self.loop_simulation)

    # ------------------------------------------------------------- render
    def _canvas_scale(self):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 1:
            width = self.canvas_width
        if height <= 1:
            height = self.canvas_height
        return width / float(max(1, self.engine.env.width)), height / float(max(1, self.engine.env.height)), width, height

    def update_canvas(self):
        if getattr(self, "_drawing_canvas", False):
            return
        self._drawing_canvas = True
        try:
            if self.mode == "v2" and self._v2() is not None:
                self._draw_v2_world()
            elif self.mode == "single_learner":
                self._draw_single_world()
        finally:
            self._drawing_canvas = False

    def on_canvas_click(self, event):
        if self.mode == "v2" and self._v2() is not None:
            return self.v2_canvas_click(event)
        if self.mode == "single_learner":
            return self.sl_canvas_click(event)

    def update_stats(self):
        self.lbl_tick.config(text=ui.integer(self.engine.tick_count))
        self.lbl_message.config(text=self.status_message or ("در حال اجرا" if self.is_running else "متوقف؛ دکمهٔ شروع را بزنید."))
        if self.mode == "v2":
            self.update_v2_panel()
            self.update_v2_charts()
        else:
            self.update_sl_panel()
            self.update_sl_charts()

    # -------------------------------------------------------------- brains
    def _brain_dir(self):
        from core import brain_io

        return brain_io.default_brain_dir()

    def gui_save_brain(self):
        from core import brain_io

        if self.mode == "v2":
            runner = self._v2()
            initial = os.path.basename(brain_io.new_manual_path(runner.world.level, self._brain_dir()))
            path = filedialog.asksaveasfilename(title="ذخیرهٔ مغز", initialdir=self._brain_dir(), initialfile=initial,
                                                defaultextension=".npz", filetypes=[("مغز ARTIM", "*.npz")])
            if not path:
                return
            try:
                runner.save_brain(path)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("ذخیره نشد", "مغز ذخیره نشد: %s" % exc)
                return
            self.status_message = "مغز ذخیره شد: " + ui.LRM + path + ui.LRM
        else:
            path = filedialog.asksaveasfilename(title="ذخیرهٔ حالت یادگیرنده", initialdir=self._brain_dir(),
                                                initialfile="artim_learner_%s.json" % time.strftime("%Y%m%d_%H%M%S"),
                                                defaultextension=".json", filetypes=[("حالت یادگیرنده", "*.json")])
            if not path:
                return
            if self.engine.save_snapshot(path):
                self.status_message = "حالت یادگیرنده ذخیره شد: " + ui.LRM + path + ui.LRM
            else:
                messagebox.showerror("ذخیره نشد", "ذخیره انجام نشد.")
        self.update_stats()

    def gui_load_brain(self):
        if self.mode == "v2":
            path = filedialog.askopenfilename(title="بارگذاری مغز", initialdir=self._brain_dir(),
                                              filetypes=[("مغز ARTIM", "*.npz"), ("همهٔ فایل‌ها", "*.*")])
            if path:
                self.load_brain_file(path)
        else:
            path = filedialog.askopenfilename(title="بارگذاری حالت یادگیرنده", initialdir=self._brain_dir(),
                                              filetypes=[("حالت یادگیرنده", "*.json"), ("همهٔ فایل‌ها", "*.*")])
            if path:
                if self.engine.load_snapshot(path):
                    self.status_message = "حالت یادگیرنده بارگذاری شد."
                else:
                    messagebox.showerror("بارگذاری نشد", "فایل خوانده نشد؛ جهان فعلی دست‌نخورده ماند.")
                self.update_canvas()
                self.update_stats()

    def gui_load_trained_brain(self):
        if self.mode != "v2":
            messagebox.showinfo("مغز آموزش‌دیده", "مغز آموزش‌دیده فقط برای موجود نسخهٔ ۲ همراه برنامه است.")
            return
        from core import brain_io
        from core.paths import resolve_path

        path = resolve_path(brain_io.SHIPPED_BRAIN)
        if not os.path.exists(path):
            messagebox.showerror("مغز آموزش‌دیده", "فایل مغز آموزش‌دیده کنار برنامه پیدا نشد.")
            return
        self.load_brain_file(path)

    def load_brain_file(self, path):
        """Load into the v2 organism. Never replaces anything if the file is bad."""
        from core import brain_io

        runner = self._v2()
        try:
            brain_io.autosave(runner, keep=self._autosave_keep(), tag="before_load")  # never lose the current brain silently
        except Exception:  # noqa: BLE001 - a failed safety copy must not block loading
            LOGGER.exception("could not write the safety copy before loading")
        try:
            report = runner.load_brain(path)
        except brain_io.BrainFileError as exc:
            messagebox.showerror("بارگذاری نشد", str(exc))
            self.status_message = "بارگذاری نشد؛ مغز فعلی دست‌نخورده ماند."
            self.update_stats()
            return None
        text = report.summary_fa()
        (messagebox.showinfo if report.fully_compatible else messagebox.showwarning)("مغز بارگذاری شد", text)
        self.status_message = "مغز بارگذاری شد."
        self._chart_key = None
        self.update_canvas()
        self.update_stats()
        return report

    def _autosave_keep(self):
        try:
            return max(1, int(self.engine.config.get("brain_autosave_keep", 5)))
        except (TypeError, ValueError):
            return 5

    def _autosave_interval_ms(self):
        try:
            minutes = float(self.engines["v2"].config.get("brain_autosave_minutes", 10))
        except (TypeError, ValueError, AttributeError):
            minutes = 10.0
        return int(max(0.05, minutes) * 60000)

    def autosave_now(self, tag="autosave"):
        runner = self._v2()
        if runner is None:
            return None
        from core import brain_io

        try:
            return brain_io.autosave(runner, keep=self._autosave_keep(), tag=tag)
        except Exception:  # noqa: BLE001
            LOGGER.exception("autosave failed")
            return None

    def _schedule_autosave(self):
        def tick():
            if self.autosave_now():
                self.status_message = "ذخیرهٔ خودکار مغز انجام شد."
            self._autosave_job = self.root.after(self._autosave_interval_ms(), tick)

        self._autosave_job = self.root.after(self._autosave_interval_ms(), tick)

    def on_close(self):
        self.is_running = False
        self.autosave_now(tag="close")
        self.root.destroy()

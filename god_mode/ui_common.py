"""Shared GUI helpers: Persian-safe fonts, tooltips, number formatting, charts.

Mixed Persian / Latin text is rendered badly by Tk on Windows (numbers and
brackets jump around). Rules used everywhere in this GUI:

* every value lives in its OWN label (label column + value column);
* numbers are formatted with :func:`num` (a left-to-right mark keeps the minus
  sign in front of the digits);
* no English words inside Persian sentences.
"""

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

LRM = "\u200e"
FONT_CANDIDATES = ("Vazirmatn", "Vazir", "Tahoma", "Segoe UI", "Noto Sans Arabic", "DejaVu Sans", "Arial")
APP_TITLE = "ARTIM — آزمایشگاه یک موجود زنده"

# colours shared by the map and the legend
C_ORGANISM = "#3498db"
C_FOOD = "#27ae60"
C_RICH = "#f1c40f"
C_TOXIC = "#8e44ad"
C_PREDATOR = "#c0392b"
C_STONE = "#7f8c8d"
C_WOOD = "#a0522d"
C_WALL = "#2c3e50"
C_SEED = "#d4ac0d"
C_PLANT = "#1e8449"
C_PRESENCE = "#e91e63"
C_NIGHT = "#2c3e50"


def pick_font_family(root):
    """First installed family of FONT_CANDIDATES (so Persian renders on Windows)."""
    try:
        installed = {name.lower(): name for name in tkfont.families(root)}
    except tk.TclError:
        installed = {}
    for name in FONT_CANDIDATES:
        if name.lower() in installed:
            return installed[name.lower()]
    return "TkDefaultFont"


def setup_fonts(root, size=10):
    family = pick_font_family(root)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont", "TkTooltipFont"):
        try:
            tkfont.nametofont(name).configure(family=family, size=size)
        except tk.TclError:
            pass
    try:
        tkfont.nametofont("TkFixedFont").configure(size=size)
    except tk.TclError:
        pass
    style = ttk.Style(root)
    style.configure("Title.TLabel", font=(family, size + 2, "bold"))
    style.configure("Value.TLabel", font=(family, size, "bold"))
    style.configure("Hint.TLabel", foreground="#555555", font=(family, size - 1))
    style.configure("Good.TLabel", foreground="#1e8449", font=(family, size, "bold"))
    style.configure("Warn.TLabel", foreground="#b9770e", font=(family, size, "bold"))
    style.configure("Bad.TLabel", foreground="#c0392b", font=(family, size, "bold"))
    style.configure("TNotebook.Tab", padding=(14, 5))
    return family


def num(value, digits=2, signed=False):
    """A number as text that keeps its minus sign in front (also inside RTL labels)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return LRM + "—" + LRM
    text = ("%+.*f" if signed else "%.*f") % (digits, v)
    if float(text) == 0.0:
        text = text.lstrip("+-")
    return LRM + text + LRM


def integer(value):
    try:
        return LRM + "{:,}".format(int(value)).replace(",", "٬") + LRM
    except (TypeError, ValueError):
        return LRM + "—" + LRM


class Tooltip:
    """Small hover hint."""

    def __init__(self, widget, text, delay=450):
        self.widget, self.text, self.delay = widget, text, delay
        self._after = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._hide()
        self._after = self.widget.after(self.delay, self._show)

    def _show(self):
        if self._tip is not None or not self.text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry("+%d+%d" % (x, y))
        tk.Label(self._tip, text=self.text, justify=tk.RIGHT, anchor="e", background="#ffffe0", relief=tk.SOLID,
                 borderwidth=1, wraplength=300, padx=6, pady=3).pack()

    def _hide(self, _event=None):
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


def tip(widget, text):
    Tooltip(widget, text)
    return widget


class ValueGrid:
    """Rows of (label | value): label on the right, value on the left (RTL friendly)."""

    def __init__(self, parent):
        self.frame = ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.values = {}
        self._row = 0

    def add(self, key, label, hint=None, bar=False, maximum=100.0):
        lab = ttk.Label(self.frame, text=label, anchor="e", justify=tk.RIGHT)
        lab.grid(row=self._row, column=1, sticky="e", padx=(8, 4), pady=1)
        holder = ttk.Frame(self.frame)
        holder.grid(row=self._row, column=0, sticky="ew", pady=1)
        holder.columnconfigure(0, weight=1)
        val = ttk.Label(holder, text="—", style="Value.TLabel", anchor="w")
        val.grid(row=0, column=0, sticky="w")
        entry = {"label": val, "bar": None}
        if bar:
            pb = ttk.Progressbar(holder, maximum=maximum, length=110)
            pb.grid(row=0, column=1, sticky="e", padx=(6, 0))
            entry["bar"] = pb
        self.values[key] = entry
        if hint:
            tip(lab, hint)
            tip(val, hint)
        self._row += 1
        return val

    def set(self, key, text, style=None, bar=None):
        entry = self.values[key]
        entry["label"].config(text=text)
        if style:
            entry["label"].config(style=style)
        if bar is not None and entry["bar"] is not None:
            entry["bar"]["value"] = bar


def rtl_label(parent, text, wraplength=380, style=None, **kw):
    lab = ttk.Label(parent, text=text, anchor="e", justify=tk.RIGHT, wraplength=wraplength, **kw)
    if style:
        lab.config(style=style)
    return lab


def moving_average(values, window=10):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / float(len(chunk)))
    return out


def downsample(values, limit=160):
    if len(values) <= limit:
        return list(values)
    step = len(values) / float(limit)
    return [values[min(len(values) - 1, int(i * step))] for i in range(limit)]


def nice_max(top):
    if top <= 0:
        return 1.0
    import math

    mag = 10 ** math.floor(math.log10(top))
    for m in (1, 2, 2.5, 5, 10):
        if top <= m * mag:
            return m * mag
    return 10 * mag


def draw_chart(canvas, title, series, x_label, y_label, width=330, height=180, y_max=None, family="TkDefaultFont"):
    """A small line chart with title, axes, scale ticks, axis labels and a legend.

    ``series`` = [(legend text, colour, values, dash or None), ...]
    """
    canvas.delete("all")
    left, right, top, bottom = 46, 10, 48, 38
    canvas.create_text(width - 6, 3, anchor="ne", text=title, font=(family, 10, "bold"))
    n = max((len(s[2]) for s in series), default=0)
    if n == 0:
        canvas.create_text(width / 2, height / 2, text="هنوز دادهٔ کافی نیست", fill="#888888", font=(family, 10))
        return
    top_val = y_max if y_max else nice_max(max((max(s[2]) for s in series if s[2]), default=1.0))
    pw, ph = width - left - right, height - top - bottom
    canvas.create_rectangle(left, top, left + pw, top + ph, outline="#aaaaaa")
    for frac in (0.0, 0.5, 1.0):
        y = top + ph - ph * frac
        canvas.create_line(left - 3, y, left, y, fill="#555555")
        if frac:
            canvas.create_line(left, y, left + pw, y, fill="#eeeeee")
        label = top_val * frac
        canvas.create_text(left - 5, y, anchor="e", text=("%d" % label) if top_val >= 10 else ("%.2f" % label),
                           font=(family, 8), fill="#444444")
    for k in range(0, n + 1, max(1, n // 4)):
        x = left + pw * (k / float(max(1, n - 1))) if n > 1 else left
        canvas.create_line(x, top + ph, x, top + ph + 3, fill="#555555")
        canvas.create_text(x, top + ph + 4, anchor="n", text=str(k + 1) if k < n else str(n), font=(family, 8), fill="#444444")
    canvas.create_text(left + pw / 2, height - 3, anchor="s", text=x_label, font=(family, 9))
    canvas.create_text(10, top + ph / 2, angle=90, text=y_label, font=(family, 9))
    for _label, color, values, dash in series:
        if len(values) < 1:
            continue
        pts = []
        for i, v in enumerate(values):
            x = left + (pw * i / float(max(1, len(values) - 1)))
            y = top + ph - ph * min(1.0, max(0.0, v / top_val))
            pts.extend((x, y))
        if len(pts) >= 4:
            canvas.create_line(*pts, fill=color, width=2, dash=dash)
        else:
            canvas.create_oval(pts[0] - 2, pts[1] - 2, pts[0] + 2, pts[1] + 2, fill=color, outline=color)
    # legend: coloured sample + text, right-aligned under the title
    x = width - 8
    for label, color, _values, dash in series:
        canvas.create_text(x, 34, anchor="e", text=label, font=(family, 8))
        tw = tkfont.Font(family=family, size=8).measure(label)
        canvas.create_line(x - tw - 24, 34, x - tw - 6, 34, fill=color, width=2, dash=dash)
        x -= tw + 34


class ScrollFrame(ttk.Frame):
    """A frame with a vertical scrollbar; put widgets into ``.body``."""

    def __init__(self, parent, width=420):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0)
        self.bar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _event):
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", lambda _e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind_all("<Button-5>", lambda _e: self.canvas.yview_scroll(2, "units"))

    def _unbind_wheel(self, _event):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(seq)

    def _wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120) * 2 or (-2 if event.delta > 0 else 2), "units")


def legend_swatch(parent, shape, color, text, family="TkDefaultFont"):
    """One legend entry: [text][swatch] (swatch on the right of its text)."""
    frame = ttk.Frame(parent)
    cv = tk.Canvas(frame, width=16, height=16, highlightthickness=0)
    if shape == "circle":
        cv.create_oval(2, 2, 14, 14, fill=color, outline="")
    elif shape == "triangle":
        cv.create_polygon(8, 2, 14, 14, 2, 14, fill=color, outline="black")
    elif shape == "ring":
        cv.create_oval(2, 2, 14, 14, outline=color, width=2)
    elif shape == "dashed":
        cv.create_rectangle(2, 2, 14, 14, outline=color, dash=(2, 2), width=2)
    elif shape == "dot":
        cv.create_oval(5, 5, 11, 11, fill=color, outline="")
    elif shape == "organism":
        cv.create_rectangle(2, 2, 14, 14, fill=color, outline="black", width=2)
        cv.create_line(8, 8, 14, 8, arrow=tk.LAST)
    else:
        cv.create_rectangle(2, 2, 14, 14, fill=color, outline="#444444")
    cv.pack(side=tk.RIGHT, padx=(2, 0))
    ttk.Label(frame, text=text).pack(side=tk.RIGHT)
    return frame

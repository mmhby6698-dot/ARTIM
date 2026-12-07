import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from core.engine import SimulationEngine
from god_mode.controller import GodController

class BazoShoGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("باز شو (BazoSho) — محیط شبیه‌سازی تکاملی نسخه 0.1")
        self.root.geometry("1100x700")

        self.engine = SimulationEngine()
        self.god = GodController(self.engine)

        self.is_running = False
        self.tick_delay = 200 # ms

        self._setup_ui()
        self.update_canvas()

    def _setup_ui(self):
        # Top Control Frame
        ctrl_frame = ttk.LabelFrame(self.root, text="کنترل‌های اصلی و خالق (God Mode)")
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        self.btn_start = ttk.Button(ctrl_frame, text="اجرا (Start)", command=self.start_simulation)
        self.btn_start.pack(side=tk.LEFT, padx=5, pady=5)

        self.btn_pause = ttk.Button(ctrl_frame, text="توقف (Pause)", command=self.pause_simulation)
        self.btn_pause.pack(side=tk.LEFT, padx=5, pady=5)

        self.btn_step = ttk.Button(ctrl_frame, text="قدم‌به‌قدم (Step)", command=self.step_simulation)
        self.btn_step.pack(side=tk.LEFT, padx=5, pady=5)

        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Button(ctrl_frame, text="افزودن منبع", command=self.gui_add_resource).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="افزودن موجود", command=self.gui_spawn_organism).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="تنظیم قوانین", command=self.gui_laws_window).pack(side=tk.LEFT, padx=5, pady=5)

        ttk.Separator(ctrl_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        ttk.Button(ctrl_frame, text="ذخیره جهان", command=self.gui_save).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="بارگذاری جهان", command=self.gui_load).pack(side=tk.LEFT, padx=5, pady=5)

        # Main Body: Canvas + Sidebar
        body_frame = ttk.Frame(self.root)
        body_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        # World Canvas (Left)
        canvas_frame = ttk.LabelFrame(body_frame, text="نمایش جهان شبیه‌سازی")
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas_width = 600
        self.canvas_height = 550
        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Sidebar (Right)
        sidebar = ttk.Notebook(body_frame, width=350)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)

        # Tab 1: Stats & Organisms
        tab_stats = ttk.Frame(sidebar)
        sidebar.add(tab_stats, text="وضعیت و موجودات")

        self.lbl_stats = ttk.Label(tab_stats, text="وضعیت در حال بارگذاری...", font=("Arial", 10), justify=tk.LEFT)
        self.lbl_stats.pack(anchor=tk.W, padx=10, pady=10)

        # Organisms Listbox
        list_frame = ttk.LabelFrame(tab_stats, text="فهرست موجودات فعال")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.org_listbox = tk.Listbox(list_frame, height=15)
        self.org_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.org_listbox.bind("<<ListboxSelect>>", self.on_org_select)

        org_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.org_listbox.yview)
        org_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.org_listbox.configure(yscrollcommand=org_scroll.set)

        # Tab 2: Selected Organism Details & Cognition
        tab_org = ttk.Frame(sidebar)
        sidebar.add(tab_org, text="جزئیات شناخت")

        self.lbl_org_details = ttk.Label(tab_org, text="موجودی را انتخاب کنید.", font=("Arial", 9), justify=tk.LEFT, wraplength=330)
        self.lbl_org_details.pack(anchor=tk.W, padx=10, pady=10)

    def start_simulation(self):
        if not self.is_running:
            self.is_running = True
            self.loop_simulation()

    def pause_simulation(self):
        self.is_running = False

    def step_simulation(self):
        self.engine.step()
        self.update_canvas()
        self.update_stats()

    def loop_simulation(self):
        if self.is_running:
            self.engine.step()
            self.update_canvas()
            self.update_stats()
            self.root.after(self.tick_delay, self.loop_simulation)

    def update_canvas(self):
        self.canvas.delete("all")
        w_scale = self.canvas_width / self.engine.env.width
        h_scale = self.canvas_height / self.engine.env.height

        # Draw Resources
        for pos, amount in self.engine.env.resources.items():
            x1 = pos[0] * w_scale
            y1 = pos[1] * h_scale
            x2 = x1 + w_scale * 0.8
            y2 = y1 + h_scale * 0.8
            self.canvas.create_oval(x1, y1, x2, y2, fill="green", outline="")

        # Draw Organisms
        for org in self.engine.organisms:
            if not org.alive:
                continue
            x1 = org.x * w_scale
            y1 = org.y * h_scale
            x2 = x1 + w_scale * 0.9
            y2 = y1 + h_scale * 0.9
            color = "blue" if org.energy > 50 else "orange"
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="black")

    def update_stats(self):
        alive_count = sum(1 for o in self.engine.organisms if o.alive)
        dead_count = len(self.engine.dead_organisms)
        res_count = sum(self.engine.env.resources.values())

        text = (f"شماره تیک (Tick): {self.engine.tick_count}\n"
                f"موجودات زنده: {alive_count}\n"
                f"موجودات مرده (تاریخچه): {dead_count}\n"
                f"مجموع منابع جهان: {res_count}\n"
                f"نسخه جهان: 0.1")
        self.lbl_stats.config(text=text)

        # Update Listbox
        self.org_listbox.delete(0, tk.END)
        for org in self.engine.organisms:
            if org.alive:
                self.org_listbox.insert(tk.END, f"ID: {org.id} | Gen: {org.generation} | En: {org.energy} | Age: {org.age}")

    def on_canvas_click(self, event):
        w_scale = self.canvas_width / self.engine.env.width
        h_scale = self.canvas_height / self.engine.env.height
        wx = int(event.x / w_scale)
        wy = int(event.y / h_scale)
        self.god.spawn_organism(wx, wy)
        self.update_canvas()
        self.update_stats()

    def on_org_select(self, event):
        selection = self.org_listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        alive_orgs = [o for o in self.engine.organisms if o.alive]
        if idx < len(alive_orgs):
            org = alive_orgs[idx]
            details = (f"شناسه: {org.id}\n"
                       f"نسل: {org.generation} | سن: {org.age}\n"
                       f"انرژی: {org.energy} | موقعیت: ({org.x}, {org.y})\n"
                       f"والد: {org.parent_id}\n"
                       f"تعداد گره‌های شناختی: {len(org.cognition.nodes)}\n"
                       f"تاریخچه تصمیمات اخیر: {org.history[-3:] if org.history else 'ندارد'}")
            self.lbl_org_details.config(text=details)

    def gui_add_resource(self):
        self.engine.env.spawn_resources(count=5)
        self.update_canvas()
        self.update_stats()

    def gui_spawn_organism(self):
        import random
        rx = random.randint(0, self.engine.env.width - 1)
        ry = random.randint(0, self.engine.env.height - 1)
        self.god.spawn_organism(rx, ry)
        self.update_canvas()
        self.update_stats()

    def gui_laws_window(self):
        laws_win = tk.Toplevel(self.root)
        laws_win.title("تنظیم قوانین جهان")
        laws_win.geometry("300x250")

        ttk.Label(laws_win, text="نرخ بازتولید منابع:").pack(anchor=tk.W, padx=10, pady=5)
        e_spawn = ttk.Entry(laws_win)
        e_spawn.insert(0, str(self.engine.laws.get_law("resource_spawn_rate")))
        e_spawn.pack(padx=10, pady=5)

        ttk.Label(laws_win, text="نرخ جهش (Mutation):").pack(anchor=tk.W, padx=10, pady=5)
        e_mut = ttk.Entry(laws_win)
        e_mut.insert(0, str(self.engine.laws.get_law("mutation_rate")))
        e_mut.pack(padx=10, pady=5)

        def save_laws():
            try:
                self.engine.laws.set_law("resource_spawn_rate", int(e_spawn.get()))
                self.engine.laws.set_law("mutation_rate", float(e_mut.get()))
                laws_win.destroy()
                messagebox.showinfo("موفقیت", "قوانین جهان به‌روزرسانی شد.")
            except Exception as e:
                messagebox.showerror("خطا", f"مقادیر نامعتبر: {e}")

        ttk.Button(laws_win, text="ذخیره قوانین", command=save_laws).pack(padx=10, pady=15)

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
                self.update_canvas()
                self.update_stats()
                messagebox.showinfo("موفقیت", "جهان با موفقیت بازیابی شد.")
            else:
                messagebox.showerror("خطا", "خطا در بارگذاری جهان.")

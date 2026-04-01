"""
Coffee Bean Image Labeler
─────────────────────────
GUI tool to quickly classify coffee bean images into class folders.

Usage:
    python labeler.py
    python labeler.py --source /path/to/unsorted/images
    python labeler.py --source /path/to/images --data_dir ../data

Keyboard shortcuts:
    N or 1   → NORMAL   (defect-free)
    B or 2   → BURNT    (overroasted)
    F or 3   → FRAG     (fragmented)
    Q or 4   → QUAKER   (underdeveloped)
    I or 5   → INSECT   (insect damage)
    M or 6   → MOLD     (mold damage)
    U or 7   → UNDER    (underroasted)
    S        → skip (leave in place)
    Z        → undo last move
    ← / →    → prev / next image
    Escape   → quit
"""

import argparse
import os
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# ── class definitions ──────────────────────────────────────────────────────────
CLASSES = [
    ("normal",  "N/1", "#52c27a",  "Defect-free bean"),
    ("burnt",   "B/2", "#c25252",  "Overroasted"),
    ("frag",    "F/3", "#e09052",  "Fragmented"),
    ("quaker",  "Q/4", "#c2b052",  "Underdeveloped"),
    ("insect",  "I/5", "#9052c2",  "Insect damage"),
    ("mold",    "M/6", "#52a265",  "Mold damage"),
    ("under",   "U/7", "#52b2c2",  "Underroasted"),
]
CLASS_NAMES  = [c[0] for c in CLASSES]
CLASS_COLORS = {c[0]: c[2] for c in CLASSES}

SKIP_COLOR  = "#888888"
BG_COLOR    = "#1e1e1e"
PANEL_COLOR = "#2d2d2d"
TEXT_COLOR  = "#f0f0f0"


def gather_images(folder: str) -> list[str]:
    paths = []
    for fname in sorted(os.listdir(folder)):
        if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
            paths.append(os.path.join(folder, fname))
    return paths


class Labeler(tk.Tk):
    def __init__(self, source_dir: str, data_dir: str):
        super().__init__()
        self.title("Coffee Bean Labeler")
        self.configure(bg=BG_COLOR)
        self.minsize(800, 620)

        self.source_dir = source_dir
        self.data_dir   = data_dir

        # Create one output folder per class
        self.class_dirs = {}
        for name in CLASS_NAMES:
            d = os.path.join(data_dir, name)
            os.makedirs(d, exist_ok=True)
            self.class_dirs[name] = d

        self.images: list[str] = []
        self.index   = 0
        self.labels: dict[str, str] = {}      # path -> class label or "skip"
        self.history: list[tuple[str, str, str]] = []  # (src, dst, label)
        self._photo = None

        self._build_ui()
        self._bind_keys()
        self.load_folder(source_dir)

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=PANEL_COLOR, pady=6, padx=10)
        top.pack(fill=tk.X)

        tk.Button(top, text="Open folder…", command=self._choose_folder,
                  bg="#444", fg=TEXT_COLOR, relief=tk.FLAT, padx=8).pack(side=tk.LEFT)

        self.folder_label = tk.Label(top, text="No folder loaded",
                                     bg=PANEL_COLOR, fg="#aaa", anchor="w")
        self.folder_label.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.progress_label = tk.Label(top, text="", bg=PANEL_COLOR, fg=TEXT_COLOR)
        self.progress_label.pack(side=tk.RIGHT)

        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.pbar = ttk.Progressbar(self, variable=self.progress_var,
                                    maximum=100, length=400)
        self.pbar.pack(fill=tk.X, padx=0)
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TProgressbar", troughcolor=PANEL_COLOR,
                        background="#52c27a", thickness=4)

        # Image canvas
        self.canvas = tk.Canvas(self, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Filename + status
        self.name_label = tk.Label(self, text="", bg=BG_COLOR,
                                   fg="#aaa", font=("Helvetica", 10))
        self.name_label.pack()

        self.status_label = tk.Label(self, text="", bg=BG_COLOR,
                                     fg=TEXT_COLOR, font=("Helvetica", 13, "bold"))
        self.status_label.pack(pady=(0, 4))

        # Class buttons — two rows of 4
        btn_frame = tk.Frame(self, bg=BG_COLOR, pady=6)
        btn_frame.pack()

        btn_cfg = dict(width=13, relief=tk.FLAT, font=("Helvetica", 10, "bold"),
                       padx=4, pady=7)

        for i, (name, key, color, desc) in enumerate(CLASSES):
            row, col = divmod(i, 4)
            btn = tk.Button(
                btn_frame,
                text=f"{name.upper()}  [{key}]\n{desc}",
                bg=color, fg="white",
                command=lambda n=name: self._classify(n),
                **btn_cfg,
            )
            btn.grid(row=row, column=col, padx=6, pady=3)

        # Skip button on second row, last column
        tk.Button(btn_frame, text="SKIP  [S]\n ", bg=SKIP_COLOR, fg="white",
                  command=lambda: self._classify("skip"),
                  **btn_cfg).grid(row=1, column=3, padx=6, pady=3)

        # Nav row
        nav_frame = tk.Frame(self, bg=BG_COLOR, pady=2)
        nav_frame.pack()

        nav_cfg = dict(relief=tk.FLAT, bg="#444", fg=TEXT_COLOR, padx=10, pady=4)
        tk.Button(nav_frame, text="⟵ Prev",   command=self._prev,  **nav_cfg).grid(row=0, column=0, padx=6)
        tk.Button(nav_frame, text="Undo [Z]", command=self._undo,  **nav_cfg).grid(row=0, column=1, padx=6)
        tk.Button(nav_frame, text="Next ⟶",  command=self._next,  **nav_cfg).grid(row=0, column=2, padx=6)

        # Stats bar
        self.stats_label = tk.Label(self, text="", bg=BG_COLOR, fg="#888",
                                    font=("Helvetica", 9))
        self.stats_label.pack(pady=(4, 8))

    def _bind_keys(self):
        bindings = {
            "<n>": "normal",  "<1>": "normal",
            "<b>": "burnt",   "<2>": "burnt",
            "<f>": "frag",    "<3>": "frag",
            "<q>": "quaker",  "<4>": "quaker",
            "<i>": "insect",  "<5>": "insect",
            "<m>": "mold",    "<6>": "mold",
            "<u>": "under",   "<7>": "under",
            "<s>": "skip",
        }
        for key, label in bindings.items():
            self.bind(key, lambda e, lbl=label: self._classify(lbl))

        self.bind("<z>",         lambda e: self._undo())
        self.bind("<Left>",      lambda e: self._prev())
        self.bind("<Right>",     lambda e: self._next())
        self.bind("<Escape>",    lambda e: self.destroy())
        self.bind("<Configure>", lambda e: self._redraw_image())

    # ── folder loading ─────────────────────────────────────────────────────────

    def _choose_folder(self):
        folder = filedialog.askdirectory(title="Select folder with images to label")
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder: str):
        if not os.path.isdir(folder):
            return
        self.source_dir = folder
        self.images  = gather_images(folder)
        self.index   = 0
        self.labels  = {}
        self.history = []
        self.folder_label.config(text=folder)

        if not self.images:
            messagebox.showinfo("No images", f"No supported images found in:\n{folder}")
            return

        self._show_current()

    # ── image display ──────────────────────────────────────────────────────────

    def _show_current(self):
        if not self.images:
            return

        path  = self.images[self.index]
        label = self.labels.get(path)
        fname = os.path.basename(path)

        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            self.name_label.config(text=f"Error loading: {fname} — {e}")
            return

        self._current_image = img
        self._draw_image(img)

        self.name_label.config(text=fname)
        self._update_status_badge(label)
        self._update_progress()
        self._update_stats()

    def _draw_image(self, img: Image.Image):
        cw = self.canvas.winfo_width()  or 760
        ch = self.canvas.winfo_height() or 380
        img_copy = img.copy()
        img_copy.thumbnail((cw, ch), Image.LANCZOS)

        self._photo = ImageTk.PhotoImage(img_copy)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER,
                                 image=self._photo)

    def _redraw_image(self):
        if hasattr(self, "_current_image") and self._current_image:
            self._draw_image(self._current_image)

    # ── classification ─────────────────────────────────────────────────────────

    def _classify(self, label: str):
        if not self.images:
            return

        path = self.images[self.index]
        self._undo_for(path)

        if label == "skip":
            self.labels[path] = "skip"
            self._update_status_badge("skip")
            self._update_stats()
            self._next()
            return

        dst_dir = self.class_dirs[label]
        dst     = os.path.join(dst_dir, os.path.basename(path))

        if os.path.exists(dst) and os.path.abspath(dst) != os.path.abspath(path):
            base, ext = os.path.splitext(os.path.basename(path))
            i = 1
            while os.path.exists(dst):
                dst = os.path.join(dst_dir, f"{base}_{i}{ext}")
                i += 1

        try:
            shutil.move(path, dst)
        except Exception as e:
            messagebox.showerror("Move failed", str(e))
            return

        self.labels[path] = label
        self.history.append((path, dst, label))
        self.images[self.index] = dst

        self._update_status_badge(label)
        self._update_stats()
        self._advance()

    def _advance(self):
        for i in range(self.index + 1, len(self.images)):
            if self.labels.get(self.images[i]) is None:
                self.index = i
                self._show_current()
                return
        if self.index + 1 < len(self.images):
            self.index += 1
        self._show_current()

    def _prev(self):
        if self.index > 0:
            self.index -= 1
            self._show_current()

    def _next(self):
        if self.index + 1 < len(self.images):
            self.index += 1
            self._show_current()

    # ── undo ───────────────────────────────────────────────────────────────────

    def _undo_for(self, original_path: str):
        for i, (src, dst, lbl) in enumerate(reversed(self.history)):
            if src == original_path:
                self._do_undo(len(self.history) - 1 - i)
                return

    def _undo(self):
        if not self.history:
            return   # nothing to undo — guard handles empty history safely
        self._do_undo(len(self.history) - 1)
        self._show_current()

    def _do_undo(self, history_index: int):
        src, dst, lbl = self.history[history_index]
        try:
            shutil.move(dst, src)
        except Exception as e:
            messagebox.showerror("Undo failed", str(e))
            return
        if dst in self.images:
            self.images[self.images.index(dst)] = src
        del self.labels[src]
        del self.history[history_index]

    # ── UI updates ─────────────────────────────────────────────────────────────

    def _update_status_badge(self, label: str | None):
        if label == "skip":
            self.status_label.config(text="–  SKIPPED", fg=SKIP_COLOR)
        elif label in CLASS_COLORS:
            self.status_label.config(text=f"  {label.upper()}", fg=CLASS_COLORS[label])
        else:
            self.status_label.config(text="Not yet labeled", fg="#666")

    def _update_progress(self):
        n_total = len(self.images)
        n_done  = sum(1 for v in self.labels.values() if v != "skip")
        pct = (n_done / n_total * 100) if n_total else 0
        self.progress_label.config(
            text=f"{self.index + 1} / {n_total}  ({n_done} classified)"
        )
        self.progress_var.set(pct)

    def _update_stats(self):
        counts = {name: 0 for name in CLASS_NAMES}
        n_skip = 0
        for v in self.labels.values():
            if v == "skip":
                n_skip += 1
            elif v in counts:
                counts[v] += 1

        parts = [f"{name}: {counts[name]}" for name in CLASS_NAMES]
        parts.append(f"skipped: {n_skip}")
        self.stats_label.config(text="   ".join(parts))
        self._update_progress()


def main():
    parser = argparse.ArgumentParser(description="Coffee bean image labeling tool")
    parser.add_argument("--source",   default="",
                        help="Folder containing unsorted bean images")
    parser.add_argument("--data_dir", default=os.path.join("data"),
                        help="Root output directory; class subfolders are created automatically")
    args = parser.parse_args()

    base     = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir if os.path.isabs(args.data_dir) \
               else os.path.join(base, args.data_dir)
    source_dir = args.source if args.source else base

    app = Labeler(source_dir, data_dir)
    app.mainloop()


if __name__ == "__main__":
    main()

"""
Coffee Bean Image Labeler
─────────────────────────
GUI tool to quickly classify coffee bean images into defect / good folders.

Usage:
    python labeler.py
    python labeler.py --source /path/to/unsorted/images
    python labeler.py --source /path/to/images --defect ../data/defect --good ../data/good

Keyboard shortcuts:
    D or ←   → mark as DEFECT  (moves image to defect folder)
    G or →   → mark as GOOD    (moves image to good folder)
    S        → skip image (leave in place)
    Z        → undo last move
    Q        → quit
"""

import argparse
import os
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

DEFECT_COLOR = "#e05252"
GOOD_COLOR   = "#52c27a"
SKIP_COLOR   = "#888888"
BG_COLOR     = "#1e1e1e"
PANEL_COLOR  = "#2d2d2d"
TEXT_COLOR   = "#f0f0f0"


def gather_images(folder: str) -> list[str]:
    paths = []
    for fname in sorted(os.listdir(folder)):
        if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
            paths.append(os.path.join(folder, fname))
    return paths


class Labeler(tk.Tk):
    def __init__(self, source_dir: str, defect_dir: str, good_dir: str):
        super().__init__()
        self.title("Coffee Bean Labeler")
        self.configure(bg=BG_COLOR)
        self.minsize(700, 560)

        self.source_dir = source_dir
        self.defect_dir = defect_dir
        self.good_dir   = good_dir

        os.makedirs(defect_dir, exist_ok=True)
        os.makedirs(good_dir,   exist_ok=True)

        self.images: list[str] = []
        self.index  = 0
        self.labels: dict[str, str] = {}   # path -> "defect" | "good" | "skip"
        self.history: list[tuple[str, str, str]] = []  # (src, dst, label)
        self._photo = None  # keep reference to avoid GC

        self._build_ui()
        self._bind_keys()
        self.load_folder(source_dir)

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        # Top bar: folder selector + progress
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
                        background=GOOD_COLOR, thickness=4)

        # Image canvas
        self.canvas = tk.Canvas(self, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Filename label
        self.name_label = tk.Label(self, text="", bg=BG_COLOR,
                                   fg="#aaa", font=("Helvetica", 10))
        self.name_label.pack()

        # Status badge (current label)
        self.status_label = tk.Label(self, text="", bg=BG_COLOR,
                                     fg=TEXT_COLOR, font=("Helvetica", 13, "bold"))
        self.status_label.pack(pady=(0, 4))

        # Action buttons
        btn_frame = tk.Frame(self, bg=BG_COLOR, pady=8)
        btn_frame.pack()

        btn_cfg = dict(width=14, relief=tk.FLAT, font=("Helvetica", 12, "bold"),
                       padx=6, pady=8)

        self.btn_defect = tk.Button(btn_frame, text="✗  DEFECT  [D / ←]",
                                    bg=DEFECT_COLOR, fg="white",
                                    command=lambda: self._classify("defect"),
                                    **btn_cfg)
        self.btn_defect.grid(row=0, column=0, padx=12)

        self.btn_skip = tk.Button(btn_frame, text="–  SKIP  [S]",
                                  bg=SKIP_COLOR, fg="white",
                                  command=lambda: self._classify("skip"),
                                  **btn_cfg)
        self.btn_skip.grid(row=0, column=1, padx=12)

        self.btn_good = tk.Button(btn_frame, text="✓  GOOD  [G / →]",
                                  bg=GOOD_COLOR, fg="white",
                                  command=lambda: self._classify("good"),
                                  **btn_cfg)
        self.btn_good.grid(row=0, column=2, padx=12)

        # Undo / nav row
        nav_frame = tk.Frame(self, bg=BG_COLOR, pady=2)
        nav_frame.pack()

        nav_cfg = dict(relief=tk.FLAT, bg="#444", fg=TEXT_COLOR, padx=10, pady=4)
        tk.Button(nav_frame, text="⟵ Prev", command=self._prev, **nav_cfg).grid(row=0, column=0, padx=6)
        tk.Button(nav_frame, text="Undo [Z]", command=self._undo, **nav_cfg).grid(row=0, column=1, padx=6)
        tk.Button(nav_frame, text="Next ⟶", command=self._next, **nav_cfg).grid(row=0, column=2, padx=6)

        # Stats bar
        self.stats_label = tk.Label(self, text="", bg=BG_COLOR, fg="#888",
                                    font=("Helvetica", 10))
        self.stats_label.pack(pady=(4, 8))

    def _bind_keys(self):
        self.bind("<d>",         lambda e: self._classify("defect"))
        self.bind("<Left>",      lambda e: self._classify("defect"))
        self.bind("<g>",         lambda e: self._classify("good"))
        self.bind("<Right>",     lambda e: self._classify("good"))
        self.bind("<s>",         lambda e: self._classify("skip"))
        self.bind("<z>",         lambda e: self._undo())
        self.bind("<q>",         lambda e: self.destroy())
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
        self.images = gather_images(folder)
        self.index  = 0
        self.labels = {}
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

        # Load and scale image to fit canvas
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
        cw = self.canvas.winfo_width()  or 660
        ch = self.canvas.winfo_height() or 400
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

        # Undo a previous move for this image before re-classifying
        self._undo_for(path)

        if label == "skip":
            self.labels[path] = "skip"
            self._update_status_badge("skip")
            self._update_stats()
            self._next()
            return

        dst_dir = self.defect_dir if label == "defect" else self.good_dir
        dst     = os.path.join(dst_dir, os.path.basename(path))

        # Avoid collision: append suffix if filename exists in dst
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
        # Update path in list to reflect new location
        self.images[self.index] = dst

        self._update_status_badge(label)
        self._update_stats()
        self._advance()

    def _advance(self):
        """Move to next unlabeled image, or next in sequence."""
        # Try to find next unlabeled image after current index
        for i in range(self.index + 1, len(self.images)):
            if self.labels.get(self.images[i]) is None:
                self.index = i
                self._show_current()
                return
        # All remaining images labeled — go to next index if possible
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
        """Undo the move of a specific original path if it's in history."""
        for i, (src, dst, lbl) in enumerate(reversed(self.history)):
            if src == original_path:
                rev_i = len(self.history) - 1 - i
                self._do_undo(rev_i)
                return

    def _undo(self):
        if not self.history:
            return
        self._do_undo(len(self.history) - 1)
        self._show_current()

    def _do_undo(self, history_index: int):
        src, dst, lbl = self.history[history_index]
        try:
            shutil.move(dst, src)
        except Exception as e:
            messagebox.showerror("Undo failed", str(e))
            return
        # Restore path in images list
        if dst in self.images:
            self.images[self.images.index(dst)] = src
        del self.labels[src]
        del self.history[history_index]

    # ── UI updates ─────────────────────────────────────────────────────────────

    def _update_status_badge(self, label: str | None):
        if label == "defect":
            self.status_label.config(text="✗  DEFECT", fg=DEFECT_COLOR)
        elif label == "good":
            self.status_label.config(text="✓  GOOD", fg=GOOD_COLOR)
        elif label == "skip":
            self.status_label.config(text="–  SKIPPED", fg=SKIP_COLOR)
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
        n_defect = sum(1 for v in self.labels.values() if v == "defect")
        n_good   = sum(1 for v in self.labels.values() if v == "good")
        n_skip   = sum(1 for v in self.labels.values() if v == "skip")
        self.stats_label.config(
            text=f"defect: {n_defect}   good: {n_good}   skipped: {n_skip}"
        )
        self._update_progress()


def main():
    parser = argparse.ArgumentParser(description="Coffee bean image labeling tool")
    parser.add_argument("--source",  default="",
                        help="Folder containing unsorted bean images")
    parser.add_argument("--defect",  default=os.path.join("data", "defect"),
                        help="Destination folder for defective beans")
    parser.add_argument("--good",    default=os.path.join("data", "good"),
                        help="Destination folder for good beans")
    args = parser.parse_args()

    # Resolve relative paths to the script's directory
    base = os.path.dirname(os.path.abspath(__file__))
    defect_dir = args.defect if os.path.isabs(args.defect) else os.path.join(base, args.defect)
    good_dir   = args.good   if os.path.isabs(args.good)   else os.path.join(base, args.good)
    source_dir = args.source if args.source else base

    app = Labeler(source_dir, defect_dir, good_dir)
    app.mainloop()


if __name__ == "__main__":
    main()

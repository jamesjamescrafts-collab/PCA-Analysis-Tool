"""
gui.py
------
Tkinter front-end for the PCA tool.

Workflow:
  1. Load a CSV.
  2. (Optional) pick a label column for coloring.
  3. Choose how to isolate high-variability variables (top-K or threshold).
  4. Run PCA and view the scree plot and 2D/3D score scatter in tabs.
  5. Optionally export results to HDF5 / PNGs.

Run:  python gui.py
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)

from . import core, plots  # noqa: E402


class PCAApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PCA Analysis Tool")
        self.geometry("1000x720")
        self.minsize(860, 620)

        self.df = None
        self.csv_path = None
        self.result = None

        self._build_controls()
        self._build_plot_area()
        self._set_status("Load a CSV to begin.")

    # ------------------------------------------------------------------ UI
    def _build_controls(self):
        bar = ttk.Frame(self, padding=10)
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(bar, text="Load CSV…", command=self.on_load).grid(
            row=0, column=0, padx=4, pady=2, sticky="w"
        )

        ttk.Label(bar, text="Label column:").grid(row=0, column=1, padx=(16, 4))
        self.label_var = tk.StringVar(value="(none)")
        self.label_menu = ttk.Combobox(
            bar, textvariable=self.label_var, width=18, state="readonly", values=["(none)"]
        )
        self.label_menu.grid(row=0, column=2, padx=4)

        # Feature-selection mode.
        ttk.Label(bar, text="Isolate by:").grid(row=0, column=3, padx=(16, 4))
        self.mode_var = tk.StringVar(value="top_k")
        ttk.Radiobutton(bar, text="Top-K most variable", variable=self.mode_var,
                        value="top_k").grid(row=0, column=4, padx=2)
        ttk.Radiobutton(bar, text="Variance ≥ threshold", variable=self.mode_var,
                        value="threshold").grid(row=0, column=5, padx=2)

        ttk.Label(bar, text="K:").grid(row=1, column=1, padx=4, pady=(6, 0), sticky="e")
        self.topk_var = tk.StringVar(value="10")
        ttk.Entry(bar, textvariable=self.topk_var, width=8).grid(
            row=1, column=2, pady=(6, 0), sticky="w"
        )

        ttk.Label(bar, text="Threshold:").grid(row=1, column=3, padx=4, pady=(6, 0), sticky="e")
        self.thresh_var = tk.StringVar(value="1.0")
        ttk.Entry(bar, textvariable=self.thresh_var, width=8).grid(
            row=1, column=4, pady=(6, 0), sticky="w"
        )

        self.standardize_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Standardize", variable=self.standardize_var).grid(
            row=1, column=5, pady=(6, 0)
        )

        ttk.Button(bar, text="Run PCA", command=self.on_run).grid(
            row=0, column=6, rowspan=2, padx=(20, 4), ipadx=8, ipady=6
        )
        ttk.Button(bar, text="Export…", command=self.on_export).grid(
            row=0, column=7, rowspan=2, padx=4, ipadx=4, ipady=6
        )

    def _build_plot_area(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        self.tabs = {}
        for name in ("Scree", "Scatter 2D", "Scatter 3D", "Variance ranking"):
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=name)
            self.tabs[name] = frame

        self.status = ttk.Label(self, anchor="w", relief=tk.SUNKEN, padding=4)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _set_status(self, msg: str):
        self.status.config(text=msg)
        self.update_idletasks()

    # ------------------------------------------------------------- actions
    def on_load(self):
        path = filedialog.askopenfilename(
            title="Select CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self.df = core.load_csv(path)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        self.csv_path = path
        nums = core.numeric_columns(self.df)
        self.label_menu["values"] = ["(none)"] + self.df.columns.tolist()
        self.label_var.set("(none)")
        self._set_status(
            f"Loaded {os.path.basename(path)} — {self.df.shape[0]} rows, "
            f"{self.df.shape[1]} cols ({len(nums)} numeric)."
        )

    def on_run(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load a CSV first.")
            return
        # Run off the UI thread so the window stays responsive on big files.
        threading.Thread(target=self._run_pca, daemon=True).start()

    def _run_pca(self):
        try:
            self._set_status("Running PCA…")
            label = self.label_var.get()
            label = None if label == "(none)" else label

            feats = core.numeric_columns(self.df)
            if label and label in feats:
                feats.remove(label)

            if self.mode_var.get() == "top_k":
                top_k = int(self.topk_var.get())
                threshold = None
            else:
                top_k = None
                threshold = float(self.thresh_var.get())

            selected, ranking = core.select_high_variability(
                self.df, top_k=top_k, variance_threshold=threshold, features=feats
            )
            result = core.run_pca(
                self.df,
                selected,
                standardize=self.standardize_var.get(),
                label_column=label,
                feature_variances=ranking,
            )
            self.result = result
            self.after(0, self._render_all)
            self.after(
                0,
                lambda: self._set_status(
                    f"PCA complete — {len(selected)} variables, "
                    f"{result.components_kept} components. "
                    f"PC1+PC2 explain "
                    f"{result.cumulative_variance_ratio[min(1, result.components_kept-1)]*100:.1f}%."
                    f"  ·  Tip: in 2D click a point to hide it (click again to restore); "
                    f"in 3D click a legend entry to toggle a group."
                ),
            )
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("PCA failed", str(exc)))
            self.after(0, lambda: self._set_status("PCA failed."))

    # ------------------------------------------------------------ rendering
    def _clear_tab(self, name):
        for w in self.tabs[name].winfo_children():
            w.destroy()

    def _embed(self, name, fig):
        self._clear_tab(name)
        canvas = FigureCanvasTkAgg(fig, master=self.tabs[name])
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, self.tabs[name])
        toolbar.update()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        # Wire interactive point toggling: per-point ghosting in 2D, legend
        # group toggling in 3D. No-op for figures without groups (e.g. scree).
        plots.enable_point_toggle(fig)

    def _render_all(self):
        r = self.result
        self._embed("Scree", plots.scree_figure(r))
        self._embed("Scatter 2D", plots.score_scatter_2d(r))

        if r.components_kept >= 3:
            self._embed("Scatter 3D", plots.score_scatter_3d(r))
        else:
            self._clear_tab("Scatter 3D")
            ttk.Label(
                self.tabs["Scatter 3D"],
                text="Need ≥ 3 components for a 3D scatter.",
                padding=20,
            ).pack()

        self._render_ranking(r)

    def _render_ranking(self, r):
        self._clear_tab("Variance ranking")
        frame = self.tabs["Variance ranking"]
        cols = ("rank", "variable", "variability", "used")
        tree = ttk.Treeview(frame, columns=cols, show="headings")
        for c, w in zip(cols, (60, 240, 140, 80)):
            tree.heading(c, text=c.title())
            tree.column(c, width=w, anchor="center")
        used = set(r.selected_features)
        for i, (name, val) in enumerate(r.feature_variances.items(), start=1):
            tree.insert(
                "", tk.END,
                values=(i, name, f"{val:.4g}", "yes" if name in used else ""),
            )
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    # -------------------------------------------------------------- export
    def on_export(self):
        if self.result is None:
            messagebox.showinfo("Nothing to export", "Run PCA first.")
            return
        out_dir = filedialog.askdirectory(title="Choose export folder")
        if not out_dir:
            return
        try:
            paths = plots.save_all(self.result, out_dir, prefix="pca")
            msg = "Saved PNGs:\n" + "\n".join(os.path.basename(p) for p in paths)
            if core.HDF5_AVAILABLE:
                h5 = os.path.join(out_dir, "pca_results.h5")
                core.save_hdf5(self.result, h5)
                msg += "\n\nSaved HDF5: pca_results.h5"
            else:
                msg += "\n\n(h5py not installed — HDF5 export skipped.)"
            messagebox.showinfo("Export complete", msg)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))


def main():
    PCAApp().mainloop()


if __name__ == "__main__":
    main()

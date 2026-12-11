"""FMCW EduSim desktop application (tkinter + matplotlib). SYNTHETIC - educational simulator; not a measurement.

Run from the workspace with the .venv Python (or as the frozen FMCW_EduSim.exe built by build_exe.ps1):

    .\\.venv\\Scripts\\python.exe apps\\edusim_desktop\\edusim_desktop.py            # open the GUI
    ... edusim_desktop.py --version [--out FILE]      # app + fmcwsim version and source fingerprint
    ... edusim_desktop.py --selftest OUT.json         # every preset / tab headless, sha256 of every plotted array
    ... edusim_desktop.py --smoke [--out FILE]        # open the window, render each tab once, close; exit 0 = OK
    ... edusim_desktop.py --compare A.json B.json     # compare two selftest reports (exe vs .venv); exit 0 = equal

All numbers come from the adapter fmcwsim.edusim (no equation in this application). The GUI computes in a worker
thread (busy indicator), draws in the Tk main thread, shows adapter / engine refusals as refusals (dialog), and shows
instruments that the adapter does not dispatch yet as NOT EVALUATED "not available in this build".
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path


def _setup_path():
    """Make `fmcwsim` (workspace root) and desktop_model (this folder) importable when run from source."""
    here = Path(__file__).resolve().parent
    if not getattr(sys, "frozen", False):
        root = here.parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_setup_path()
import desktop_model as M  # noqa: E402


def _emit(text, out=None):
    """Print (a windowed frozen exe has no console: sys.stdout is None) and optionally write to a file."""
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    if sys.stdout is not None:
        try:
            print(text.encode("ascii", "replace").decode("ascii"))
        except (OSError, ValueError):
            pass


class _SmokeLog(list):
    """The smoke log; every entry is also written at once to stderr (one JSON line, flushed) so that a hang or a crash
    of the frozen executable still leaves the last completed step visible."""

    def append(self, item):
        super().append(item)
        if sys.stderr is not None:
            try:
                import json
                sys.stderr.write("SMOKE " + json.dumps(item, default=str) + "\n")
                sys.stderr.flush()
            except (OSError, ValueError):
                pass


# ================================================================================================= GUI
class App:
    """Main window: preset + parameter panel (left), instrument tabs (figure + evidence / contract text), status bar,
    credits footer, Help -> About."""

    POLL_MS = 80

    def __init__(self, smoke=False, smoke_timeout_s=240.0):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.tk, self.ttk = tk, ttk
        self.E = M.adapter()
        self.smoke = smoke
        self.smoke_timeout_s = float(smoke_timeout_s)
        self.smoke_log = _SmokeLog()
        self.exit_code = 0
        self.busy = False
        self.queue = queue.Queue()
        self.tabs = M.tabs_for(self.E)
        self.outcomes = {}

        self.root = tk.Tk()
        self.root.title(M.APP_TITLE)
        self.root.geometry("1280x860")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._menu()

        # status bar + credits footer (bottom), then the body
        bottom = ttk.Frame(self.root)
        bottom.pack(side="bottom", fill="x")
        self.footer = ttk.Label(bottom, text=M.about_text(self.E), justify="left", foreground="#444444",
                                font=("TkDefaultFont", 8))
        self.footer.pack(side="bottom", anchor="w", padx=6, pady=(0, 4))
        bar = ttk.Frame(bottom, relief="sunken")
        bar.pack(side="bottom", fill="x")
        ttk.Label(bar, text=M.STATUS_BAR_TEXT, font=("TkDefaultFont", 9, "bold")).pack(side="left", padx=6)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=140)
        self.progress.pack(side="right", padx=6, pady=2)
        self.status = tk.StringVar(value="ready")
        ttk.Label(bar, textvariable=self.status).pack(side="right", padx=6)

        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(side="top", fill="both", expand=True)
        left = ttk.Frame(body, padding=6)
        right = ttk.Frame(body)
        body.add(left, weight=0)
        body.add(right, weight=1)

        # ---- parameter panel
        ttk.Label(left, text="Scenario (EXAMPLE)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.vars = {}
        self.common_frame = ttk.Frame(left)
        self.common_frame.pack(fill="x", pady=4)
        self._build_controls(self.common_frame, M.common_controls(self.E))
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="Instrument options", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.inst_frame = ttk.Frame(left)
        self.inst_frame.pack(fill="x", pady=4)
        self.run_button = ttk.Button(left, text="Run instrument", command=self.run_current)
        self.run_button.pack(fill="x", pady=(10, 2))
        ttk.Button(left, text="Reset to preset", command=self.reset_to_preset).pack(fill="x", pady=2)
        ttk.Label(left, text="Values are EXAMPLES; laboratory values\nare UNKNOWN. Refusals come from the\n"
                             "adapter / engine unchanged.", foreground="#555555", justify="left").pack(
            anchor="w", pady=8)
        self.reset_to_preset()
        self.vars["preset"].trace_add("write", lambda *_: self.reset_to_preset())

        # ---- instrument tabs
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self.widgets = {}
        for tab in self.tabs:
            frame = ttk.Frame(self.nb)
            self.nb.add(frame, text=tab.title)
            head = ttk.Label(frame, text=f"{tab.question}", wraplength=900, justify="left")
            head.pack(side="top", anchor="w", padx=6, pady=(4, 0))
            avail = M.is_available(tab, self.E)
            state = ttk.Label(frame, text="not computed yet - press Run" if avail
                              else f"{M.NOT_EVALUATED} - {M.NOT_AVAILABLE}", foreground="#aa5500")
            state.pack(side="top", anchor="w", padx=6)
            paned = ttk.Panedwindow(frame, orient="vertical")
            paned.pack(fill="both", expand=True)
            figframe = ttk.Frame(paned)
            txtframe = ttk.Frame(paned)
            paned.add(figframe, weight=3)
            paned.add(txtframe, weight=1)
            fig = Figure(figsize=(9.0, 6.0), dpi=90)
            canvas = FigureCanvasTkAgg(fig, master=figframe)
            NavigationToolbar2Tk(canvas, figframe).update()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            text = tk.Text(txtframe, height=10, wrap="word", font=("Consolas", 9))
            sb = ttk.Scrollbar(txtframe, command=text.yview)
            text.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            text.pack(fill="both", expand=True)
            self.widgets[tab.key] = {"frame": frame, "fig": fig, "canvas": canvas, "text": text, "state": state}
            if not avail:
                self._show_unavailable(tab, M.Outcome(tab.key, M.UNAVAILABLE, None, M.unavailable_message(tab, self.E)))
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_tab_changed())
        self._rebuild_instrument_controls()
        self.root.after(self.POLL_MS, self._poll)

    # ---------------------------------------------------------------- menus / about
    def _menu(self):
        tk = self.tk
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Run current instrument", command=self.run_current)
        f.add_separator()
        f.add_command(label="Exit", command=self._close)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="About", command=self.about)
        m.add_cascade(label="Help", menu=h)
        self.root.config(menu=m)

    def about(self):
        """About dialog: the EXACT edusim.COPYRIGHT_NOTICE text (read-only), a clickable mailto link, versions."""
        tk, ttk = self.tk, self.ttk
        top = tk.Toplevel(self.root)
        top.title("About FMCW EduSim")
        top.transient(self.root)
        ttk.Label(top, text=f"{M.APP_NAME} {M.APP_VERSION}  [{M.LABEL}]", font=("TkDefaultFont", 11, "bold")).pack(
            anchor="w", padx=12, pady=(12, 4))
        ttk.Label(top, text=M.STATUS_BAR_TEXT).pack(anchor="w", padx=12)
        notice = M.about_text(self.E)
        txt = tk.Text(top, height=notice.count("\n") + 1, width=max(len(s) for s in notice.split("\n")) + 2,
                      wrap="none", relief="flat", background=top.cget("background"))
        txt.insert("1.0", notice)
        txt.configure(state="disabled")
        txt.pack(anchor="w", padx=12, pady=8)
        self.about_notice_widget = txt
        link = tk.Label(top, text=M.mail_address(self.E), fg="blue", cursor="hand2",
                        font=("TkDefaultFont", 10, "underline"))
        link.pack(anchor="w", padx=12)
        link.bind("<Button-1>", lambda _e: self._open_mail())
        try:
            fp = M.version_info()["fingerprint"]
        except Exception as exc:                                   # informative only
            fp = f"UNKNOWN ({type(exc).__name__})"
        ttk.Label(top, text=f"fmcwsim source fingerprint: {fp}", font=("TkDefaultFont", 8)).pack(
            anchor="w", padx=12, pady=(8, 0))
        ttk.Button(top, text="Close", command=top.destroy).pack(pady=12)
        self.about_window = top
        return top

    def _open_mail(self):
        import webbrowser
        webbrowser.open(M.mailto_url(self.E))

    # ---------------------------------------------------------------- controls
    def _build_controls(self, parent, specs):
        tk, ttk = self.tk, self.ttk
        for c in specs:
            row = ttk.Frame(parent)
            row.pack(fill="x", pady=1)
            unit = f" [{c.unit}]" if c.unit else ""
            ttk.Label(row, text=f"{c.name}{unit}", width=16).pack(side="left")
            var = self.vars.get(c.name) or tk.StringVar()
            self.vars[c.name] = var
            if c.widget == "choice":
                w = ttk.Combobox(row, textvariable=var, values=[str(o) for o in c.options], state="readonly",
                                 width=30)
            else:
                w = ttk.Entry(row, textvariable=var, width=32)
            w.pack(side="left", fill="x", expand=True)
            if c.name == "preset":
                self.preset_box = w                  # its values are replaced per view (presets_for)
            if c.help:
                ttk.Label(parent, text=f"   {c.help}", foreground="#666666", font=("TkDefaultFont", 8)).pack(
                    anchor="w")
        if "preset" in self.vars and not self.vars["preset"].get():
            self.vars["preset"].set(self.E.PRESET_NAMES[0])

    def current_view(self):
        """The selected view (adapter instrument) of the current tab, or None (tab not available)."""
        tab = self.current_tab()
        views = M.tab_views(tab, self.E)
        v = self.vars["view"].get() if "view" in self.vars else ""
        return v if v in views else (views[0] if views else None)

    def _sync_presets(self):
        """Offer only the presets that serve the current view (edusim.instrument_presets); keep the chosen preset if
        it serves the view, else select the first one (which resets the panel through the preset trace)."""
        names = M.presets_for(self.current_view(), self.E)
        if getattr(self, "preset_box", None) is not None:
            self.preset_box.configure(values=list(names))
        if names and self.vars["preset"].get() not in names:
            self.vars["preset"].set(names[0])

    def current_tab(self):
        try:
            idx = self.nb.index(self.nb.select())
        except Exception:
            idx = 0
        return self.tabs[idx]

    def _on_tab_changed(self):
        views = M.tab_views(self.current_tab(), self.E)
        if "view" in self.vars and self.vars["view"].get() != (views[0] if views else ""):
            self.vars["view"].set(views[0] if views else "")
        self._rebuild_instrument_controls()

    def _on_view_changed(self):
        self._rebuild_instrument_controls()

    def _rebuild_instrument_controls(self):
        for w in self.inst_frame.winfo_children():
            w.destroy()
        tab = self.current_tab()
        views = M.tab_views(tab, self.E)
        if len(views) > 1:
            row = self.ttk.Frame(self.inst_frame)
            row.pack(fill="x", pady=1)
            self.ttk.Label(row, text="view", width=16).pack(side="left")
            if "view" not in self.vars:
                self.vars["view"] = self.tk.StringVar()
                self.vars["view"].trace_add("write", lambda *_: self.root.after_idle(self._on_view_changed))
            box = self.ttk.Combobox(row, textvariable=self.vars["view"], values=list(views), state="readonly",
                                    width=30)
            box.pack(side="left")
        if views and "view" in self.vars and self.vars["view"].get() not in views:
            self.vars["view"].set(views[0])
            return                                  # the view trace rebuilds the panel (once: the value is valid)
        inst = self.current_view()
        self._sync_presets()
        specs = M.instrument_controls(inst, self.E)
        if inst is None:
            self.ttk.Label(self.inst_frame, text=f"{M.NOT_EVALUATED}: {M.NOT_AVAILABLE}").pack(anchor="w")
        elif not specs and tab.source != "display_dft":
            self.ttk.Label(self.inst_frame, text="(no options)").pack(anchor="w")
        defaults = M.default_raw_controls(self.vars["preset"].get(), inst, self.E) if inst else {}
        for c in specs:
            self.vars.pop(c.name, None)
        self._build_controls(self.inst_frame, specs)
        for c in specs:
            self.vars[c.name].set(defaults.get(c.name, ""))
        if tab.source == "display_dft":
            for n, opts in M.DISPLAY_DFT_CONTROLS:
                row = self.ttk.Frame(self.inst_frame)
                row.pack(fill="x", pady=1)
                self.ttk.Label(row, text=n, width=16).pack(side="left")
                var = self.vars.get(n) or self.tk.StringVar(value=opts[0])
                self.vars[n] = var
                self.ttk.Combobox(row, textvariable=var, values=list(opts), state="readonly", width=30).pack(
                    side="left")

    def reset_to_preset(self):
        name = self.vars["preset"].get()
        if not name:
            return
        inst = self.current_view() if hasattr(self, "nb") else None
        if inst is not None and name not in M.presets_for(inst, self.E):
            return                                  # _sync_presets selects a serving preset
        d = M.default_raw_controls(name, inst, self.E)
        for k, v in d.items():
            if k not in ("preset", "view") and k in self.vars:
                self.vars[k].set(v)

    def raw_controls(self):
        return {k: v.get() for k, v in self.vars.items()}

    # ---------------------------------------------------------------- computation (worker thread)
    def run_current(self):
        self.run_tab(self.current_tab())

    def run_tab(self, tab, raw=None):
        if self.busy:
            self.status.set("busy - wait for the running computation")
            return False
        raw = self.raw_controls() if raw is None else raw
        self.busy = True
        self.run_button.state(["disabled"])
        self.progress.start(12)
        self.status.set(f"computing {tab.title} ...")
        threading.Thread(target=self._work, args=(tab, raw), daemon=True).start()
        return True

    def _work(self, tab, raw):
        try:
            out = M.compute(tab, raw, self.E)
        except Exception as exc:                                    # compute() catches; this is a last resort
            out = M.Outcome(tab.key, M.FAILED, None, f"{type(exc).__name__}: {exc}")
        self.queue.put((tab, out))

    def _poll(self):
        try:
            while True:
                tab, out = self.queue.get_nowait()
                self._finish(tab, out)
        except queue.Empty:
            pass
        if self.root is not None:
            self.root.after(self.POLL_MS, self._poll)

    def _finish(self, tab, out):
        self.busy = False
        self.progress.stop()
        self.run_button.state(["!disabled"])
        self.outcomes[tab.key] = out
        try:
            if out.state == M.OK:
                self._show_result(tab, out)
                self.status.set(f"{tab.title}: done in {out.elapsed_s:.1f} s")
            elif out.state == M.UNAVAILABLE:
                self._show_unavailable(tab, out)
                self.status.set(f"{tab.title}: {M.NOT_AVAILABLE}")
            else:
                self._show_text(tab, M.outcome_text(tab, out, self.E))
                self.status.set(f"{tab.title}: {'refused' if out.state == M.REFUSED else 'error'}")
                self._dialog("Refused by the adapter / engine" if out.state == M.REFUSED else "Error", out.message)
        except Exception as exc:                                    # drawing failure: reported, never hidden
            out.state, out.message = M.FAILED, f"display failed: {type(exc).__name__}: {exc}"
            self._dialog("Error", out.message + "\n" + traceback.format_exc(limit=3))
        if self.smoke:
            n_axes = len(self.widgets[tab.key]["fig"].axes)
            self.smoke_log.append({"tab": tab.key, "state": out.state, "message": out.message[:300],
                                   "elapsed_s": round(out.elapsed_s, 3), "axes_drawn": n_axes})
            if out.state == M.OK and n_axes == 0:
                self.exit_code = 1
            if self.root is not None:
                self.root.after(50, self._smoke_next)

    def _dialog(self, title, message):
        if self.smoke:
            self.smoke_log.append({"dialog": title, "message": message[:300]})
            return
        from tkinter import messagebox
        messagebox.showerror(title, message, parent=self.root)

    # ---------------------------------------------------------------- display
    def _show_text(self, tab, text):
        t = self.widgets[tab.key]["text"]
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("1.0", text)
        t.configure(state="disabled")

    def _show_result(self, tab, out):
        w = self.widgets[tab.key]
        fig = w["fig"]
        fig.clear()
        self.E.plot(out.result, fig=fig)
        w["canvas"].draw()
        statuses = M.evidence_summary(out.result)
        w["state"].configure(text="Evidence shown: " + " | ".join(statuses), foreground="#225522")
        self._show_text(tab, M.outcome_text(tab, out, self.E))

    def _show_unavailable(self, tab, out):
        w = self.widgets[tab.key]
        fig = w["fig"]
        fig.clear()
        ax = fig.add_subplot(1, 1, 1)
        ax.set_axis_off()
        ax.text(0.5, 0.6, f"{M.NOT_EVALUATED}\n{M.NOT_AVAILABLE}", ha="center", va="center", fontsize=16,
                color="#aa5500", transform=ax.transAxes)
        ax.text(0.5, 0.3, f"[{M.LABEL}] no result is produced; nothing is plotted", ha="center", va="center",
                fontsize=10, transform=ax.transAxes)
        w["canvas"].draw()
        w["state"].configure(text=f"{M.NOT_EVALUATED} - {M.NOT_AVAILABLE}", foreground="#aa5500")
        self._show_text(tab, M.outcome_text(tab, out, self.E))

    # ---------------------------------------------------------------- smoke mode
    def start_smoke(self):
        # every tab once, and every further runnable view of a multi-view tab once (first serving preset)
        self._smoke_queue = [(i, v) for i, t in enumerate(self.tabs) for v in (M.tab_views(t, self.E) or (None,))]
        self._smoke_t0 = time.perf_counter()
        self.root.after(int(self.smoke_timeout_s * 1000), self._smoke_timeout)
        self.root.after(300, self._smoke_about)

    def _smoke_about(self):
        try:
            top = self.about()
            txt = self.about_notice_widget.get("1.0", "end-1c")
            ok = txt == M.about_text(self.E)
            self.smoke_log.append({"about": "opened", "notice_exact": ok})
            if not ok:
                self.exit_code = 1
            top.destroy()
        except Exception as exc:
            self.smoke_log.append({"about": f"failed: {type(exc).__name__}: {exc}"})
            self.exit_code = 1
        self.root.after(100, self._smoke_next)

    def _smoke_next(self):
        if not self._smoke_queue:
            bad = [r for r in self.smoke_log if r.get("state") in (M.REFUSED, M.FAILED) or "dialog" in r]
            if bad:
                self.exit_code = 1
            self.smoke_log.append({"done": True, "elapsed_s": round(time.perf_counter() - self._smoke_t0, 1),
                                   "exit_code": self.exit_code})
            self.root.after(500, self._close)
            return
        i, view = self._smoke_queue.pop(0)
        tab = self.tabs[i]
        self.nb.select(i)
        self.root.update()                          # tab-changed event: view, preset list and panel rebuilt
        if view is not None and "view" in self.vars and self.vars["view"].get() != view:
            self.vars["view"].set(view)
            self.root.update()
        raw = self.raw_controls()                   # the panel exactly as the GUI built it
        if view is not None and self.current_view() != view:
            self.smoke_log.append({"tab": tab.key, "view": view, "state": M.FAILED,
                                   "message": f"panel shows view {self.current_view()!r}"})
            self.exit_code = 1
        self.smoke_log.append({"tab": tab.key, "view": view, "panel_preset": raw.get("preset")})
        self.run_tab(tab, raw)

    def _smoke_timeout(self):
        if self.root is None:
            return
        self.smoke_log.append({"timeout_s": self.smoke_timeout_s})
        self.exit_code = 2
        self._close()

    def _close(self):
        if self.root is not None:
            r, self.root = self.root, None
            try:
                r.quit()
                r.destroy()
            except Exception:
                pass

    def mainloop(self):
        self.root.mainloop()
        return self.exit_code


# ================================================================================================= CLI
def _parser():
    p = argparse.ArgumentParser(prog=M.APP_NAME, description="FMCW EduSim desktop application (SYNTHETIC).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--version", action="store_true", help="print app / fmcwsim versions and the source fingerprint")
    g.add_argument("--selftest", metavar="OUT_JSON", help="run every preset / tab headless and write the report")
    g.add_argument("--smoke", action="store_true", help="open the window, render each tab once, close; exit 0 = OK")
    g.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"), help="compare two selftest reports")
    p.add_argument("--out", metavar="FILE", help="also write the --version / --smoke / --compare text to FILE")
    p.add_argument("--preset", action="append", default=None, help="(selftest) restrict to this preset; repeatable")
    p.add_argument("--smoke-timeout", type=float, default=240.0, help="(smoke) watchdog in seconds")
    return p


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    if a.version:
        _emit(M.version_text(), a.out)
        return 0
    if a.selftest:
        rep = M.selftest(presets=a.preset,
                         progress=lambda r: _emit(f"  {str(r['preset']):<32} {r['tab']:<15} {str(r['view']):<23} "
                                                  f"{r['state']:<14} {r['elapsed_s']:.2f} s"))
        M.write_json(rep, a.selftest)
        _emit(f"selftest: {rep['n_records']} records, {rep['n_ok']} ok, {rep['n_not_available']} not available, "
              f"{rep['n_failed']} refused/failed -> {a.selftest}")
        return 0 if rep["n_failed"] == 0 and rep["n_ok"] > 0 else 1
    if a.compare:
        import json
        ra = json.loads(Path(a.compare[0]).read_text(encoding="utf-8"))
        rb = json.loads(Path(a.compare[1]).read_text(encoding="utf-8"))
        diffs = M.compare_selftests(ra, rb)
        _emit("IDENTICAL" if not diffs else "DIFFERENT\n" + "\n".join(diffs), a.out)
        return 0 if not diffs else 1
    app = App(smoke=a.smoke, smoke_timeout_s=a.smoke_timeout)
    if a.smoke:
        def _hard_watchdog():                       # last resort if the Tk loop itself is stuck: log, exit code 3
            import json
            _emit(json.dumps({"smoke": list(app.smoke_log), "exit_code": 3, "watchdog": "Tk loop unresponsive"},
                             indent=1, default=str), a.out)
            os._exit(3)
        dog = threading.Timer(a.smoke_timeout + 30.0, _hard_watchdog)
        dog.daemon = True
        dog.start()
        app.start_smoke()
    rc = app.mainloop()
    if a.smoke:
        import json
        text = json.dumps({"smoke": app.smoke_log, "exit_code": rc}, indent=1)
        _emit(text, a.out)
    return rc


if __name__ == "__main__":
    sys.exit(main())

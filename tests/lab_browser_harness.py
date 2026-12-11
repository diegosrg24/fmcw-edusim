"""Real-browser test harness of the FMCW EduSim laboratory UI (Phase A / A0b). SYNTHETIC. Not a test file.

`JupyterLabServer` starts `jupyter lab --no-browser` of this venv on 127.0.0.1 with a RANDOM free port and a RANDOM token, in a private temporary configuration (news and update
checks off, nothing written to the user's Jupyter directories) and stops it afterwards: kernels are shut down through the REST API, the server through /api/shutdown, and the whole
process tree is verified gone (stragglers are killed and reported in `forced`). The only network use is that local server; the Playwright context aborts every request to any
other host (recorded in `LabBrowser.blocked`).

`LabBrowser` opens a notebook in headless Chromium (Playwright; PLAYWRIGHT_BROWSERS_PATH = <repo>/.venv/ms-playwright, nothing is downloaded), runs the cells and offers helpers that
act in the REAL rendered frontend: click a Button, set a text / float field, select a Dropdown item, toggle a Checkbox, move a slider, read the rendered text of an HTML widget, the
bytes of an Image widget, the console errors, screenshots. Widgets are found by the stable DOM class of `lab_ui.tag_class(tag)`.

`check_stack()` fails LOUDLY (AssertionError naming what is missing) when playwright, Chromium or JupyterLab are not installed: the browser tests never skip silently.
Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING).
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
BROWSERS = REPO / ".venv" / "ms-playwright"
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS)

# console messages that are NOT errors of the laboratory (documented; extend only with a written reason)
BENIGN_CONSOLE = (
    r"Failed to load resource: the server responded with a status of 404",        # JupyterLab probes optional files (favicon, kernelspec resources, workspaces)
    r"Failed to load resource: net::ERR_FAILED",                                  # the Playwright route aborts any non-local request (news / update feeds): intended
)


def tag_class(tag: str) -> str:
    return "lab-tag-" + re.sub(r"[^A-Za-z0-9_-]", "_", tag)


def check_stack() -> dict:
    """Return the versions of the browser stack or raise AssertionError naming every missing piece (never a skip)."""
    problems, info = [], {}
    try:
        import playwright
        from importlib.metadata import version
        info["playwright"] = version("playwright")
    except Exception as exc:
        problems.append(f"playwright is not importable ({exc})")
    try:
        from importlib.metadata import version
        info["jupyterlab"] = version("jupyterlab")
        info["jupyterlab_widgets"] = version("jupyterlab_widgets")
        info["ipywidgets"] = version("ipywidgets")
    except Exception as exc:
        problems.append(f"jupyterlab / jupyterlab_widgets / ipywidgets metadata missing ({exc})")
    chromes = list(BROWSERS.glob("chromium*/**/chrome*.exe")) + list(BROWSERS.glob("chromium*/**/headless_shell*.exe")) if BROWSERS.exists() else []
    if not chromes:
        problems.append(f"no Chromium executable under {BROWSERS}")
    else:
        info["chromium"] = str(chromes[0].relative_to(BROWSERS))
    if problems:
        raise AssertionError("the browser test stack is incomplete: " + "; ".join(problems))
    return info


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# ====================================================================================================== server
class JupyterLabServer:
    """A private `jupyter lab` on 127.0.0.1:<random port> with a random token. Use as a context manager."""

    def __init__(self, root_dir: Path | str, startup_timeout: float = 120.0):
        self.root = Path(root_dir)
        self.port = free_port()
        self.token = secrets.token_hex(24)
        self.proc = None
        self.tmp = None
        self.startup_timeout = startup_timeout
        self.forced = []                     # pids that had to be killed (graceful shutdown failed)
        self.tree = []                       # psutil.Process objects seen
        self.log_path = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url(self, path: str) -> str:
        sep = "&" if "?" in path else "?"
        return f"{self.base}{path}{sep}token={self.token}"

    def _api(self, method: str, path: str, timeout: float = 10.0):
        req = urllib.request.Request(self.base + path, method=method, headers={"Authorization": f"token {self.token}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return json.loads(body) if body else None

    def start(self) -> "JupyterLabServer":
        self.tmp = tempfile.TemporaryDirectory(prefix="lab_jl_")
        t = Path(self.tmp.name)
        for d in ("cfg", "data", "runtime", "settings", "workspaces"):
            (t / d).mkdir()
        (t / "cfg" / "jupyter_lab_config.py").write_text(
            "c.LabApp.news_url = None\nc.LabApp.check_for_updates_class = 'jupyterlab.NeverCheckForUpdate'\n", encoding="utf-8")
        (t / "cfg" / "jupyter_server_config.py").write_text("c.ServerApp.open_browser = False\n", encoding="utf-8")
        # the news-fetch consent prompt would invite a request to an external feed: switch it off in the private user settings (and the Playwright route blocks it anyway)
        ns = t / "settings" / "@jupyterlab" / "apputils-extension"
        ns.mkdir(parents=True)
        (ns / "notification.jupyterlab-settings").write_text('{"fetchNews": "false"}\n', encoding="utf-8")
        env = dict(os.environ)
        env.update({"JUPYTER_CONFIG_DIR": str(t / "cfg"), "JUPYTER_DATA_DIR": str(t / "data"), "JUPYTER_RUNTIME_DIR": str(t / "runtime"),
                    "JUPYTERLAB_SETTINGS_DIR": str(t / "settings"), "JUPYTERLAB_WORKSPACES_DIR": str(t / "workspaces"), "PYTHONPATH": str(REPO),
                    "PYTHONIOENCODING": "utf-8", "PLAYWRIGHT_BROWSERS_PATH": str(BROWSERS), "JUPYTER_PLATFORM_DIRS": "1"})
        self.log_path = t / "server.log"
        log = open(self.log_path, "wb")
        cmd = [sys.executable, "-m", "jupyterlab", "--no-browser", "--ip=127.0.0.1", f"--port={self.port}", "--ServerApp.port_retries=0", f"--ServerApp.token={self.token}",
               "--ServerApp.password=", f"--ServerApp.root_dir={self.root}", "--LabApp.expose_app_in_browser=True", "--ServerApp.allow_remote_access=False",
               "--ServerApp.open_browser=False"]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=str(self.root), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        self._log_file = log
        t0 = time.time()
        while time.time() - t0 < self.startup_timeout:
            if self.proc.poll() is not None:
                raise AssertionError("jupyter lab exited at startup:\n" + self.log_text())
            try:
                self._api("GET", "/api/status", timeout=2)
                return self
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.4)
        self.stop()
        raise AssertionError("jupyter lab did not start in time:\n" + self.log_text())

    def log_text(self) -> str:
        try:
            return Path(self.log_path).read_text(encoding="utf-8", errors="replace")[-4000:]
        except Exception:
            return ""

    def _collect_tree(self):
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            for c in [p] + p.children(recursive=True):
                if all(c.pid != x.pid for x in self.tree):
                    self.tree.append(c)
        except Exception:
            pass

    def stop(self) -> list:
        """Shut everything down; return the pids that had to be force-killed. Afterwards the port is closed and no process of the tree is alive."""
        if self.proc is None:
            return self.forced
        self._collect_tree()
        try:
            for k in self._api("GET", "/api/kernels") or []:
                try:
                    self._api("DELETE", f"/api/kernels/{k['id']}")
                except Exception:
                    pass
            self._collect_tree()
            try:
                self._api("POST", "/api/shutdown")
            except Exception:
                pass
        except Exception:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self._kill_tree(self.proc.pid)
        try:
            import psutil
            time.sleep(0.5)
            for c in self.tree:
                try:
                    if c.is_running() and c.status() != psutil.STATUS_ZOMBIE:
                        self.forced.append(c.pid)
                        c.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(self.tree, timeout=10)
        except ImportError:
            pass
        try:
            self._log_file.close()
        except Exception:
            pass
        t0 = time.time()
        while port_open(self.port) and time.time() - t0 < 10:
            time.sleep(0.2)
        self.proc = None
        if self.tmp is not None:
            try:
                self.tmp.cleanup()
            except Exception:
                pass
            self.tmp = None
        return self.forced

    def _kill_tree(self, pid: int):
        self.forced.append(pid)
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            try:
                os.kill(pid, 9)
            except OSError:
                pass

    def alive_pids(self) -> list:
        try:
            import psutil
            return [c.pid for c in self.tree if c.is_running() and c.status() != psutil.STATUS_ZOMBIE]
        except ImportError:
            return []

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


# ====================================================================================================== notebooks
def write_notebook(path: Path | str, cells: list, hide_inputs: bool = True) -> Path:
    """Write a notebook of code cells (strings) with a python3 kernelspec (JupyterLab then starts the kernel without asking). hide_inputs: cell sources collapsed, so the
    rendered outputs (the widgets) are what the screenshots show."""
    import nbformat
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(c) for c in cells]
    if hide_inputs:
        for c in nb.cells:
            c.metadata["jupyter"] = {"source_hidden": True}
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, str(path))
    return Path(path)


# ====================================================================================================== browser
class LabBrowser:
    """Headless Chromium on a JupyterLab server. Typical use:  with LabBrowser(server) as b: b.open_notebook('demo.ipynb'); b.run_all(); b.click('bar-B2-run') ..."""

    def __init__(self, server: JupyterLabServer, *, viewport=(1400, 1100), headless: bool = True, shots_dir: Path | str | None = None):
        self.server = server
        self.viewport = viewport
        self.headless = headless
        self.shots_dir = Path(shots_dir) if shots_dir else None
        self.console = []                      # (type, text)
        self.page_errors = []
        self.blocked = []                      # aborted non-local requests
        self._pw = None
        self.browser = None
        self.context = None
        self.page = None

    # ---------------------------------------------------------------- lifecycle
    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(headless=self.headless, args=["--disable-gpu", "--no-first-run"])
        self.context = self.browser.new_context(viewport={"width": self.viewport[0], "height": self.viewport[1]}, device_scale_factor=1)
        self.context.route("**/*", self._route)
        self.page = self.context.new_page()
        self.page.on("console", lambda m: self.console.append((m.type, m.text)))
        self.page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        self.page.set_default_timeout(30000)
        return self

    def __exit__(self, *a):
        try:
            if self.context is not None:
                self.context.close()
            if self.browser is not None:
                self.browser.close()
        finally:
            if self._pw is not None:
                self._pw.stop()

    def _route(self, route):
        u = route.request.url
        if re.match(r"^(http://127\.0\.0\.1:%d/|ws://127\.0\.0\.1:%d/|blob:|data:|about:)" % (self.server.port, self.server.port), u) or u.startswith("http://localhost:%d/" % self.server.port):
            route.continue_()
        else:
            self.blocked.append(u)
            route.abort()

    # ---------------------------------------------------------------- notebook
    def open_notebook(self, rel_path: str):
        self.page.goto(self.server.url(f"/lab/tree/{rel_path}") + "&reset", wait_until="domcontentloaded")
        self.page.wait_for_selector(".jp-Notebook", timeout=90000)
        self.page.wait_for_function("() => window.jupyterapp && window.jupyterapp.shell && window.jupyterapp.shell.currentWidget && window.jupyterapp.shell.currentWidget.sessionContext", timeout=60000)
        self.wait_kernel_idle(120)
        return self.page

    def collapse_sidebars(self):
        """Give the notebook the full width (screenshots)."""
        self.page.evaluate("""async () => { const a = window.jupyterapp;
            if (!a.shell.leftCollapsed) await a.commands.execute('application:toggle-left-area'); }""")

    def kernel_status(self):
        return self.page.evaluate("""() => { const w = window.jupyterapp.shell.currentWidget;
            return (w && w.sessionContext && w.sessionContext.session && w.sessionContext.session.kernel) ? w.sessionContext.session.kernel.status : null; }""")

    def wait_kernel_idle(self, timeout: float = 120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.kernel_status() == "idle":
                return
            time.sleep(0.3)
        raise AssertionError(f"kernel did not become idle (status {self.kernel_status()})")

    def run_all(self, timeout: float = 300):
        """Run every cell (JupyterLab command notebook:run-all-cells) and wait until no cell shows [*] and the kernel is idle."""
        self.page.evaluate("() => window.jupyterapp.commands.execute('notebook:run-all-cells')")
        t0 = time.time()
        time.sleep(1.0)
        while time.time() - t0 < timeout:
            busy = self.page.evaluate("() => Array.from(document.querySelectorAll('.jp-Notebook .jp-InputPrompt')).some(e => e.textContent.includes('[*]'))")
            if not busy and self.kernel_status() == "idle":
                return time.time() - t0
            time.sleep(0.3)
        raise AssertionError("the notebook did not finish running")

    def cell_errors(self) -> list:
        """Text of the error outputs rendered in the notebook (a failing cell)."""
        return self.page.evaluate("() => Array.from(document.querySelectorAll('.jp-Notebook .jp-OutputArea-output[data-mime-type=\"application/vnd.jupyter.stderr\"], .jp-Notebook .jp-RenderedText[data-mime-type=\"application/vnd.jupyter.error\"]')).map(e => e.textContent)")

    # ---------------------------------------------------------------- locating and reading
    def loc(self, tag: str):
        return self.page.locator("." + tag_class(tag)).first

    def wait_tag(self, tag: str, timeout: float = 60000):
        self.page.wait_for_selector("." + tag_class(tag), timeout=timeout, state="attached")
        return self.loc(tag)

    def text(self, tag: str) -> str:
        return re.sub(r"\s+", " ", self.loc(tag).inner_text()).strip()

    def wait_text(self, tag: str, pred, timeout: float = 30.0, what: str = ""):
        """Poll the rendered text of a widget until pred(text) is true."""
        t0 = time.time()
        last = ""
        while time.time() - t0 < timeout:
            try:
                last = self.text(tag)
                if pred(last):
                    return last
            except Exception:
                pass
            time.sleep(0.1)
        raise AssertionError(f"timeout waiting for {what or tag}: last text {last!r}")

    def image_b64(self, tag: str) -> str:
        return self.loc(tag).evaluate("""async root => { const el = root.tagName === 'IMG' ? root : root.querySelector('img'); const r = await fetch(el.src); const b = new Uint8Array(await r.arrayBuffer());
            let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode.apply(null, b.subarray(i, i + 8192)); return btoa(s); }""")

    def image_bytes(self, tag: str) -> bytes:
        return base64.b64decode(self.image_b64(tag))

    def image_sha(self, tag: str) -> str:
        import hashlib
        return hashlib.sha256(self.image_bytes(tag)).hexdigest()

    def stable_image_sha(self, tag: str, settle: float = 0.5, timeout: float = 20.0) -> str:
        """The SHA-256 of the image once it stops changing (two reads `settle` seconds apart agree): widget updates of one action arrive as several messages."""
        t0 = time.time()
        prev = self.image_sha(tag)
        while time.time() - t0 < timeout:
            time.sleep(settle)
            cur = self.image_sha(tag)
            if cur == prev:
                return cur
            prev = cur
        raise AssertionError(f"the image {tag} never settled")

    def wait_image_change(self, tag: str, old_sha: str, timeout: float = 30.0) -> str:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                s = self.image_sha(tag)
                if s != old_sha:
                    return s
            except Exception:
                pass
            time.sleep(0.15)
        raise AssertionError(f"the image {tag} did not change")

    def wait_image_equals(self, tag: str, sha: str, timeout: float = 30.0) -> str:
        """Poll until the rendered image of `tag` has the given SHA-256 (the widget updates reach the page after the badge text)."""
        t0 = time.time()
        last = ""
        while time.time() - t0 < timeout:
            try:
                last = self.image_sha(tag)
                if last == sha:
                    return last
            except Exception:
                pass
            time.sleep(0.15)
        raise AssertionError(f"the image {tag} never became {sha[:12]} (last {last[:12]})")

    def is_disabled(self, tag: str) -> bool:
        """True when the widget (or the control inside it) is disabled in the DOM: a disabled attribute, :disabled, a mod-disabled class (sliders use [disabled] on .noUi-target)."""
        return self.loc(tag).evaluate("""el => el.matches('[disabled], :disabled, .mod-disabled') || !!el.querySelector('[disabled], :disabled, .mod-disabled')""")

    def math_count(self, tag: str) -> int:
        """Number of rendered MathJax containers below a widget (HTMLMath typeset)."""
        return self.loc(tag).locator("mjx-container, .MathJax, .MathJax_Preview, .jp-RenderedLatex").count()

    # ---------------------------------------------------------------- acting
    def click(self, tag: str):
        self.loc(tag).click()

    def set_float_text(self, tag: str, value: str):
        inp = self.loc(tag).locator("input").first
        inp.fill(value)
        inp.press("Enter")

    def select(self, tag: str, label: str):
        self.loc(tag).locator("select").first.select_option(label=label)

    def set_checkbox(self, tag: str, on: bool):
        self.loc(tag).locator("input[type=checkbox]").first.set_checked(on)

    def slider_click(self, tag: str, frac: float):
        """Click the slider rail at `frac` (0 ... 1) of its length (a real pointer interaction)."""
        time.sleep(0.4)                                                              # two clicks closer than the double-click interval are not two taps
        base = self.loc(tag).locator(".noUi-base, .ui-slider, .widget-slider .slider-container").first
        base.scroll_into_view_if_needed()
        bb = base.bounding_box()
        assert bb is not None, f"slider {tag} has no bounding box"
        self.page.mouse.click(bb["x"] + frac * bb["width"], bb["y"] + bb["height"] / 2)

    def slider_keys(self, tag: str, key: str, n: int = 1):
        """Focus the (first) slider handle and press an arrow / Home / End key n times."""
        h = self.loc(tag).locator(".noUi-handle, .ui-slider-handle").first
        h.focus()
        for _ in range(n):
            self.page.keyboard.press(key)

    def slider_readout(self, tag: str) -> str:
        return self.loc(tag).locator(".widget-readout, .widget-inline-hbox .widget-readout").first.inner_text()

    def scroll_to(self, tag: str):
        self.loc(tag).scroll_into_view_if_needed()

    # ---------------------------------------------------------------- evidence
    def screenshot(self, name: str, tag: str | None = None, full: bool = False) -> Path:
        assert self.shots_dir is not None, "shots_dir not set"
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        p = self.shots_dir / f"{name}.png"
        if tag is not None:
            self.loc(tag).scroll_into_view_if_needed()
            self.loc(tag).screenshot(path=str(p))
        else:
            self.page.screenshot(path=str(p), full_page=full)
        return p

    def console_errors(self) -> list:
        """Console errors of the page that are not in BENIGN_CONSOLE, plus uncaught page errors."""
        out = [t for k, t in self.console if k == "error" and not any(re.search(b, t) for b in BENIGN_CONSOLE)]
        return out + [f"pageerror: {e}" for e in self.page_errors]


def make_demo_notebook(directory: Path | str, name: str = "demo_lab.ipynb") -> Path:
    """The minimal NB-LAB-like demo notebook (cells of tests/lab_kernel_harness.py) written to `directory`."""
    sys.path.insert(0, str(REPO / "tests"))
    import lab_kernel_harness as KH
    return write_notebook(Path(directory) / name, KH.demo_cells())

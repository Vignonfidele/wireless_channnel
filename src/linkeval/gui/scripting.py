"""Run user scripts inside the GUI.

A script is ordinary Python executed in a namespace that already holds the linkeval
API and the scenario being edited. Conventions understood by the GUI:

* ``cfg``      - the scenario as a dict. Change it, and the GUI offers to adopt it.
* ``scenario`` - the validated :class:`~linkeval.config.Scenario` (read-only copy).
* ``rs``       - the last :class:`~linkeval.runner.ResultSet` (None before a run). Assign
  a new one, e.g. ``rs = run(Scenario.model_validate(cfg))``, to show it in the results tab.
* ``show(obj)``- display a value, DataFrame or matplotlib figure in the output panel.
* Any open matplotlib figure is shown after the script ends.
* ``@register("fading", "my_model")`` classes defined in a script are added to the
  registry and appear in the forms right away.

The script runs in the GUI's own Python process with the user's permissions: it is a
local tool, like a notebook, and it should not be exposed on a shared server.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import linecache
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRIPTS_DIR = Path.home() / ".linkeval" / "scripts"


@dataclass
class ScriptResult:
    stdout: str = ""
    error: str | None = None
    shown: list[Any] = field(default_factory=list)
    figures: list[Any] = field(default_factory=list)
    cfg: dict[str, Any] | None = None
    cfg_changed: bool = False
    rs: Any = None
    rs_changed: bool = False
    new_plugins: list[str] = field(default_factory=list)
    seconds: float = 0.0


SCRIPT_MODULE = "__linkeval_script__"


def script_register(code: str) -> Callable[..., Any]:
    """``register`` as seen by scripts.

    Two differences with :func:`linkeval.core.registry.register`, both needed for
    interactive editing:

    * a plugin that an earlier script run defined may be redefined (built-in and
      installed plugins stay protected);
    * the script's hash is appended to the plugin version, so editing the code
      invalidates cached results of that plugin.
    """
    from linkeval.core import registry

    tag = hashlib.sha256(code.encode()).hexdigest()[:10]

    def reg(kind: str, name: str, *, version: str = "1") -> Callable[[type], type]:
        def deco(cls: type) -> type:
            if kind in registry.KINDS and name in registry.available(kind):
                old = registry.get(kind, name).cls
                if getattr(old, "__module__", "") == SCRIPT_MODULE:
                    registry.unregister(kind, name)
            return registry.register(kind, name, version=f"{version}+script.{tag}")(cls)

        return deco

    return reg


def is_script_plugin(kind: str, name: str) -> bool:
    from linkeval.core import registry

    try:
        return registry.get(kind, name).cls.__module__ == SCRIPT_MODULE
    except Exception:
        return False


def uses_script_plugins(cfg: dict[str, Any]) -> bool:
    """True if the scenario needs a plugin that exists only in this process."""
    fading = (cfg.get("channel") or {}).get("fading") or {}
    mod = (cfg.get("transceiver") or {}).get("modulation") or {}
    metrics = cfg.get("metrics") or []
    return (
        is_script_plugin("fading", str(fading.get("model", "")))
        or is_script_plugin("modulation", str(mod.get("model", "")))
        or any(is_script_plugin("metric", str(m.get("name", ""))) for m in metrics)
    )


def namespace(cfg: dict[str, Any], rs: Any = None, code: str = "") -> dict[str, Any]:
    """The globals a script starts with."""
    import linkeval
    from linkeval.config import Scenario, expand, load
    from linkeval.core import registry
    from linkeval.core.distribution import SNRDistribution
    from linkeval.core.interfaces import FadingModel, Metric, NearZero, Params, Result
    from linkeval.core.units import db2lin, lin2db
    from linkeval.engines import build_engine
    from linkeval.io import save
    from linkeval.metrics.standard import Ctx
    from linkeval.plotting import IEEE_RC, plot_metric
    from linkeval.runner import run

    try:
        scenario = Scenario.model_validate(cfg)
    except Exception:  # an invalid scenario must not prevent scripting
        scenario = None
    ns: dict[str, Any] = {
        "__name__": SCRIPT_MODULE,
        "np": np,
        "plt": plt,
        "linkeval": linkeval,
        "registry": registry,
        "register": script_register(code),
        "Scenario": Scenario,
        "load": load,
        "expand": expand,
        "run": run,
        "save": save,
        "build_engine": build_engine,
        "Ctx": Ctx,
        "SNRDistribution": SNRDistribution,
        "FadingModel": FadingModel,
        "Metric": Metric,
        "Params": Params,
        "NearZero": NearZero,
        "Result": Result,
        "db2lin": db2lin,
        "lin2db": lin2db,
        "plot_metric": plot_metric,
        "IEEE_RC": IEEE_RC,
        "cfg": copy.deepcopy(cfg),
        "scenario": scenario,
        "rs": rs,
    }
    return ns


def run_script(code: str, cfg: dict[str, Any], rs: Any = None) -> ScriptResult:
    from linkeval.core import registry

    before = {(p.kind, p.name) for p in registry.all_plugins()}
    ns = namespace(cfg, rs, code)
    out = ScriptResult()
    ns["show"] = out.shown.append
    buf = io.StringIO()
    plt.close("all")
    linecache.cache["<script>"] = (len(code), None, code.splitlines(True), "<script>")
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<script>", "exec"), ns)  # noqa: S102 - local user tool
    except Exception as exc:
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<script>"]
        out.error = "".join(traceback.format_list(frames)) + "".join(
            traceback.format_exception_only(type(exc), exc)
        )
    out.seconds = time.perf_counter() - t0
    out.stdout = buf.getvalue()
    out.figures = [plt.figure(n) for n in plt.get_fignums()]
    new_cfg = ns.get("cfg")
    if isinstance(new_cfg, dict) and new_cfg != cfg:
        out.cfg, out.cfg_changed = new_cfg, True
    if ns.get("rs") is not rs:
        out.rs, out.rs_changed = ns.get("rs"), True
    after = {(p.kind, p.name) for p in registry.all_plugins()}
    out.new_plugins = sorted(f"{k}:{n}" for k, n in after - before)
    return out


# ----------------------------------------------------------------------------------
# Saved scripts and examples
# ----------------------------------------------------------------------------------

EXAMPLES: dict[str, str] = {
    "Sweep a parameter and plot": """\
# Change the scenario from code, run it and draw a custom figure.
cfg["channel"]["fading"] = {"model": "nakagami", "m": 2.0}
cfg["sweep"] = {"axes": {"link.snr_db": {"linspace": [0, 30, 7]},
                         "channel.fading.m": [0.5, 1, 2, 4]}}
rs = run(Scenario.model_validate(cfg))
print("alerts:", rs.n_alerts)

t = rs.table
ber = t[(t.metric == "ber") & (t.engine == "analytical")]
fig, ax = plt.subplots()
for m, g in ber.groupby("channel.fading.m"):
    ax.semilogy(g.snr_db, g.value, marker="o", label=f"m = {m:g}")
ax.set_xlabel("Es/N0 [dB]"); ax.set_ylabel("BER"); ax.legend(); ax.grid(True, which="both")
""",
    "Single point, all engines": """\
# Evaluate one (channel, modulation, metric) point with every engine.
ctx = Ctx(SNRDistribution(registry.create("fading", "rice", K=3.0), db2lin(15)),
          registry.create("modulation", "qpsk"))
ser = registry.create("metric", "ser")
for e in ["analytical", "numerical", "montecarlo", "montecarlo_symbol", "asymptotic"]:
    r = build_engine(e).evaluate(ser, ctx, np.random.default_rng(1))
    print(f"{e:18s} {r.status:16s} {r.value:.4e}  {r.note[:60]}")
""",
    "Define a new fading model": '''\
# A plugin written here is registered immediately and appears in the Scenario forms.
from typing import ClassVar
from pydantic import Field
from scipy import stats

class ScaledExpParams(Params):
    shape: float = Field(1.5, gt=0, description="Gamma shape")

@register("fading", "my_gamma")
class MyGamma(FadingModel):
    """Gamma power fading with unit mean (same as Nakagami-m, written as a plugin)."""
    Params = ScaledExpParams
    references: ClassVar[tuple] = ("example",)
    def _k(self): return float(self.params.shape)
    def pdf(self, x): return stats.gamma.pdf(x, self._k(), scale=1 / self._k())
    def cdf(self, x): return stats.gamma.cdf(x, self._k(), scale=1 / self._k())
    def mgf(self, s): return (1 - np.asarray(s) / self._k()) ** (-self._k())
    def near_zero(self):
        from scipy.special import gamma
        k = self._k(); return NearZero(a=k**k / gamma(k), t=k - 1)
    def sample(self, n, rng): return rng.gamma(self._k(), 1 / self._k(), size=n)

cfg["channel"]["fading"] = {"model": "my_gamma", "shape": 2.0}
print("registered; the Scenario tab now lists 'my_gamma'")
''',
}


def list_saved() -> list[str]:
    if not SCRIPTS_DIR.exists():
        return []
    return sorted(p.stem for p in SCRIPTS_DIR.glob("*.py"))


def save_script(name: str, code: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_") or "script"
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    path = SCRIPTS_DIR / f"{safe}.py"
    path.write_text(code, encoding="utf-8")
    return path


def load_script(name: str) -> str:
    return (SCRIPTS_DIR / f"{name}.py").read_text(encoding="utf-8")

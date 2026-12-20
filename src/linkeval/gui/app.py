"""linkeval web GUI (Streamlit).

Run with ``linkeval gui`` (or ``streamlit run src/linkeval/gui/app.py``).

Tabs:
  Scenario  forms generated from the plugin registry and the scenario schema
  YAML      the same scenario as text, editable both ways
  Run       execute all engines, figures, cross-validation report, table, downloads
  Script    Python editor with the linkeval API preloaded (see :mod:`.scripting`)
"""

from __future__ import annotations

import copy
import io
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from linkeval import __version__  # noqa: E402
from linkeval.config import Scenario  # noqa: E402
from linkeval.config.loader import load_dict  # noqa: E402
from linkeval.core import registry  # noqa: E402
from linkeval.gui import forms, scripting  # noqa: E402

ENGINE_LABELS = {
    "analytical": "Analytical (closed form)",
    "numerical": "Numerical (quadrature)",
    "montecarlo": "Monte Carlo",
    "asymptotic": "Asymptotic (high SNR)",
}


# ------------------------------------------------------------------------------------
# State
# ------------------------------------------------------------------------------------


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("cfg", forms.ensure_snr(forms.new_scenario()))
    ss.setdefault("rev", 0)  # bump to rebuild widgets after an external change of cfg
    ss.setdefault("rs", None)
    ss.setdefault("script", next(iter(scripting.EXAMPLES.values())))
    ss.setdefault("script_result", None)
    ss.setdefault("flash", None)


def replace_cfg(cfg: dict[str, Any], message: str | None = None) -> None:
    st.session_state.cfg = forms.ensure_snr(cfg)
    st.session_state.rev += 1
    if message:
        st.session_state.flash = message


def k(name: str) -> str:
    """Widget key tied to the current form revision."""
    return f"{name}__{st.session_state.rev}"


def validate(cfg: dict[str, Any]) -> tuple[Scenario | None, str | None]:
    try:
        return Scenario.model_validate(cfg), None
    except ValidationError as exc:
        lines = [
            f"- `{'.'.join(map(str, e['loc'])) or 'scenario'}`: {e['msg']}" for e in exc.errors()
        ]
        return None, "\n".join(lines)
    except Exception as exc:
        return None, str(exc)


# ------------------------------------------------------------------------------------
# Widgets for one plugin parameter
# ------------------------------------------------------------------------------------


def param_widget(spec: forms.FieldSpec, value: Any, key: str) -> Any:
    label = spec.name + (f"  ({spec.clamp_hint()})" if spec.clamp_hint() else "")
    if spec.widget == "select":
        opts = list(spec.options)
        return st.selectbox(
            label,
            opts,
            index=opts.index(value) if value in opts else 0,
            key=key,
            help=spec.help or None,
        )
    if spec.widget == "bool":
        return st.checkbox(label, value=bool(value), key=key, help=spec.help or None)
    if spec.optional:
        txt = st.text_input(
            label + " (leave empty for none)",
            "" if value is None else str(value),
            key=key,
            help=spec.help or None,
        )
        if txt.strip() == "":
            return None
        try:
            return int(txt) if spec.widget == "int" else float(txt)
        except ValueError:
            st.warning(f"{spec.name}: not a number")
            return value
    if spec.widget == "int":
        v = value if value is not None else forms.suggested_value(spec)
        return int(st.number_input(label, value=int(v), step=1, key=key, help=spec.help or None))
    if spec.widget == "float":
        v = value if value is not None else forms.suggested_value(spec)
        return float(
            st.number_input(label, value=float(v), format="%.6g", key=key, help=spec.help or None)
        )
    return st.text_input(label, "" if value is None else str(value), key=key)


def plugin_editor(
    kind: str, block: dict[str, Any], key_prefix: str, name_key: str = "model"
) -> dict:
    """Parameter widgets for an existing plugin block; returns the updated block."""
    name = block[name_key]
    out = {name_key: name}
    specs = forms.plugin_specs(kind, name)
    cols = st.columns(max(1, min(3, len(specs)))) if specs else []
    for i, spec in enumerate(specs):
        with cols[i % len(cols)]:
            val = param_widget(
                spec,
                block.get(spec.name, forms.suggested_value(spec)),
                k(f"{key_prefix}.{name}.{spec.name}"),
            )
        if val is not None:
            out[spec.name] = val
    for extra, val in block.items():  # keep keys the plugin form does not show (e.g. detection)
        if extra not in out and extra not in {s.name for s in specs}:
            out[extra] = val
    return out


# ------------------------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------------------------


def sidebar() -> None:
    st.sidebar.title("linkeval")
    st.sidebar.caption(f"version {__version__}")
    lib = forms.library_files()
    if lib:
        names = [str(p.relative_to(lib[0].parents[1])) for p in lib]
        choice = st.sidebar.selectbox("Ready-made scenario", names, key="lib_choice")
        if st.sidebar.button("Load scenario", width="stretch"):
            path = lib[names.index(choice)]
            replace_cfg(load_dict(path), f"Loaded {choice}")
            st.rerun()
    up = st.sidebar.file_uploader("Open a YAML file", type=["yaml", "yml", "json"])
    if up is not None and st.sidebar.button("Use uploaded file", width="stretch"):
        try:
            replace_cfg(forms.from_yaml(up.getvalue().decode("utf-8")), f"Loaded {up.name}")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))
    if st.sidebar.button("New scenario", width="stretch"):
        replace_cfg(forms.new_scenario(), "New scenario")
        st.rerun()
    scn, err = validate(st.session_state.cfg)
    if scn is not None:
        from linkeval.config import expand

        try:
            n = len(expand(scn))
            st.sidebar.success(f"Valid scenario, {n} sweep point(s)")
        except Exception as exc:
            st.sidebar.error(str(exc))
    else:
        st.sidebar.error("Scenario has errors (see Scenario tab)")
    st.sidebar.divider()
    st.sidebar.caption(
        "Plugins: "
        + ", ".join(
            f"{len(registry.available(kd))} {kd}" for kd in ("fading", "modulation", "metric")
        )
    )


def scenario_tab() -> None:
    cfg = copy.deepcopy(st.session_state.cfg)
    c1, c2 = st.columns([3, 1])
    cfg["meta"]["name"] = c1.text_input(
        "Scenario name", cfg["meta"].get("name", "scenario"), key=k("name")
    )
    cfg["meta"]["seed"] = int(
        c2.number_input(
            "Seed", value=int(cfg["meta"].get("seed", 0)), min_value=0, step=1, key=k("seed")
        )
    )

    st.subheader("Channel")
    fadings = registry.available("fading")
    cur = cfg["channel"]["fading"]["model"]
    sel = st.selectbox(
        "Fading model", fadings, index=fadings.index(cur) if cur in fadings else 0, key=k("fading")
    )
    if sel != cur:
        forms.set_plugin(cfg, "channel.fading", sel, "fading")
    cfg["channel"]["fading"] = plugin_editor("fading", cfg["channel"]["fading"], "fad")
    with st.expander("About this model"):
        st.text(forms.plugin_doc("fading", cfg["channel"]["fading"]["model"]))

    st.subheader("Transmitter / receiver")
    mods = ["(none)", *registry.available("modulation")]
    tr = cfg.setdefault("transceiver", {})
    curm = (tr.get("modulation") or {}).get("model", "(none)")
    selm = st.selectbox(
        "Modulation (coherent detection, perfect CSI)",
        mods,
        index=mods.index(curm) if curm in mods else 0,
        key=k("mod"),
    )
    if selm == "(none)":
        tr["modulation"] = None
    else:
        if selm != curm:
            forms.set_plugin(cfg, "transceiver.modulation", selm, "modulation")
        tr["modulation"] = plugin_editor("modulation", tr["modulation"], "mod")
    cfg.setdefault("link", {})["snr_db"] = float(
        st.number_input(
            "Average Es/N0 per branch [dB] (used when not swept)",
            value=float(cfg["link"].get("snr_db", 10.0)),
            key=k("snr"),
        )
    )

    st.subheader("Metrics")
    names = registry.available("metric")
    current = [m["name"] for m in cfg.get("metrics", [])]
    chosen = st.multiselect(
        "Metrics", names, default=[n for n in current if n in names], key=k("metrics")
    )
    old = {m["name"]: m for m in cfg.get("metrics", [])}
    new_metrics = []
    for name in chosen:
        block = old.get(name) or {"name": name}
        specs = forms.plugin_specs("metric", name)
        for s in specs:
            if s.required and s.name not in block:
                block[s.name] = forms.suggested_value(s)
        if name == "outage" and "threshold_db" not in block and "rate" not in block:
            block["threshold_db"] = 0.0
        if specs:
            st.markdown(f"**{name}**")
            block = plugin_editor("metric", block, "met", name_key="name")
        new_metrics.append(block)
    cfg["metrics"] = new_metrics

    st.subheader("Engines")
    eng = cfg.setdefault("engines", {})
    cols = st.columns(4)
    for col, name in zip(cols, ENGINE_LABELS, strict=True):
        e = eng.setdefault(name, {})
        e["enabled"] = col.checkbox(
            ENGINE_LABELS[name], value=e.get("enabled", True), key=k(f"en_{name}")
        )
    with st.expander("Engine settings"):
        n = eng["numerical"]
        mc = eng["montecarlo"]
        a1, a2, a3 = st.columns(3)
        methods = ["auto", "gauss_legendre", "gauss_chebyshev", "gauss_laguerre", "adaptive"]
        n["method"] = a1.selectbox(
            "Quadrature", methods, index=methods.index(n.get("method", "auto")), key=k("nm")
        )
        n["rtol"] = float(
            a1.number_input(
                "Quadrature rtol", value=float(n.get("rtol", 1e-10)), format="%.1e", key=k("nr")
            )
        )
        levels = ["gamma", "symbol", "both"]
        mc["level"] = a2.selectbox(
            "Monte Carlo level", levels, index=levels.index(mc.get("level", "both")), key=k("ml")
        )
        mc["rel_ci"] = float(
            a2.number_input(
                "Target relative CI half-width",
                value=float(mc.get("rel_ci", 0.05)),
                format="%.3f",
                key=k("mr"),
            )
        )
        mc["max_samples"] = int(
            a2.number_input(
                "Max samples per point",
                value=int(mc.get("max_samples", 10**6)),
                step=100000,
                key=k("mx"),
            )
        )
        mc["min_events"] = int(
            a3.number_input(
                "Min error events", value=int(mc.get("min_events", 100)), step=10, key=k("me")
            )
        )
        mc["confidence"] = float(
            a3.number_input(
                "Confidence level",
                value=float(mc.get("confidence", 0.99)),
                format="%.3f",
                key=k("mcf"),
            )
        )
        mc["importance_sampling"] = a3.checkbox(
            "Importance sampling (outage)",
            value=bool(mc.get("importance_sampling", False)),
            key=k("mis"),
        )
        eng["asymptotic"]["high_snr_from_db"] = float(
            a1.number_input(
                "Asymptotic checks from [dB]",
                value=float(eng["asymptotic"].get("high_snr_from_db", 30.0)),
                key=k("hs"),
            )
        )

    st.subheader("Sweep")
    sweep = cfg.get("sweep") or {"mode": "product", "axes": {}}
    paths = forms.numeric_paths({k_: v for k_, v in cfg.items() if k_ != "sweep"})
    rows = []
    for p, spec in sweep.get("axes", {}).items():
        if isinstance(spec, dict) and "linspace" in spec:
            a, b, nn = spec["linspace"]
            rows.append({"parameter": p, "kind": "linspace", "values": f"{a}, {b}, {int(nn)}"})
        elif isinstance(spec, dict) and "logspace" in spec:
            a, b, nn = spec["logspace"]
            rows.append({"parameter": p, "kind": "logspace", "values": f"{a}, {b}, {int(nn)}"})
        else:
            rows.append({"parameter": p, "kind": "list", "values": ", ".join(str(v) for v in spec)})
    sweep["mode"] = st.radio(
        "Combine axes",
        ["product", "zip"],
        index=0 if sweep.get("mode", "product") == "product" else 1,
        horizontal=True,
        key=k("smode"),
    )
    st.caption(
        "kind: linspace / logspace take 'start, stop, count'; list takes comma-separated values."
    )
    df = st.data_editor(
        pd.DataFrame(
            rows or [{"parameter": "link.snr_db", "kind": "linspace", "values": "0, 30, 7"}]
        ),
        num_rows="dynamic",
        width="stretch",
        key=k("sweep"),
        column_config={
            "parameter": st.column_config.SelectboxColumn(
                options=sorted(set(paths) | {"link.snr_db"})
            ),
            "kind": st.column_config.SelectboxColumn(options=["linspace", "logspace", "list"]),
        },
    )
    axes: dict[str, Any] = {}
    for r in df.to_dict("records"):
        if not r.get("parameter") or not r.get("values"):
            continue
        try:
            vals = [float(v) for v in str(r["values"]).replace(";", ",").split(",") if v.strip()]
            if r["kind"] in ("linspace", "logspace"):
                axes[r["parameter"]] = {r["kind"]: [vals[0], vals[1], int(vals[2])]}
            else:
                axes[r["parameter"]] = vals
        except (ValueError, IndexError):
            st.warning(f"Could not read values for {r['parameter']}")
    sweep["axes"] = axes
    cfg["sweep"] = sweep if axes else None
    if cfg.get("sweep") is None:
        cfg.pop("sweep", None)

    st.session_state.cfg = cfg
    _, err = validate(cfg)
    if err:
        st.error("The scenario is not valid yet:\n" + err)


def yaml_tab() -> None:
    st.caption(
        "Edit the scenario as YAML and press Apply; the forms follow. Changes in the forms show "
        "up here too."
    )
    text = st.text_area(
        "Scenario YAML", forms.to_yaml(st.session_state.cfg), height=460, key=k("yaml")
    )
    c1, c2 = st.columns(2)
    if c1.button("Apply YAML", type="primary"):
        try:
            cfg = forms.from_yaml(text)
        except Exception as exc:
            st.error(f"YAML error: {exc}")
        else:
            _, err = validate(cfg)
            replace_cfg(cfg, "YAML applied" + (" (with validation errors)" if err else ""))
            st.rerun()
    c2.download_button(
        "Download YAML",
        forms.to_yaml(st.session_state.cfg),
        file_name=f"{st.session_state.cfg['meta'].get('name', 'scenario')}.yaml",
    )


def _zip_outputs(rs: Any) -> bytes:
    from linkeval.io import save

    with tempfile.TemporaryDirectory() as tmp:
        out = save(rs, Path(tmp) / "out")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                z.write(f, f.name)
        return buf.getvalue()


def run_tab() -> None:
    from linkeval.gui.scripting import uses_script_plugins
    from linkeval.plotting import IEEE_RC, plot_metric
    from linkeval.runner import run
    from linkeval.validation.crossval import report_markdown

    scn, err = validate(st.session_state.cfg)
    c1, c2, c3 = st.columns([1, 1, 2])
    workers = int(
        c2.number_input("Worker processes", value=1, min_value=1, max_value=os.cpu_count() or 1)
    )
    use_cache = c3.checkbox("Use result cache", value=True)
    if c1.button("Run scenario", type="primary", disabled=scn is None) and scn is not None:
        with st.spinner("Running all engines..."):
            if workers > 1 and uses_script_plugins(st.session_state.cfg):
                st.info("This scenario uses a plugin defined in a script; running in one process.")
                workers = 1
            try:
                st.session_state.rs = run(scn, workers=workers, use_cache=use_cache)
            except Exception as exc:
                st.exception(exc)
    if err:
        st.info("Fix the scenario before running:\n" + err)
    rs = st.session_state.rs
    if rs is None:
        st.caption("No results yet.")
        return
    c = rs.checks
    warns = 0 if c.empty else int(((~c["passed"]) & (c["severity"] == "warning")).sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Results", len(rs.table))
    m2.metric("Cross-validation checks", len(c))
    m3.metric("Alerts", rs.n_alerts)
    m4.metric("MC not converged", warns)

    metrics = list(rs.table["metric"].unique())
    pick = st.selectbox("Metric to plot", metrics, key="plot_metric")
    if "link.snr_db" in rs.coords:
        rc: dict[str, Any] = {
            **IEEE_RC,
            "figure.figsize": (6.5, 4.2),
            "font.size": 10,
            "legend.fontsize": 8,
        }
        with plt.rc_context(
            rc  # type: ignore[arg-type]
        ):
            fig, ax = plt.subplots()
            plot_metric(rs, pick, ax)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    else:
        st.caption("Add link.snr_db to the sweep to get curves.")
    with st.expander("Cross-validation report", expanded=rs.n_alerts > 0):
        st.markdown(report_markdown(rs))
    with st.expander("Result table"):
        engines = st.multiselect(
            "Engines",
            sorted(rs.table["engine"].unique()),
            default=sorted(rs.table["engine"].unique()),
            key="tbl_eng",
        )
        t = rs.table[(rs.table["metric"] == pick) & rs.table["engine"].isin(engines)]
        cols = [
            *rs.coords,
            "engine",
            "value",
            "ci_low",
            "ci_high",
            "status",
            "samples",
            "diversity_order",
            "coding_gain",
            "seconds",
            "note",
        ]
        st.dataframe(t[[c_ for c_ in cols if c_ in t.columns]], width="stretch", hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download results.csv",
        rs.table.drop(columns=["cache_key"]).to_csv(index=False),
        file_name="results.csv",
    )
    if d2.button("Prepare full output (zip)"):
        st.session_state.zip_bytes = _zip_outputs(rs)
    if st.session_state.get("zip_bytes"):
        d2.download_button(
            "Download zip", st.session_state.zip_bytes, file_name=f"{rs.scenario.meta.name}.zip"
        )


def _editor(code: str) -> str:
    if os.environ.get("LINKEVAL_PLAIN_EDITOR") != "1":
        try:
            from streamlit_ace import st_ace

            val = st_ace(
                value=code,
                language="python",
                theme="tomorrow",
                height=420,
                key=k("ace"),
                auto_update=True,
            )
            return val if val is not None else code
        except ImportError:
            pass
    return st.text_area("Python script", code, height=420, key=k("code"))


def script_tab() -> None:
    st.caption(
        "Python with the linkeval API preloaded: `cfg` (this scenario), `rs` (last results), "
        "`run`, `Scenario`, `registry`, `register`, `build_engine`, `np`, `plt`, `show(...)`. "
        "Scripts run on your computer with your permissions."
    )
    c1, c2, c3 = st.columns([2, 2, 1])
    ex = c1.selectbox("Examples", list(scripting.EXAMPLES), key="ex_pick")
    if c1.button("Load example"):
        st.session_state.script = scripting.EXAMPLES[ex]
        st.session_state.rev += 1
        st.rerun()
    saved = scripting.list_saved()
    if saved:
        sp = c2.selectbox("Saved scripts", saved, key="saved_pick")
        if c2.button("Open saved"):
            st.session_state.script = scripting.load_script(sp)
            st.session_state.rev += 1
            st.rerun()
    code = _editor(st.session_state.script)
    st.session_state.script = code
    b1, b2, b3 = st.columns([1, 2, 1])
    if b1.button("Run script", type="primary"):
        with st.spinner("Running script..."):
            st.session_state.script_result = scripting.run_script(
                code, st.session_state.cfg, st.session_state.rs
            )
        res = st.session_state.script_result
        if res.rs_changed and res.rs is not None:
            st.session_state.rs = res.rs
    name = b2.text_input(
        "Save as", value="my_script", label_visibility="collapsed", key="save_name"
    )
    if b3.button("Save script"):
        path = scripting.save_script(name, code)
        st.success(f"Saved to {path}")
    res = st.session_state.script_result
    if res is None:
        return
    st.caption(f"Finished in {res.seconds:.2f} s")
    if res.new_plugins:
        st.success("New plugins registered: " + ", ".join(res.new_plugins))
    if res.stdout:
        st.code(res.stdout, language="text")
    if res.error:
        st.error("The script raised an error")
        st.code(res.error, language="text")
    for obj in res.shown:
        if hasattr(obj, "savefig"):
            st.pyplot(obj)
        elif isinstance(obj, pd.DataFrame):
            st.dataframe(obj, width="stretch")
        else:
            st.write(obj)
    for fig in res.figures:
        st.pyplot(fig)
    if res.rs_changed and res.rs is not None:
        st.info("The script produced new results (`rs`); they are shown in the Run tab.")
    if res.cfg_changed and res.cfg is not None:
        _, err = validate(res.cfg)
        st.info("The script changed `cfg`." + (f" It is not valid yet:\n{err}" if err else ""))
        if st.button("Use the script's scenario in the forms"):
            replace_cfg(res.cfg, "Scenario taken from the script")
            st.session_state.script_result = None
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="linkeval", layout="wide")
    _init_state()
    sidebar()
    if st.session_state.flash:
        st.toast(st.session_state.flash)
        st.session_state.flash = None
    tabs = st.tabs(["Scenario", "YAML", "Run", "Script"])
    with tabs[0]:
        scenario_tab()
    with tabs[1]:
        yaml_tab()
    with tabs[2]:
        run_tab()
    with tabs[3]:
        script_tab()


main()

# Graphical interface

The GUI is a local [Streamlit](https://streamlit.io) app on top of the same API used
by the command line. Nothing in it is GUI-only: every scenario it builds is an ordinary
YAML file and every result is an ordinary `ResultSet`.

```bash
pip install -e ".[gui]"     # streamlit + streamlit-ace (code editor)
linkeval gui                # http://localhost:8501
linkeval gui --port 8600 --no-browser
```

## Tabs

| Tab | What it does |
|-----|--------------|
| **Scenario** | Fading model, modulation, metrics, engines and sweep. The parameter widgets are generated from each plugin's `Params` model, so bounds such as Nakagami $m \ge 0.5$ are enforced by the widget and new plugins get a form without GUI code. The sweep table accepts any numeric path, e.g. `channel.fading.m`. |
| **YAML** | The same scenario as text. *Apply YAML* validates it and updates the forms; *Download* saves it for `linkeval run`. |
| **Run** | Runs all enabled engines, then shows counts of results, checks and alerts, a figure of the chosen metric versus Es/N0, the cross-validation report, the result table and downloads (CSV, or a zip with NetCDF, LaTeX, figures and provenance). |
| **Script** | A Python editor. See below. |

The sidebar loads ready-made scenarios from `scenarios/`, uploads a YAML file or starts a
new scenario, and shows whether the current scenario is valid.

## Scripts

A script is plain Python run in the GUI process with these names preloaded:

| Name | Meaning |
|------|---------|
| `cfg` | the scenario being edited, as a dict (a copy). If the script changes it, the GUI offers *Use the script's scenario*. |
| `scenario` | `Scenario.model_validate(cfg)`, or `None` if the scenario is invalid |
| `rs` | the last `ResultSet`. Assign a new one (`rs = run(...)`) and the Run tab shows it. |
| `run`, `Scenario`, `load`, `expand`, `save` | the scenario API |
| `registry`, `register`, `FadingModel`, `Metric`, `Params`, `NearZero`, `Result` | the plugin API |
| `build_engine`, `Ctx`, `SNRDistribution` | single-point evaluation with any engine |
| `np`, `plt`, `plot_metric`, `IEEE_RC`, `db2lin`, `lin2db` | utilities |
| `show(obj)` | display a value, DataFrame or figure in the output panel |

Open matplotlib figures are shown when the script ends. Errors are reported with the line
number in the script. Scripts can be saved; they are stored in `~/.linkeval/scripts/`.

The *Examples* menu holds three starting points: sweep a parameter and draw a custom
figure, evaluate one point with every engine, and define a new fading model.

### Defining plugins in a script

A class decorated with `@register("fading", "name")` in a script is added to the registry
and appears in the Scenario forms at once. Running the script again replaces it (only
script-defined plugins can be replaced; built-in and installed ones are protected).

Limitations, by design:

* The plugin lives only in the GUI process. Scenarios that use it run in one process
  even if more workers are requested, and `linkeval run` will not know it. For permanent
  plugins, move the class into a package and declare a `linkeval.plugins` entry point
  (see [Architecture](architecture.md)).
* The script's hash is part of the plugin version, so editing the script invalidates
  cached results of that plugin; the cache does not see changes in code that the script
  imports from elsewhere. Untick *Use result cache* when in doubt.

## Security

Scripts run with your user's permissions, like a Jupyter notebook. The server listens
on `localhost` only. Do not expose the app on a shared or public server.

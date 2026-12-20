# linkeval

Performance evaluation of wireless and satellite links. A scenario (channel, link,
transmitter, receiver, metrics) is computed along four independent paths, which are
compared automatically:

| Engine | What it does |
| --- | --- |
| analytical | closed-form expressions, each with its reference and validity domain |
| numerical | MGF/CDF integrals with Gauss-Legendre, -Chebyshev, -Laguerre, -Hermite or adaptive quadrature, error control and fallback |
| Monte Carlo | on the instantaneous SNR and at symbol level, confidence intervals, precision-based stopping, importance sampling |
| asymptotic | high-SNR expansion P ~ (Gc SNR)^-Gd with automatic diversity order and coding gain |

## Phase 2 scope

* Fading: AWGN, Rayleigh, Rice (K), Nakagami-m. PDF, CDF, MGF, moments, inverse CDF,
  near-zero behaviour, sampler; every sampler is checked with a KS test.
* Modulation (coherent, perfect CSI): BPSK, QPSK, M-PSK, square M-QAM with Gray mapping.
* Metrics: BER, SER, outage probability (SNR threshold or target rate), ergodic capacity,
  outage capacity.
* Cross-validation report on every run; reproducible seeds; on-disk cache; CSV, NetCDF,
  LaTeX and IEEE-style PDF/PGF output; CLI and Python API.

## Quick start

Dependencies are declared in `pyproject.toml`; `requirements.txt` (runtime) and
`requirements-dev.txt` (tests, lint, docs) mirror them for tools that expect those files.

```bash
pip install -e ".[dev]"          # or: pip install -r requirements-dev.txt && pip install -e .
linkeval list-plugins
linkeval run scenarios/reference/nakagami_m_sweep.yaml --out results/nakagami
pytest
```

## Graphical interface

```bash
pip install -e ".[gui]"
linkeval gui                     # opens http://localhost:8501 in your browser
```

Four tabs: **Scenario** (forms built from the plugin registry, with sweep table),
**YAML** (the same scenario as text, kept in sync), **Run** (all engines, BER/capacity
plot, cross-validation report, table, CSV/zip download) and **Script** (a Python editor
with `cfg`, `rs`, `run`, `registry`, `register`, `np`, `plt` preloaded; plugins defined
there appear in the forms immediately). See `docs/gui.md`.

See `docs/` (MkDocs Material: `pip install -e ".[docs]" && mkdocs serve`) for the theory
behind each module, the scenario format and the cross-validation rules.

## Layout

```text
src/linkeval/
  core/          interfaces, plugin registry, SNR distribution, units, backend
  config/        Pydantic schema, YAML loader with `extends`, sweep expansion
  channels/      fading models
  transceiver/   modulations (Craig form, constellations, detectors)
  metrics/       BER, SER, outage, ergodic and outage capacity
  engines/       analytical (closed-form library), numerical (quadrature), Monte Carlo, asymptotic
  validation/    cross-validation and report
  runner/        orchestrator, cache, provenance
  io/ plotting/ cli.py
scenarios/reference/   ready-to-run validation scenarios
tests/                 unit, reference, statistical, regression
```

## References

* M. K. Simon and M.-S. Alouini, *Digital Communication over Fading Channels*, 2nd ed., Wiley, 2005.
* A. Goldsmith, *Wireless Communications*, Cambridge University Press, 2005.
* Z. Wang and G. B. Giannakis, "A simple and general parameterization quantifying
  performance in fading channels," IEEE Trans. Commun., 51(8), 2003.

License: BSD-3-Clause.

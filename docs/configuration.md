# Scenario files

A scenario is a YAML (or JSON) file validated by Pydantic. Unknown keys are errors.
`linkeval schema` prints the JSON schema.

```yaml
meta:
  name: nakagami_bpsk
  extends: base.yaml          # optional inheritance (relative path or library file)
  seed: 20261220              # master seed; every (point, metric, engine) gets its own stream
link:
  mode: snr                   # "budget" (link budget from geometry) arrives in Phase 3
  snr_db: 10                  # average Es/N0 per branch [dB]
channel:
  fading: {model: nakagami, m: 2.0}
transceiver:
  modulation: {model: mqam, M: 16}
metrics:
  - {name: ber}
  - {name: ser}
  - {name: outage, threshold_db: 5}      # or {name: outage, rate: 1.0}  -> gamma_th = 2^R - 1
  - {name: ergodic_capacity}
  - {name: outage_capacity, epsilon: 0.01}
engines:
  analytical: {enabled: true}
  numerical:  {enabled: true, method: auto, rtol: 1.0e-10}
  montecarlo: {enabled: true, level: both, rel_ci: 0.05, min_events: 100,
               max_samples: 10000000, confidence: 0.99, importance_sampling: false}
  asymptotic: {enabled: true, high_snr_from_db: 30}
sweep:
  mode: product               # or zip
  axes:
    link.snr_db: {linspace: [0, 40, 41]}
    channel.fading.m: [0.5, 1, 2, 4]
    # metrics.0.threshold_db: [0, 5]   (list items are addressed by index)
validation:
  rtol_analytical_numerical: 1.0e-6
  asym_rtol: 0.15
  slope_tol: 0.05
  capacity_atol: 0.05
  strict: false               # true: exit code 2 when an alert is raised
output:
  dir: results/{name}
  formats: [csv, netcdf, latex]
  figures: {enabled: true, format: [pdf]}
  cache_dir: .linkeval_cache
workers: 1
```

## Conventions

* SNR axis: average **Es/N0 per branch**. Use `linkeval.core.units.esn0_to_ebn0_db` to
  plot against Eb/N0.
* Fading models describe the normalised power gain \(X = |h|^2\), \(E[X] = 1\).
* Plugin parameters are validated by the plugin itself: `m >= 0.5`, `K >= 0`, square
  `M` for QAM, power-of-two `M` for PSK.

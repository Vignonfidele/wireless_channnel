# Getting started

```bash
pip install -e ".[dev]"
linkeval list-plugins
linkeval validate scenarios/reference/bpsk_rayleigh.yaml
linkeval run scenarios/reference/bpsk_rayleigh.yaml --out results/bpsk
```

The output folder contains `results.csv` (long format), `results.nc` (xarray/NetCDF4
with the provenance in its attributes), `crossval.md` and `crossval.csv`, one IEEE-style
PDF figure per metric, LaTeX tables and `provenance.json`.

## Python API

```python
from linkeval.config import load
from linkeval.runner import run
from linkeval.io import save

rs = run(load("scenarios/reference/nakagami_m_sweep.yaml"))
print(rs.n_alerts)
ds = rs.to_xarray()          # dims: sweep axes x metric x engine
save(rs, "results/nakagami")
```

Single evaluations without a scenario file:

```python
import numpy as np
from linkeval.core import registry
from linkeval.core.distribution import SNRDistribution
from linkeval.engines import build_engine
from linkeval.metrics.standard import Ctx

ctx = Ctx(SNRDistribution(registry.create("fading", "nakagami", m=2.0), 10**(15 / 10)),
          registry.create("modulation", "bpsk"))
ber = registry.create("metric", "ber")
for e in ("analytical", "numerical", "montecarlo", "montecarlo_symbol", "asymptotic"):
    print(e, build_engine(e).evaluate(ber, ctx, np.random.default_rng(1)).value)
```

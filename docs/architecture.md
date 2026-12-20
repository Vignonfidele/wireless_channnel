# Architecture

The central abstraction is the distribution of the instantaneous SNR
\(\gamma = \bar\gamma X\). Channels produce it; metrics are functionals of it; the four
engines evaluate the same (distribution, metric) pair independently.

```text
YAML -> Scenario (Pydantic) -> sweep expansion -> orchestrator (seed per point, cache, workers)
     -> FadingModel + Modulation -> SNRDistribution + Metric
     -> analytical | numerical | montecarlo (gamma, symbol) | asymptotic
     -> cross-validation -> xarray / CSV / NetCDF / figures / LaTeX
```

| Package | Role |
| --- | --- |
| `core` | interfaces, registry, SNR distribution, units, array backend |
| `config` | schema, loader with `extends`, sweep expansion |
| `channels.fading` | fading models (PDF, CDF, MGF, moments, ppf, near-zero behaviour, sampler) |
| `transceiver.modulation` | Craig representation, constellations with Gray labels, detectors |
| `metrics` | BER, SER, outage, ergodic and outage capacity, one method per engine |
| `engines` | engine wrappers, closed-form library, quadrature rules, Monte Carlo |
| `validation` | cross-validation rules and report |
| `runner` | orchestration, cache, provenance |
| `io`, `plotting`, `cli` | export, IEEE figures, command line |

## Adding a plugin

```python
from typing import ClassVar
from pydantic import Field
from linkeval.core.interfaces import FadingModel, Params
from linkeval.core.registry import register

class WeibullParams(Params):
    beta: float = Field(gt=0)

@register("fading", "weibull", version="1")
class Weibull(FadingModel):
    """Reference and validity domain go here."""
    Params = WeibullParams
    references: ClassVar[tuple[str, ...]] = ("...",)
    def cdf(self, x): ...
    def sample(self, n, rng): ...
```

Everything else (PDF, MGF, near-zero behaviour) is optional: an engine that needs a
missing method reports "not applicable" for that point. External packages register
through the `linkeval.plugins` entry-point group.

## Known limitations (Phase 2)

* Performance depends only on \(\gamma\): phase errors, ICI and non-Gaussian interference
  need the symbol-level Monte Carlo (Phase 3 extends it).
* BER of M-PSK (M >= 8) and M-QAM (M >= 16) is the Gray approximation \(P_s/\log_2 M\)
  in the analytical and numerical engines; the symbol-level Monte Carlo measures the
  exact BER, and the report marks that comparison as informational.
* The gamma-level Monte Carlo for BER at high diversity and high SNR cannot reach the
  target precision within a practical budget; the report flags those points as
  "not converged" warnings.
* Code changes do not invalidate the cache automatically: bump the plugin `version`.

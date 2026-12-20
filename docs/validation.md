# Cross-validation

Run automatically for every scenario. The rules are documented in
`linkeval.validation.crossval`:

| Check | Engines | Passes when | Severity on failure |
| --- | --- | --- | --- |
| `analytical_vs_numerical` | analytical, numerical | relative error <= `rtol_analytical_numerical` | alert |
| `mc_ci_contains_reference` | Monte Carlo (gamma, symbol) | reference inside the MC CI | alert; warning if MC did not converge; info for Gray-approximate BER |
| `asymptote_ratio` | asymptotic | \(|P_{asym}/P - 1| \le\) `asym_rtol` at SNR >= `high_snr_from_db` | alert |
| `asymptote_gap` | asymptotic (rates) | \(|C_{asym} - C| \le\) `capacity_atol` | alert |
| `diversity_slope` | asymptotic | local slope of the reference matches \(-G_d\) within `slope_tol` | alert |

With 99% Monte Carlo intervals, about 1% of the MC checks fail by chance; a single
isolated MC alert is expected in large sweeps. `strict: true` turns alerts into a
non-zero exit code, which the CI uses for the reference scenarios.

# Engines and asymptotics

## Monte Carlo

* **Gamma level**: samples \(X\) and averages the conditional metric (for BER this is the
  conditional-expectation estimator \(E[P(\gamma)]\), which has lower variance than
  counting errors). Mean estimators use a CLT interval; probabilities use the Wilson
  interval [@Wilson1927].
* **Symbol level**: random symbols, complex gains \(h\) with \(|h|^2 \sim X\), AWGN with
  \(N_0 = 1/\bar\gamma\), equalisation \(y/h\), ML slicing, error counting. This is the
  only engine that measures the exact Gray BER.
* **Stopping rule**: stop when the CI half-width is at most `rel_ci` times the estimate
  and at least `min_events` events were seen; otherwise stop at `max_samples` and
  report `budget_exhausted`.
* **Importance sampling** (outage): draws \(sX\) with \(s = \min(1, 2x_{th})\) and weights
  \(f_X(x)/(f_X(x/s)/s)\). Requires a PDF. The variance is finite for Rayleigh, Rice and
  Nakagami because only the region \(x < x_{th}\) carries weight.
* **Reproducibility**: the stream of every (point, metric, engine) is
  `SeedSequence([seed, hash])`, so results do not depend on execution order or the
  number of workers.

## Asymptotic engine

If \(f_X(x) = a x^t + o(x^t)\) as \(x\to 0\), then for any conditional error
\(P(\gamma)\) that decays fast enough [@WangGiannakis2003]:

\[
\bar P \approx a\,\bar\gamma^{-(t+1)}\int_0^\infty u^t P(u)\,du = (G_c\,\bar\gamma)^{-G_d},
\qquad G_d = t+1,\quad G_c = \left(a\int_0^\infty u^t P(u)\,du\right)^{-1/(t+1)} .
\]

For a Craig term the inner integral is
\(\frac{\Gamma(t+1)}{\pi g^{t+1}}\int_0^{\theta}\sin^{2(t+1)}\theta\,d\theta\), computed
numerically. Check: BPSK in Rayleigh gives \(\bar P \approx 1/(4\bar\gamma)\),
\(G_d = 1\), \(G_c = 4\). Outage: \(P_{out} \approx a\,x_{th}^{t+1}/(t+1)\).

Validity: \(\bar\gamma \to \infty\). AWGN and models without polynomial behaviour at the
origin (for example log-normal shadowing, Phase 3) have no finite diversity order; the
engine reports "not applicable".

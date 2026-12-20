# Outage and capacity

## Outage probability

\(P_{out} = P[\gamma < \gamma_{th}] = F_X(\gamma_{th}/\bar\gamma)\), with the threshold
given in dB or from a target rate, \(\gamma_{th} = 2^R - 1\) [@Goldsmith2005], Ch. 4.
The numerical engine integrates the PDF with the substitution \(x = x_{th}v^2\), which
removes the \(x^{m-1}\) singularity of Nakagami-m with \(m<1\).

## Ergodic capacity

With CSI at the receiver only, \(\bar C = E[\log_2(1+\gamma)]\) [@Goldsmith2005], Ch. 4.
The numerical engine uses the integration-by-parts form, which needs only the CDF:

\[
\bar C = \frac{1}{\ln 2}\int_0^\infty \frac{\bar\gamma\,(1 - F_X(x))}{1 + \bar\gamma x}\,dx .
\]

Closed forms: Rayleigh \(\bar C = \log_2(e)\, e^{1/\bar\gamma} E_1(1/\bar\gamma)\)
[@Lee1990]; Nakagami-m with integer m
\(\bar C = \log_2(e)\, e^{\mu}\sum_{k=0}^{m-1}\mu^k\,\Gamma(-k,\mu)\), \(\mu = m/\bar\gamma\)
[@AlouiniGoldsmith1999] (checked against quadrature). Rice: numerical only.

High-SNR expansion [@LozanoTulinoVerdu2005]:
\(\bar C \approx \log_2\bar\gamma + E[\log_2 X]\), i.e. slope 1 bit per 3 dB and power
offset \(-E[\log_2 X]\) (Rayleigh: \(\gamma_E/\ln 2 \approx 0.83\) bit; Nakagami:
\((\ln m - \psi(m))/\ln 2\)).

## Outage capacity

\(C_\varepsilon = \log_2(1 + \bar\gamma F_X^{-1}(\varepsilon))\). Closed forms for
Rayleigh and Nakagami-m (inverse regularised gamma); the numerical engine solves
\(F_X(x)=\varepsilon\) with Brent's method; the Monte Carlo engine uses the empirical
quantile with a distribution-free order-statistic interval. Small-\(\varepsilon\)
expansion: \(x_\varepsilon \approx (\varepsilon (t+1)/a)^{1/(t+1)}\).

# Fading models

All models describe the normalised power gain \(X = |h|^2\) with \(E[X]=1\); the SNR is
\(\gamma = \bar\gamma X\). Sources: [@SimonAlouini2005], Sec. 2.2.1 and Table 2.2;
near-zero parameterisation from [@WangGiannakis2003].

| Model | PDF \(f_X(x)\) | MGF \(M_X(s)\) | \(f_X(x) \approx a x^t\) | Validity |
| --- | --- | --- | --- | --- |
| AWGN | \(\delta(x-1)\) | \(e^{s}\) | none (no fading) | - |
| Rayleigh | \(e^{-x}\) | \(1/(1-s)\) | \(a=1,\ t=0\) | - |
| Nakagami-m | \(\frac{m^m x^{m-1}}{\Gamma(m)}e^{-mx}\) | \((1-s/m)^{-m}\) | \(a=m^m/\Gamma(m),\ t=m-1\) | \(m \ge 1/2\) |
| Rice | \((1+K)e^{-K}e^{-(1+K)x} I_0\!\big(2\sqrt{K(1+K)x}\big)\) | \(\frac{1+K}{1+K-s}\exp\!\big(\frac{Ks}{1+K-s}\big)\) | \(a=(1+K)e^{-K},\ t=0\) | \(K \ge 0\) |

CDFs: Rayleigh \(1-e^{-x}\); Nakagami \(P(m, mx)\) (regularised lower incomplete gamma);
Rice \(1 - Q_1(\sqrt{2K}, \sqrt{2(1+K)x})\), computed through the non-central
chi-square distribution, \(2(1+K)X \sim \chi'^2_2(2K)\).

Limits used as tests: Nakagami \(m=1\) and Rice \(K=0\) equal Rayleigh; \(m\to\infty\) and
\(K\to\infty\) tend to AWGN.

Every model is checked statistically: Kolmogorov-Smirnov test of samples against the CDF,
moments and MGF against numerical integration of the PDF, PPF against the CDF, and the
near-zero constants against the PDF at \(x = 10^{-7}\).

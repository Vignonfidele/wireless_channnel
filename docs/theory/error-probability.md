# Error probability

## Craig form

All Phase 2 modulations use coherent detection with perfect CSI. Their error
probability conditioned on \(\gamma\) is a sum of Craig terms [@Craig1991]:

\[
P(\gamma) = \sum_i c_i \,\frac{1}{\pi}\int_0^{\theta_i} \exp\!\left(-\frac{g_i\,\gamma}{\sin^2\theta}\right) d\theta .
\]

With \(\theta = \pi/2\) a term is \(c\,Q(\sqrt{2g\gamma})\); with \(\theta=\pi/4\) it is
\(c\,Q^2(\sqrt{2g\gamma})\).

| Modulation | Quantity | Terms \((c, g, \theta)\) | Exact? |
| --- | --- | --- | --- |
| BPSK | BER = SER | \((1, 1, \pi/2)\) | yes |
| QPSK (Gray) | BER | \((1, 1/2, \pi/2)\) | yes |
| QPSK | SER | \((2, 1/2, \pi/2), (-1, 1/2, \pi/4)\) | yes |
| M-PSK | SER | \((1, \sin^2(\pi/M), (M-1)\pi/M)\) | yes |
| M-QAM (square) | SER | \((4q, g, \pi/2), (-4q^2, g, \pi/4)\), \(q = 1-1/\sqrt M\), \(g = \frac{3}{2(M-1)}\) | yes |
| M-PSK, M-QAM | BER | SER terms divided by \(\log_2 M\) | Gray approximation |

Sources: [@SimonAlouini2005], Ch. 4 and 8; [@ProakisSalehi2008], Sec. 4.3.

## Averaging over fading (MGF approach)

Exchanging the integrals gives [@SimonAlouini2005], Ch. 9:

\[
\bar P = \sum_i c_i\,\frac{1}{\pi}\int_0^{\theta_i} M_X\!\left(-\frac{g_i\,\bar\gamma}{\sin^2\theta}\right) d\theta .
\]

The numerical engine evaluates this finite integral with Gauss-Legendre (doubling the
nodes until the relative change is below `rtol`, falling back to adaptive QUADPACK).

## Closed forms in the library

| Fading | Term | Expression | Validity |
| --- | --- | --- | --- |
| AWGN | \(\theta=\pi/2,\pi/4\) | \(Q(\sqrt{2g\bar\gamma})\), \(Q^2(\cdot)\) | M-PSK with M >= 8 has no closed form |
| Rayleigh | any \(\theta\in(0,\pi)\) | \(\frac{\theta}{\pi} - \frac{1}{\pi}\sqrt{\frac{c}{1+c}}\left[\arctan\!\left(\sqrt{\tfrac{1+c}{c}}\tan\theta\right) + \pi\,\mathbb 1_{\theta>\pi/2}\right]\), \(c = g\bar\gamma\) | all Phase 2 modulations |
| Nakagami-m, integer m | \(\theta=\pi/2\) | \(\left(\frac{1-\mu}{2}\right)^m \sum_{k=0}^{m-1}\binom{m-1+k}{k}\left(\frac{1+\mu}{2}\right)^k\), \(\mu=\sqrt{\frac{c}{1+c}}\), \(c = g\bar\gamma/m\) | BPSK, QPSK BER |
| Nakagami-m, any m | \(\theta=\pi/2\) | \(\frac{\sqrt{c/\pi}\,\Gamma(m+\frac12)}{2(1+c)^{m+1/2}\Gamma(m+1)}\,{}_2F_1\!\left(1, m+\tfrac12; m+1; \tfrac{1}{1+c}\right)\) | \(m \ge 1/2\) |

The Rayleigh expression follows from the antiderivative of
\(\sin^2\theta/(\sin^2\theta + c)\); the Nakagami expressions are from
[@SimonAlouini2005], Ch. 5. All are checked against high-precision quadrature in the
regression tests. Rice error probabilities and Nakagami \(Q^2\)/M-PSK terms have no
entry: the analytical engine reports "not applicable" and the numerical engine is the
reference.

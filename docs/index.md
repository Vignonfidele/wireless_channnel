# linkeval

linkeval evaluates the performance of wireless and satellite links along four
independent paths and compares them automatically:

1. **Analytical**: closed-form expressions, each with its reference and validity domain.
2. **Numerical**: quadrature (Gauss-Legendre, -Chebyshev, -Laguerre, -Hermite, adaptive)
   with error control and automatic fallback.
3. **Monte Carlo**: on the instantaneous SNR and at waveform (symbol) level, with
   confidence intervals, a precision-based stopping rule and importance sampling.
4. **Asymptotic**: high-SNR expansion \(P \approx (G_c\,\bar\gamma)^{-G_d}\) with
   automatic diversity order and coding gain.

Every run produces a cross-validation report: if two engines disagree beyond the
tolerance, you are told where and by how much.

## Status

| Phase | Content | State |
| --- | --- | --- |
| 1 | Architecture, folder layout, configuration schema | done |
| 2 | Core; AWGN, Rayleigh, Rice, Nakagami-m; BER/SER, outage, capacity; four engines; cross-validation | done |
| 3 | Generalised and composite fading, satellite (LEO/Doppler/NTN), diversity, MIMO | planned |
| 4 | Web GUI, automatic reports, GPU and performance work | planned |

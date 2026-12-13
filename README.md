# 2x2 MIMO-OFDM link simulator

I wrote this to understand how a MIMO-OFDM receiver actually works, end to end, without relying on a toolbox. Everything is plain NumPy. The link has two transmit and two receive antennas, 16-QAM, 64 subcarriers and a multipath channel, which is roughly the structure LTE, 5G NR and Wi-Fi use at the physical layer.

```
bits -> 16-QAM -> [pilots | data] -> IFFT + CP -> 2x2 multipath channel -> + noise
                                                                            |
bits <- QAM demap <- ZF / MMSE detection <- channel estimation <- FFT, remove CP
```

The whole link is set up through one config object:

```python
from mimo_ofdm import LinkConfig, simulate
import numpy as np

cfg = LinkConfig(N=64, cp=16, L=8, Nt=2, Nr=2, M=16, estimator="lmmse", detector="mmse")
simulate(cfg, snr_db=20, n_frames=100, rng=np.random.default_rng(0))
# {'ber': ..., 'nmse_db': ...}
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # 9 tests
python scripts/run_all.py    # regenerates figures/ in about 20 s
```

## 1. Why OFDM works

A multipath channel convolves the signal with its impulse response. With a cyclic prefix at least as long as the channel, that becomes a circular convolution, y = Cx, where C is a circulant matrix. Circulant matrices are diagonalised by the DFT matrix:

$$C = F^H \,\Lambda\, F, \qquad \Lambda = \mathrm{diag}(\mathrm{FFT}(h))$$

So after the IFFT at the transmitter and the FFT at the receiver, each subcarrier sees a single complex gain: Y[k] = H[k] X[k] + W[k]. With two antennas on each side, each subcarrier is a small 2x2 problem instead of one big convolution.

![](figures/1_ofdm_diagonalisation.png)

## 2. Undoing the mixing on each subcarrier

On one subcarrier, y = Hs + w, and each receive antenna hears both transmitted streams.

- Zero forcing: ŝ = (HᴴH)⁻¹Hᴴy. This is the least-squares solution. It removes the mixing completely but blows up the noise when H is badly conditioned.
- MMSE: ŝ = (HᴴH + σ²I)⁻¹Hᴴy. The σ²I term stops that from happening and gives a better trade-off between leftover interference and noise.

![](figures/2_constellations.png)

## 3. Estimating the channel from pilots

The receiver has to learn H before it can equalise anything. Each transmit antenna sends known pilots in its own OFDM symbol. Because the channel only has L taps in time, the pilot observations are linear in those taps:

$$y_p = \mathrm{diag}(x_p)\,F_L[p,:]\; h + w = A h + w$$

I compared four ways of solving for h:

| Estimator | How | When it helps |
|---|---|---|
| LS per subcarrier | Ĥ[k] = Y[k]/X[k] | Simple, but the error equals the noise level |
| LS in the delay domain | ĥ = A⁺y | Needs at least L pilots. Projecting onto the L taps removes most of the noise (10·log₁₀(N/L) dB). |
| LMMSE | ĥ = R_h Aᴴ(A R_h Aᴴ + σ²I)⁻¹y | Uses the average tap powers as a prior; helps at low SNR |
| OMP | Greedy sparse least squares | When the channel has only a few strong paths |

![](figures/3_channel_estimation.png)

With pilots on every subcarrier (left), the delay-domain projection gives the expected 10·log₁₀(64/8) = 9 dB improvement. LMMSE adds little on top once there are that many pilots.

The right plot is the more interesting one. The channel there has 3 paths spread over 16 taps. LS and LMMSE need at least 16 pilots, one per unknown, and at exactly 16 the system is badly conditioned, which is the spike in the LS curve. OMP first finds which 3 taps are active and then only solves for those. With 16 pilots it reaches −25 dB, better than LS manages with 32.

One thing that tripped me up: OMP fails if the pilots are evenly spaced. With spacing D = N/P, delays l and l + D produce identical pilot observations, so the problem is ambiguous no matter how sparse the channel is. With 8 evenly spaced pilots the error was +0.3 dB; with 8 irregularly placed ones it dropped to −11 dB. `pilot_positions()` in `link.py` handles this.

## 4. Bit error rate, end to end

![](figures/4_ber.png)

MMSE is better than ZF at every SNR, but the two curves have the same slope. A 2x2 linear receiver only gets diversity order Nr − Nt + 1 = 1, so neither escapes that.

There's also a small detail that took a while to notice. The MMSE output is biased: on average it returns b·s with b < 1, which shrinks the 16-QAM grid toward the centre. Dividing by b before the hard decision, as real receivers do, gives a small but consistent gain.

Using an estimated channel instead of the true one costs about 1 dB with delay-domain LS or LMMSE, and about 4 dB with plain per-subcarrier LS. So the estimation gains from section 3 show up directly in the error rate.

## 5. If the transmitter knew the channel

On each subcarrier H = UΣVᴴ. If the transmitter sends x = Vs and the receiver multiplies by Uᴴ, the 2x2 channel splits into two independent scalar channels with gains σ₁² and σ₂². The remaining question is how to spread the power over all 64 × 2 of them. Water-filling, pᵢ = (μ − σ²/λᵢ)⁺, maximises the total rate.

![](figures/5_capacity.png)

Going from one antenna to two on each side doubles the slope of the capacity curve: 17.8 vs 9.2 bit/s/Hz at 30 dB. Knowing the channel at the transmitter is worth the most at low SNR. At 0 dB it adds about 25%, and water-filling switches off 47 of the 128 weakest modes (right plot). At high SNR, equal power is already close to optimal.

## Notes

A few things here go past the textbook version of each block:
- The simulation runs in the time domain with a real cyclic prefix, rather than assuming Y = HX + W from the start.
- Pilots are time-orthogonal across antennas, and each link is estimated separately.
- The MMSE detector removes its own bias before deciding on symbols.
- Water-filling is done jointly across subcarriers and spatial modes.

Things I'd like to add: soft-output detection feeding an LDPC decoder, a time-varying channel, and PAPR/ADC clipping effects at the receiver.

## Code layout

```
mimo_ofdm/
  link.py         LinkConfig and simulate(): transmitter, channel and receiver
  ofdm.py         DFT matrix, circulant channel, IFFT+CP / FFT
  estimation.py   LS (per subcarrier / delay domain), LMMSE, OMP
  mimo.py         ZF, MMSE, water-filling, capacity
  channel.py      multipath (dense / sparse), AWGN
  modulation.py   Gray-coded QAM
scripts/          one script per figure; run_all.py runs them all
tests/            checks against known results: the DFT diagonalises C, a noiseless link has zero errors,
                  LS error = 1/SNR, OMP recovers a sparse channel exactly, water-filling optimality
```

## References

- A. K. Jagannatham, *Applied Linear Algebra for Signal Processing, Data Analytics and Machine Learning*, NPTEL, IIT Kanpur.

MIT License

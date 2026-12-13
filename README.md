# MIMO-OFDM Link from Linear Algebra

A complete **2×2 MIMO-OFDM transceiver** written from scratch in NumPy. This is the physical-layer structure that 4G LTE, 5G NR and Wi-Fi are built on. Every receiver block is one idea from *Applied Linear Algebra for Signal Processing, Data Analytics and Machine Learning* (NPTEL, Prof. A. K. Jagannatham, IIT Kanpur), applied to a real link and checked against theory.

```
bits ─► 16-QAM ─► [pilots | data] ─► IFFT + CP ─► 2x2 multipath channel ─► + noise
                                                                              │
bits ◄─ QAM demap ◄─ ZF / MMSE detection ◄─ channel estimation ◄─ FFT, remove CP
                     (per subcarrier)       (LS / LMMSE / OMP)
```

| Stage | Linear-algebra idea | Course week |
|---|---|---|
| 1. OFDM | A circulant matrix is diagonalised by the DFT matrix | 2, 3, 8 |
| 2. Equalisation | Pseudo-inverse (ZF) and regularised inverse (MMSE) | 5, 6 |
| 3. Channel estimation | Least squares, LMMSE estimation, OMP sparse recovery | 5, 6, 11 |
| 4. End-to-end BER | Everything together | 5, 6, 8 |
| 5. Precoding | SVD and water-filling | 4 |

Every result below comes from one configurable link:

```python
from mimo_ofdm import LinkConfig, simulate
import numpy as np

cfg = LinkConfig(N=64, cp=16, L=8, Nt=2, Nr=2, M=16, estimator="lmmse", detector="mmse")
simulate(cfg, snr_db=20, n_frames=100, rng=np.random.default_rng(0))
# -> {'ber': ..., 'nmse_db': ...}
```

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # 9 theory checks
python scripts/run_all.py    # regenerates figures/ in about 20 s
```

---

## 1 · OFDM: turning one hard channel into 64 easy ones

Multipath means the receiver sees a convolution `y = h * x`. A cyclic prefix of length ≥ L turns this into **circular** convolution, `y = C x`, where `C` is a circulant matrix. The columns of the DFT matrix are eigenvectors of every circulant matrix:

$$C = F^H \,\Lambda\, F, \qquad \Lambda = \mathrm{diag}(\mathrm{FFT}(h))$$

So an IFFT at the transmitter and an FFT at the receiver leave `Y[k] = H[k] X[k] + W[k]`. Each subcarrier is a flat channel, and in MIMO each one is a small 2×2 matrix problem.

![](figures/1_ofdm_diagonalisation.png)

## 2 · Equalisation: undoing the 2×2 mixing on each subcarrier

On subcarrier `k`, `y = H s + w`. Each receive antenna gets a mixture of both transmitted streams (second panel).

| | Estimate | Idea |
|---|---|---|
| ZF | `ŝ = (HᴴH)⁻¹Hᴴ y` | Least-squares solution. It removes the mixing exactly but amplifies noise when `H` is ill-conditioned. |
| MMSE | `ŝ = (HᴴH + σ²I)⁻¹Hᴴ y` | Minimises `E‖s − ŝ‖²`. The `σ²I` term regularises the inverse. |

![](figures/2_constellations.png)

## 3 · Channel estimation: learning `H` from pilots

The receiver needs `H[k]` before it can equalise. In this simulation each transmit antenna sends known pilots in its own OFDM symbol. The channel has only `L` taps in time, so the pilot observations are linear in those taps:

$$y_p = \underbrace{\mathrm{diag}(x_p)\,F_L[p,:]}_{A}\; h + w$$

| Estimator | Formula | When it works |
|---|---|---|
| LS per subcarrier | `Ĥ[k] = Y[k]/X[k]` | Always, but noisy: NMSE = 1/SNR |
| LS in delay domain | `ĥ = A⁺ y` | When there are more pilots than taps (P ≥ L). It projects noise onto an L-dimensional subspace and gains **10·log₁₀(N/L) dB**. |
| LMMSE | `ĥ = R_h Aᴴ(A R_h Aᴴ + σ²I)⁻¹ y` | Adds prior knowledge of the tap powers; helps at low SNR. |
| OMP | Greedy sparse least squares | When the channel has a few strong paths. It needs far fewer pilots. |

![](figures/3_channel_estimation.png)

**(a) Full pilots.**
- The delay-domain projection gives the predicted 10·log₁₀(64/8) = **9 dB** improvement over per-subcarrier LS.
- With this many pilots, LMMSE adds little on top (≈0.7 dB at 0 dB SNR). The subspace projection already does most of the work.

**(b) Fewer pilots, sparse channel** (3 paths spread over 16 taps):
- LS and LMMSE need at least 16 pilots, one per unknown tap. At exactly P = L the square system is badly conditioned, which causes the LS spike in the plot.
- OMP finds the 3 active taps first and then solves a 3-unknown problem. **With 16 pilots it reaches −25 dB, better than LS with 32 pilots (−21 dB). That is half the pilot overhead.**
- Practical catch: OMP needs **irregular** pilot positions. A regular comb with spacing `D = N/P` makes delays `l` and `l + D` indistinguishable, because the columns of `A` repeat. With 8 comb pilots OMP gets only +0.3 dB NMSE, compared with −11 dB using irregular positions. See `pilot_positions()` in `link.py`.

## 4 · End-to-end bit error rate

![](figures/4_ber.png)

- **(a)** MMSE beats ZF at every SNR. Both slopes are the same because a 2×2 linear receiver has diversity order `Nr − Nt + 1 = 1`.
- MMSE output is biased: `E[ŝ|s] = b·s` with `b < 1`, which shrinks the 16-QAM grid. Dividing by `b`, as real receivers do, gives a small extra gain.
- **(b)** Estimating the channel costs about **1 dB** with delay-domain LS or LMMSE, against about **4 dB** with per-subcarrier LS. Stage 3's NMSE gain turns directly into a BER gain here.

## 5 · If the transmitter knew the channel: SVD + water-filling

On each subcarrier `H = U Σ Vᴴ`. If the transmitter sends `x = V s` and the receiver applies `Uᴴ`, the 2×2 channel becomes **two independent scalar channels** with gains `σ₁², σ₂²`. Then the question is how to spread power over all 64 × 2 parallel channels. Water-filling, `pᵢ = (μ − σ²/λᵢ)⁺`, maximises `Σ log₂(1 + λᵢpᵢ/σ²)`.

![](figures/5_capacity.png)

- Two antennas on each side **double** the capacity slope: 17.8 vs 9.2 bit/s/Hz at 30 dB.
- Channel knowledge at the transmitter matters at **low SNR**: +25% at 0 dB, where water-filling switches off 47 of 128 weak modes (right panel). At high SNR, equal power is already near-optimal.

---

## Beyond the course

These go somewhat past the lecture material:
- Time-domain simulation with a real cyclic prefix, instead of assuming `Y = HX + W`.
- Time-orthogonal MIMO pilots and per-link estimation.
- Unbiased MMSE for QAM decisions.
- Why compressive-sensing pilots must be irregular (delay aliasing).
- Joint space-frequency water-filling over all (subcarrier, eigen-mode) pairs.

## Code

```
mimo_ofdm/
  link.py         LinkConfig + simulate(): the whole transmitter / channel / receiver
  ofdm.py         DFT matrix, circulant channel, IFFT+CP / FFT
  estimation.py   LS (per subcarrier / delay domain), LMMSE, OMP
  mimo.py         ZF, MMSE, water-filling, capacity
  channel.py      multipath (dense / sparse), AWGN
  modulation.py   Gray-coded QAM
scripts/          s1 ... s5, one per stage; run_all.py
tests/            theory checks: DFT diagonalises C, noiseless link is error-free,
                  LS NMSE = 1/SNR, OMP exact recovery, water-filling KKT conditions
```

## Reference

A. K. Jagannatham, *Applied Linear Algebra for Signal Processing, Data Analytics and Machine Learning*, NPTEL, IIT Kanpur.

MIT License

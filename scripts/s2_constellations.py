"""Stage 2 - What the receiver sees: frequency-selective MIMO channel, then ZF / MMSE equalisation.
Course: Week 5 (least squares / pseudo-inverse), Week 6 (LMMSE)."""
import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from mimo_ofdm import LinkConfig, modulation, simulate
from mimo_ofdm.plotting import save

SNR = 22
base = LinkConfig(estimator="perfect", n_data=20)
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
r = simulate(base, SNR, 1, np.random.default_rng(7), keep_symbols=True)
for i, j in np.ndindex(2, 2):
    ax[0].plot(np.abs(r["H"][:, i, j]), label=f"$H_{{{i+1}{j+1}}}$")
ax[0].set_xlabel("subcarrier"); ax[0].set_title("|H[k]| of the 4 links"); ax[0].legend(fontsize=8, ncol=2)
ax[1].plot(r["rx"].real, r["rx"].imag, ".", ms=2); ax[1].set_title("Rx antenna 1, before equalisation")
for a, det, name in [(ax[2], "zf", "after ZF"), (ax[3], "mmse", "after MMSE")]:
    rr = simulate(LinkConfig(estimator="perfect", detector=det, n_data=20), SNR, 1,
                  np.random.default_rng(7), keep_symbols=True)
    a.plot(rr["eq"].real, rr["eq"].imag, ".", ms=2, alpha=0.5)
    c = modulation.qam_constellation(16)
    a.plot(c.real, c.imag, "r+", ms=10)
    a.set_title(f"stream 1 {name}"); a.set_xlim(-2, 2); a.set_ylim(-2, 2)
for a in ax[1:]:
    a.set_aspect("equal")
fig.suptitle(f"2x2 MIMO-OFDM, 16-QAM, SNR {SNR} dB", )
save(fig, "2_constellations")

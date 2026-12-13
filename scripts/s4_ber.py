"""Stage 4 - End-to-end bit error rate: which detector, and how much does channel estimation cost?
Course: Weeks 5, 6, 8 together."""
import _path  # noqa: F401
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from mimo_ofdm import LinkConfig, sweep
from mimo_ofdm.plotting import save

snrs = np.arange(0, 37, 3)
FR = 150
cfg = LinkConfig()


def plot(a, c, mk, lab):
    b = sweep(c, snrs, FR, seed=1); b[b == 0] = np.nan
    a.semilogy(snrs, b, mk, label=lab, ms=4)
    print(f"{lab:38s} BER @ 24 dB: {b[8]:.2e}")


fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for det, mk, lab in [("zf", "o-", "ZF"), ("mmse_biased", "s--", "MMSE (biased)"), ("mmse", "^-", "MMSE (unbiased)")]:
    plot(ax[0], replace(cfg, estimator="perfect", detector=det), mk, lab)
ax[0].set_title("(a) detectors, perfect channel knowledge")
for est, mk, lab in [("perfect", "k-", "perfect CSI"), ("lmmse", "^-", "LMMSE estimate"),
                     ("ls_dft", "o--", "LS delay-domain estimate"), ("ls", "s-", "LS per-subcarrier estimate")]:
    plot(ax[1], replace(cfg, estimator=est), mk, lab)
ax[1].set_title("(b) MMSE detector, estimated channel")
for a in ax:
    a.set_xlabel("SNR per stream [dB]"); a.legend(fontsize=8); a.set_ylim(3e-4, 0.5)
ax[0].set_ylabel("BER")
fig.suptitle("2x2 MIMO-OFDM, N=64, CP=16, 16-QAM, 8-tap Rayleigh channel", )
save(fig, "4_ber")

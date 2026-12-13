"""Stage 3 - Channel estimation from pilots: LS -> delay-domain LS -> LMMSE -> OMP.
Course: Week 5 (least squares), Week 6 (LMMSE estimation), Week 11 (compressive sensing, OMP)."""
import _path  # noqa: F401
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from mimo_ofdm import LinkConfig, sweep
from mimo_ofdm.plotting import save

FR = 40
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# (a) all 64 subcarriers carry pilots, dense 8-tap channel
snrs = np.arange(0, 31, 5)
dense = LinkConfig(n_data=1)
for est, mk, lab in [("ls", "s-", "LS per subcarrier"), ("ls_dft", "o-", "LS in delay domain (L=8 taps)"),
                     ("lmmse", "^-", "LMMSE")]:
    v = sweep(replace(dense, estimator=est), snrs, FR, key="nmse_db")
    ax[0].plot(snrs, v, mk, label=lab, ms=4)
    print(f"(a) {est:7s} NMSE @30 dB: {v[-1]:.1f} dB")
ax[0].set_xlabel("SNR [dB]"); ax[0].set_ylabel("channel NMSE [dB]")
ax[0].set_title("(a) full pilots, 8-tap channel"); ax[0].legend(fontsize=8)

# (b) sparse channel: 3 paths spread over 16 taps; how many pilots does each method need?
sparse = LinkConfig(n_data=1, L=16, channel="sparse", n_paths=3, pilot_layout="random")
pilots = np.array([6, 8, 10, 12, 16, 24, 32, 64])
for est, mk, lab in [("ls_dft", "o-", "LS in delay domain"), ("lmmse", "^-", "LMMSE"),
                     ("omp", "D-", "OMP (sparse recovery)")]:
    v = [sweep(replace(sparse, estimator=est, n_pilots=int(P)), [20], FR, key="nmse_db")[0] for P in pilots]
    ax[1].plot(pilots, v, mk, label=lab, ms=4)
    print(f"(b) {est:7s} NMSE with 8 pilots @20 dB: {v[1]:.1f} dB")
ax[1].set_ylim(-35, 5)
ax[1].axvline(16, color="k", ls=":", lw=1)
ax[1].text(16.5, 1, "P = L: square, ill-conditioned LS", fontsize=8)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(pilots, pilots)
ax[1].set_xlabel("pilot subcarriers per OFDM symbol"); ax[1].set_ylabel("channel NMSE [dB]")
ax[1].set_title("(b) 3-path sparse channel, irregular pilots, SNR 20 dB"); ax[1].legend(fontsize=8)
save(fig, "3_channel_estimation")

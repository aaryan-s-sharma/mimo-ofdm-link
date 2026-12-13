"""Stage 5 - If the transmitter knew the channel: SVD precoding + water-filling over space and frequency.
Course: Week 4 (SVD, MIMO beamforming, rate maximisation)."""
import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from mimo_ofdm import channel, mimo, ofdm
from mimo_ofdm.plotting import save

rng = np.random.default_rng(5)
N, L, REAL = 64, 8, 300
snrs = np.arange(-10, 31, 2)


def ofdm_channels(Nr, Nt):
    return np.moveaxis(ofdm.freq_response(channel.multipath(L, rng, size=(Nr, Nt)), N), -1, 0)


H1 = [ofdm_channels(1, 1) for _ in range(REAL)]
H2 = [ofdm_channels(2, 2) for _ in range(REAL)]
curves = {
    "1x1 OFDM": [np.mean([mimo.capacity_equal_power(H, s) for H in H1]) for s in 10 ** (snrs / 10)],
    "2x2, no CSI at Tx (equal power)": [np.mean([mimo.capacity_equal_power(H, s) for H in H2]) for s in 10 ** (snrs / 10)],
    "2x2, SVD + water-filling": [np.mean([mimo.capacity_waterfilling(H, s) for H in H2]) for s in 10 ** (snrs / 10)],
}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (k, v), mk in zip(curves.items(), ["s-", "o-", "D-"]):
    ax[0].plot(snrs, v, mk, label=k, ms=3)
    print(f"{k:34s} {v[snrs.tolist().index(0)]:.2f} bit/s/Hz @ 0 dB, {v[-1]:.1f} @ 30 dB")
ax[0].set_xlabel("SNR [dB]"); ax[0].set_ylabel("capacity [bit/s/Hz]"); ax[0].legend(fontsize=8)
ax[0].set_title("2 antennas each side ~ doubles the slope")

# Water-filling picture for one channel at 0 dB: N subcarriers x 2 eigen-modes
H = H2[0]
g = mimo.eigen_gains(H)                       # (N, 2)
p = mimo.water_filling(g, N * 1.0)
mu = (p + 1 / g)[p > 0][0]
k = np.arange(N)
for m, col in [(0, "tab:blue"), (1, "tab:orange")]:
    floor = 1 / g[:, m]
    ax[1].step(k, floor, where="mid", color=col, lw=1, label=f"$\\sigma^2/\\lambda$, mode {m+1}")
    ax[1].fill_between(k, floor, np.maximum(floor, mu), step="mid", color=col, alpha=0.35)
ax[1].axhline(mu, color="tab:red", ls="--", label=r"water level $\mu$")
ax[1].set_ylim(0, 2.5 * mu); ax[1].set_xlabel("subcarrier")
ax[1].set_title("water-filling over 64 subcarriers x 2 eigen-modes (0 dB)"); ax[1].legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.9)
print(f"modes switched off: {np.sum(p == 0)} of {p.size}")
save(fig, "5_capacity")

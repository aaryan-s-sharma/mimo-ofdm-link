"""Stage 1 - OFDM: the cyclic prefix makes the channel circulant, the DFT diagonalises it.
Course: Week 2 (matrices), Week 3 (eigendecomposition), Week 8 (FFT/IFFT matrices, OFDM)."""
import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from mimo_ofdm import channel, ofdm
from mimo_ofdm.plotting import save

rng = np.random.default_rng(1)
N, h = 32, channel.multipath(6, rng)
F, C = ofdm.dft_matrix(N), ofdm.circulant(h, N)
D = F @ C @ F.conj().T
print(f"off-diagonal energy of F C F^H: {np.linalg.norm(D - np.diag(np.diag(D))) / np.linalg.norm(D):.1e}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].imshow(np.abs(C)); ax[0].set_title("|C|  channel with CP = circulant")
ax[1].imshow(np.abs(D)); ax[1].set_title(r"$|F\,C\,F^H|$  = diagonal")
for a in ax[:2]:
    a.grid(False); a.set_xticks([]); a.set_yticks([])
ax[2].plot(np.abs(np.diag(D)), "o", ms=5, label="eigenvalues of C")
ax[2].plot(np.abs(ofdm.freq_response(h, N)), "-", label="|FFT(h)|")
ax[2].set_xlabel("subcarrier k"); ax[2].set_title("eigenvalues = channel frequency response"); ax[2].legend()
save(fig, "1_ofdm_diagonalisation")

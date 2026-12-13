"""OFDM as a matrix factorisation.

A cyclic prefix turns linear convolution with h into multiplication by a
circulant matrix C. Every circulant matrix is diagonalised by the unitary DFT
matrix F:   C = F^H diag(fft(h)) F.
So after IFFT at the transmitter and FFT at the receiver, a frequency-selective
channel becomes N independent flat channels  Y[k] = H[k] X[k] + W[k].
"""
import numpy as np


def dft_matrix(N: int) -> np.ndarray:
    """Unitary DFT matrix, F[k, n] = exp(-j 2 pi k n / N) / sqrt(N)."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N) / np.sqrt(N)


def circulant(h: np.ndarray, N: int) -> np.ndarray:
    """N x N circulant matrix whose first column is h zero-padded to N."""
    c = np.zeros(N, dtype=complex)
    c[: len(h)] = h
    return np.stack([np.roll(c, j) for j in range(N)], axis=1)


def freq_response(h: np.ndarray, N: int) -> np.ndarray:
    """Eigenvalues of the circulant channel = N-point DFT of h (last axis)."""
    return np.fft.fft(h, n=N, axis=-1)


def ofdm_modulate(X: np.ndarray, cp: int) -> np.ndarray:
    """X: (..., n_sym, N) frequency-domain symbols -> serial time samples (..., n_sym*(N+cp))."""
    x = np.fft.ifft(X, axis=-1, norm="ortho")
    x = np.concatenate([x[..., -cp:], x], axis=-1) if cp else x
    return x.reshape(*x.shape[:-2], -1)


def ofdm_demodulate(y: np.ndarray, N: int, cp: int) -> np.ndarray:
    """Inverse of ofdm_modulate: strip CP and take the unitary FFT."""
    y = y.reshape(*y.shape[:-1], -1, N + cp)[..., cp:]
    return np.fft.fft(y, axis=-1, norm="ortho")

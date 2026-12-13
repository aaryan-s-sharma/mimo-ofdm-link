"""Channel models: multipath (dense or sparse), flat Rayleigh MIMO, AWGN."""
import numpy as np


def crandn(*shape, rng):
    """Circularly-symmetric complex Gaussian with unit variance."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def exp_pdp(L: int, decay: float = 0.2) -> np.ndarray:
    """Exponential power-delay profile, normalised to unit total power."""
    p = np.exp(-decay * np.arange(L))
    return p / p.sum()


def multipath(L: int, rng, decay: float = 0.2, size=()) -> np.ndarray:
    """Dense L-tap Rayleigh channel with exponential PDP. Shape size + (L,)."""
    return crandn(*size, L, rng=rng) * np.sqrt(exp_pdp(L, decay))


def sparse_multipath(L: int, K: int, rng, decay: float = 0.05) -> np.ndarray:
    """K non-zero taps at random delays in [0, L), exponential power vs delay.

    Models the few dominant clusters seen in mmWave / wideband channels:
    long delay spread, but only a handful of significant paths.
    """
    h = np.zeros(L, dtype=complex)
    pos = np.sort(rng.choice(L, size=K, replace=False))
    h[pos] = crandn(K, rng=rng) * np.exp(-decay * pos / 2)
    return h / np.linalg.norm(h)


def rayleigh_mimo(Nr: int, Nt: int, rng, size=()) -> np.ndarray:
    """i.i.d. CN(0,1) MIMO channel matrices, shape size + (Nr, Nt)."""
    return crandn(*size, Nr, Nt, rng=rng)


def awgn(shape, noise_var: float, rng) -> np.ndarray:
    return np.sqrt(noise_var) * crandn(*shape, rng=rng)


def snr_to_noise_var(snr_db):
    return 10.0 ** (-np.asarray(snr_db) / 10.0)

"""Gray-coded square QAM mapping / hard-decision demapping."""
import numpy as np


def qam_constellation(M: int) -> np.ndarray:
    """Unit-average-energy, Gray-coded square M-QAM.

    Index b (integer value of the k = log2(M) bits) -> complex symbol.
    The first k/2 bits select the in-phase level, the last k/2 the quadrature level.
    """
    k = int(np.log2(M))
    m = int(np.sqrt(M))
    if m * m != M or 2**k != M:
        raise ValueError("M must be a square power of 2 (4, 16, 64, ...)")
    levels = np.arange(-(m - 1), m, 2, dtype=float)
    gray = np.arange(m) ^ (np.arange(m) >> 1)          # level index -> gray bits
    level_of_bits = np.empty(m)
    level_of_bits[gray] = levels                        # gray bits -> level
    half = k // 2
    b = np.arange(M)
    const = level_of_bits[b >> half] + 1j * level_of_bits[b & (m - 1)]
    return const / np.sqrt(np.mean(np.abs(const) ** 2))


def bits_to_symbols(bits: np.ndarray, M: int) -> np.ndarray:
    k = int(np.log2(M))
    idx = bits.reshape(-1, k) @ (1 << np.arange(k - 1, -1, -1))
    return qam_constellation(M)[idx]


def symbols_to_bits(symbols: np.ndarray, M: int) -> np.ndarray:
    """Minimum-Euclidean-distance hard decision."""
    const = qam_constellation(M)
    k = int(np.log2(M))
    flat = symbols.ravel()
    idx = np.empty(flat.size, dtype=int)
    for s in range(0, flat.size, 200_000):              # chunk to bound memory
        seg = flat[s:s + 200_000]
        idx[s:s + seg.size] = np.argmin(np.abs(seg[:, None] - const[None, :]), axis=1)
    return ((idx[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.int8).ravel()

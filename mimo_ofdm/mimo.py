"""MIMO receivers and transmit-side SVD / water-filling.

Per subcarrier the link is  y = H s + w,  H in C^{Nr x Nt}.  All detectors are batched
over leading axes, so one call equalises every subcarrier of every OFDM symbol.
"""
import numpy as np


def _herm(H):
    return np.swapaxes(H, -1, -2).conj()


def zf_detect(H, y):
    """Zero forcing (least squares): s = (H^H H)^-1 H^H y = H^+ y."""
    Hh = _herm(H)
    return np.linalg.solve(Hh @ H, Hh @ y[..., None])[..., 0]


def mmse_detect(H, y, noise_var, unbiased=True):
    """LMMSE: s = (H^H H + s^2 I)^-1 H^H y.

    The LMMSE estimate is biased toward 0 (E[s_hat_i | s_i] = b_i s_i, b_i < 1), which hurts
    multi-level QAM decisions. Dividing by b_i = [W H]_ii gives the unbiased MMSE used in practice.
    """
    Hh, Nt = _herm(H), H.shape[-1]
    G = Hh @ H
    A = G + noise_var * np.eye(Nt)
    s = np.linalg.solve(A, Hh @ y[..., None])[..., 0]
    if unbiased:
        s = s / np.real(np.diagonal(np.linalg.solve(A, G), axis1=-2, axis2=-1))
    return s


def water_filling(gains, total_power):
    """max sum log2(1 + g_i p_i)  s.t. sum p_i = P, p_i >= 0   ->   p_i = (mu - 1/g_i)^+."""
    g = np.asarray(gains, float).ravel()
    order = np.argsort(g)[::-1]
    inv = 1.0 / np.maximum(g[order], 1e-300)
    p = np.zeros_like(g)
    for n in range(len(g), 0, -1):
        mu = (total_power + inv[:n].sum()) / n
        if mu > inv[n - 1]:
            p[order[:n]] = mu - inv[:n]
            break
    return p.reshape(np.shape(gains))


def eigen_gains(H):
    """Squared singular values of every per-subcarrier channel: the parallel 'eigen-mode' gains
    obtained with SVD precoding x = V s and combining U^H y."""
    return np.linalg.svd(H, compute_uv=False) ** 2


def capacity_equal_power(H, snr):
    """No CSI at Tx: average over subcarriers of log2 det(I + snr/Nt H H^H). H: (N, Nr, Nt)."""
    Nr, Nt = H.shape[-2:]
    _, logdet = np.linalg.slogdet(np.eye(Nr) + snr / Nt * H @ _herm(H))
    return float(np.mean(logdet) / np.log(2))


def capacity_waterfilling(H, snr):
    """Full CSI at Tx: SVD per subcarrier, then water-fill the total power N*snr jointly
    over all (subcarrier, eigen-mode) pairs - i.e. across frequency AND space."""
    g = eigen_gains(H)                       # (N, min(Nr, Nt))
    p = water_filling(g, snr * H.shape[0])
    return float(np.sum(np.log2(1 + g * p)) / H.shape[0])

"""Pilot-based OFDM channel estimation: LS, LMMSE and OMP (compressive sensing).

Pilot model on subcarriers p:   y_p = diag(x_p) F_L[p, :] h + w = A h + w
where F_L[k, l] = exp(-j 2 pi k l / N) maps the L delay taps to frequency.
"""
import numpy as np


def delay_to_freq(N: int, L: int) -> np.ndarray:
    """N x L partial DFT basis F_L, so that H = F_L @ h."""
    return np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(L)) / N)


def pilot_matrix(Xp: np.ndarray, pilot_idx: np.ndarray, N: int, L: int) -> np.ndarray:
    return Xp[:, None] * delay_to_freq(N, L)[pilot_idx]


def ls_freq(Yp: np.ndarray, Xp: np.ndarray) -> np.ndarray:
    """Per-subcarrier LS: H_hat[k] = Y[k] / X[k]. Needs a pilot on every subcarrier used."""
    return Yp / Xp


def ls_time(Yp, Xp, pilot_idx, N, L) -> np.ndarray:
    """LS in the delay domain: h_hat = A^+ y.

    Over-determined (P >= L): projects noise onto an L-dim subspace -> ~10log10(N/L) dB gain
    over ls_freq ("DFT-based" estimator). Under-determined (P < L): minimum-norm solution.
    """
    A = pilot_matrix(Xp, pilot_idx, N, L)
    return np.linalg.lstsq(A, Yp, rcond=None)[0]


def lmmse_time(Yp, Xp, pilot_idx, N, L, Rh, noise_var) -> np.ndarray:
    """Bayesian LMMSE: h_hat = R_h A^H (A R_h A^H + s^2 I)^-1 y.

    Rh: (L,) diagonal of the tap covariance (power-delay profile) or (L, L) full matrix.
    """
    A = pilot_matrix(Xp, pilot_idx, N, L)
    Rh = np.diag(Rh) if np.ndim(Rh) == 1 else Rh
    G = A @ Rh @ A.conj().T + noise_var * np.eye(A.shape[0])
    return Rh @ A.conj().T @ np.linalg.solve(G, Yp)


def omp(A: np.ndarray, y: np.ndarray, noise_var: float | None = None,
        max_atoms: int | None = None) -> np.ndarray:
    """Orthogonal Matching Pursuit.

    Greedily picks the column most correlated with the residual, then re-solves
    LS on the selected support. Stops at max_atoms, or when the residual energy
    falls to the expected noise level P * noise_var.
    """
    P, L = A.shape
    max_atoms = max_atoms or P // 2
    col_norm = np.linalg.norm(A, axis=0)
    r, support = y.copy(), []
    x = np.zeros(L, dtype=complex)
    for _ in range(max_atoms):
        if noise_var is not None and np.vdot(r, r).real <= P * noise_var:
            break
        j = int(np.argmax(np.abs(A.conj().T @ r) / col_norm))
        if j in support:
            break
        support.append(j)
        coef = np.linalg.lstsq(A[:, support], y, rcond=None)[0]
        r = y - A[:, support] @ coef
    if support:
        x[support] = coef
    return x


def omp_time(Yp, Xp, pilot_idx, N, L, noise_var=None, max_atoms=None):
    return omp(pilot_matrix(Xp, pilot_idx, N, L), Yp, noise_var, max_atoms)


def nmse_db(H_hat, H) -> float:
    return 10 * np.log10(np.sum(np.abs(H_hat - H) ** 2) / np.sum(np.abs(H) ** 2))

"""The complete MIMO-OFDM link.

    bits -> QAM -> [pilots | data] -> IFFT + CP -> MIMO multipath channel -> AWGN
         -> remove CP + FFT -> channel estimation -> MIMO detection -> bits

Frame (block fading, channel constant over one frame):
    OFDM symbol t (t < Nt): pilots from Tx antenna t only (time-orthogonal pilots),
    remaining n_data symbols: data from all Tx antennas at once (spatial multiplexing).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import channel, estimation as est, mimo, modulation as mod, ofdm


@dataclass(frozen=True)
class LinkConfig:
    N: int = 64                 # subcarriers
    cp: int = 16                # cyclic-prefix length (samples)
    L: int = 8                  # channel taps (delay spread), must be <= cp
    Nt: int = 2                 # transmit antennas
    Nr: int = 2                 # receive antennas
    M: int = 16                 # QAM order
    n_data: int = 10            # data OFDM symbols per frame
    channel: str = "dense"      # "dense": L Rayleigh taps, exp. PDP | "sparse": n_paths taps in L
    n_paths: int = 3
    n_pilots: int | None = None # pilot subcarriers per pilot symbol (None = all N)
    pilot_layout: str = "comb"  # "comb": evenly spaced | "random": fixed irregular positions
    estimator: str = "lmmse"    # perfect | ls | ls_dft | lmmse | omp
    detector: str = "mmse"      # zf | mmse | mmse_biased


def draw_channel(cfg, rng):
    """Taps for every Rx-Tx pair, shape (Nr, Nt, L)."""
    if cfg.channel == "dense":
        return channel.multipath(cfg.L, rng, size=(cfg.Nr, cfg.Nt))
    h = [channel.sparse_multipath(cfg.L, cfg.n_paths, rng) for _ in range(cfg.Nr * cfg.Nt)]
    return np.array(h).reshape(cfg.Nr, cfg.Nt, cfg.L)


@lru_cache
def tap_prior(cfg):
    """Diagonal tap covariance E|h_l|^2 used by LMMSE: channel statistics, not the realisation."""
    if cfg.channel == "dense":
        return channel.exp_pdp(cfg.L)
    rng = np.random.default_rng(123)
    return np.mean([np.abs(channel.sparse_multipath(cfg.L, cfg.n_paths, rng)) ** 2
                    for _ in range(20000)], axis=0)


def pilot_positions(cfg):
    """Evenly spaced comb, or a fixed irregular set.

    With a comb of spacing D = N/P, delays l and l + D give identical pilot observations
    (the columns of A repeat), so any P < L comb is ambiguous - even for a sparse channel.
    Irregular positions break that aliasing, which is what compressive sensing needs.
    """
    P = cfg.n_pilots or cfg.N
    if cfg.pilot_layout == "random" and P < cfg.N:
        return np.sort(np.random.default_rng(2024).choice(cfg.N, P, replace=False))
    return np.round(np.arange(P) * cfg.N / P).astype(int)


def estimate(cfg, Yp, Xp, p, noise_var, H_true):
    """Frequency response of one Rx-Tx link from its pilot observations."""
    FL = est.delay_to_freq(cfg.N, cfg.L)
    if cfg.estimator == "perfect":
        return H_true
    if cfg.estimator == "ls":
        if len(p) != cfg.N:
            raise ValueError("per-subcarrier LS needs a pilot on every subcarrier")
        return est.ls_freq(Yp, Xp)
    if cfg.estimator == "ls_dft":
        return FL @ est.ls_time(Yp, Xp, p, cfg.N, cfg.L)
    if cfg.estimator == "lmmse":
        return FL @ est.lmmse_time(Yp, Xp, p, cfg.N, cfg.L, tap_prior(cfg), noise_var)
    if cfg.estimator == "omp":
        return FL @ est.omp_time(Yp, Xp, p, cfg.N, cfg.L, noise_var, max_atoms=2 * cfg.n_paths)
    raise ValueError(cfg.estimator)


def detect(cfg, H, Y, noise_var):
    if cfg.detector == "zf":
        return mimo.zf_detect(H, Y)
    return mimo.mmse_detect(H, Y, noise_var, unbiased=cfg.detector == "mmse")


def simulate(cfg: LinkConfig, snr_db: float, n_frames: int, rng, keep_symbols=False):
    """Run n_frames through the link. SNR is per stream: Es/N0 with unit-energy symbols.

    Returns dict with ber, nmse_db (channel estimation error) and, if keep_symbols,
    raw received / equalised data symbols of the last frame for constellation plots.
    """
    nv = 10 ** (-snr_db / 10)
    k = int(np.log2(cfg.M))
    p = pilot_positions(cfg)
    bit_err = n_bits = 0
    e_num = e_den = 0.0
    out = {}
    for _ in range(n_frames):
        # ---- transmitter -------------------------------------------------
        bits = rng.integers(0, 2, cfg.Nt * cfg.n_data * cfg.N * k)
        Xd = mod.bits_to_symbols(bits, cfg.M).reshape(cfg.Nt, cfg.n_data, cfg.N)
        Xp = np.exp(1j * (np.pi / 2 * rng.integers(0, 4, len(p)) + np.pi / 4))  # QPSK pilots
        X = np.zeros((cfg.Nt, cfg.Nt + cfg.n_data, cfg.N), complex)
        for t in range(cfg.Nt):
            X[t, t, p] = Xp
        X[:, cfg.Nt:] = Xd
        x = ofdm.ofdm_modulate(X, cfg.cp)                           # (Nt, samples)

        # ---- channel -----------------------------------------------------
        h = draw_channel(cfg, rng)
        n = x.shape[1]
        y = np.stack([sum(np.convolve(x[t], h[r, t])[:n] for t in range(cfg.Nt))
                      for r in range(cfg.Nr)])
        y = y + channel.awgn(y.shape, nv, rng)

        # ---- receiver ----------------------------------------------------
        Y = ofdm.ofdm_demodulate(y, cfg.N, cfg.cp)                  # (Nr, n_sym, N)
        H_true = ofdm.freq_response(h, cfg.N)                       # (Nr, Nt, N)
        H_hat = np.empty_like(H_true)
        for r in range(cfg.Nr):
            for t in range(cfg.Nt):
                H_hat[r, t] = estimate(cfg, Y[r, t, p], Xp, p, nv, H_true[r, t])
        e_num += np.sum(np.abs(H_hat - H_true) ** 2)
        e_den += np.sum(np.abs(H_true) ** 2)

        Hk = np.moveaxis(H_hat, -1, 0)                              # (N, Nr, Nt)
        Yd = np.moveaxis(Y[:, cfg.Nt:], 0, -1)                      # (n_data, N, Nr)
        S = detect(cfg, Hk[None], Yd, nv)                           # (n_data, N, Nt)
        bits_hat = mod.symbols_to_bits(np.moveaxis(S, -1, 0), cfg.M)
        bit_err += np.sum(bits_hat != bits)
        n_bits += bits.size
        if keep_symbols:
            out = {"rx": Yd[..., 0].ravel(), "eq": S[..., 0].ravel(), "H": np.moveaxis(H_true, -1, 0)}
    nmse_db = 10 * np.log10(e_num / e_den) if e_num > 0 else -np.inf
    return {"ber": bit_err / n_bits, "nmse_db": nmse_db, **out}


def sweep(cfg, snrs, n_frames, seed=0, key="ber"):
    rng = np.random.default_rng(seed)
    return np.array([simulate(cfg, s, n_frames, rng)[key] for s in snrs])

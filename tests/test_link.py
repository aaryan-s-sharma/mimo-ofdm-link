"""Theory checks: each block must reproduce a result you can derive by hand."""
import numpy as np
import pytest

from mimo_ofdm import LinkConfig, channel, estimation as est, mimo, modulation as mod, ofdm, simulate

rng = np.random.default_rng(0)


@pytest.mark.parametrize("M", [4, 16])
def test_qam_roundtrip_unit_energy(M):
    const = mod.qam_constellation(M)
    assert np.isclose(np.mean(np.abs(const) ** 2), 1)
    bits = rng.integers(0, 2, 4000 * int(np.log2(M)))
    assert np.array_equal(mod.symbols_to_bits(mod.bits_to_symbols(bits, M), M), bits)


def test_dft_diagonalises_circulant():
    N, h = 32, channel.multipath(6, rng)
    F = ofdm.dft_matrix(N)
    assert np.allclose(F @ ofdm.circulant(h, N) @ F.conj().T, np.diag(ofdm.freq_response(h, N)))


def test_cp_turns_convolution_into_multiplication():
    N, cp = 64, 16
    X = mod.bits_to_symbols(rng.integers(0, 2, 3 * N * 2), 4).reshape(3, N)
    h = channel.multipath(10, rng)
    y = np.convolve(ofdm.ofdm_modulate(X, cp), h)[: 3 * (N + cp)]
    assert np.allclose(ofdm.ofdm_demodulate(y, N, cp), ofdm.freq_response(h, N) * X)


def test_omp_exact_recovery_noiseless():
    N, L, K, P = 64, 16, 3, 12
    h = channel.sparse_multipath(L, K, rng)
    p = np.round(np.arange(P) * N / P).astype(int)
    Xp = np.ones(P)
    assert np.allclose(est.omp_time(est.pilot_matrix(Xp, p, N, L) @ h, Xp, p, N, L, max_atoms=K), h)


def test_detectors_noiseless():
    H = channel.rayleigh_mimo(2, 2, rng, size=(200,))
    s = mod.bits_to_symbols(rng.integers(0, 2, 200 * 2 * 4), 16).reshape(200, 2)
    y = np.einsum("nrt,nt->nr", H, s)
    assert np.allclose(mimo.zf_detect(H, y), s)
    assert np.allclose(mimo.mmse_detect(H, y, 1e-12), s, atol=1e-6)


def test_water_filling_kkt():
    g = np.array([5.0, 1.0, 0.1, 0.01])
    p = mimo.water_filling(g, 2.0)
    on = p > 0
    mu = (p + 1 / g)[on]
    assert np.isclose(p.sum(), 2) and np.allclose(mu, mu[0]) and np.all(1 / g[~on] >= mu[0])


def test_noiseless_link_is_error_free():
    cfg = LinkConfig(estimator="ls_dft", detector="zf")
    assert simulate(cfg, 200, 3, rng)["ber"] == 0


def test_ls_nmse_matches_theory():
    # per-subcarrier LS with unit-energy pilots: NMSE = noise variance = 1/SNR
    r = simulate(LinkConfig(estimator="ls"), 20, 100, rng)
    assert abs(r["nmse_db"] + 20) < 0.3

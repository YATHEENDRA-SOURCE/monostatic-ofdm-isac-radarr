"""
ofdm_transmitter.py
-------------------
Transmit resource grid X (M x N) of random communication data symbols.
"""

import numpy as np


def qpsk_constellation():
    return np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)


def qam16_constellation():
    lv = np.array([-3, -1, 1, 3])
    g = (lv[:, None] + 1j * lv[None, :]).ravel()
    return g / np.sqrt(np.mean(np.abs(g) ** 2))


def generate_tx_grid(M, N, modulation="qpsk", rng=None, seed=None):
    rng = np.random.default_rng(seed) if rng is None else rng
    const = {"qpsk": qpsk_constellation, "16qam": qam16_constellation}[modulation]()
    idx = rng.integers(0, len(const), size=(M, N))
    return const[idx], idx


def papr_db(X, oversample=4):
    """PAPR of the time-domain OFDM signal.

    Each symbol is converted to the time domain with an oversample*N-point
    IFFT (zero padding in frequency), which approximates the continuous-time
    peak; 4x oversampling is the usual choice [Han and Lee 2005].  Returns the
    per-symbol PAPR in dB (one value per OFDM symbol).
    """
    M, N = X.shape
    L = oversample * N
    Xp = np.zeros((M, L), dtype=complex)
    Xp[:, :N // 2] = X[:, :N // 2]          # keep the band centred,
    Xp[:, -(N - N // 2):] = X[:, N // 2:]   # zeros in the middle
    x = np.fft.ifft(Xp, axis=1)
    p = np.abs(x) ** 2
    return 10 * np.log10(p.max(axis=1) / p.mean(axis=1))


def noise_enhancement_db(modulation):
    """E[1/|X|^2] in dB: the noise power gain of element-wise division."""
    c = {"qpsk": qpsk_constellation, "16qam": qam16_constellation}[modulation]()
    return 10 * np.log10(np.mean(1 / np.abs(c) ** 2))

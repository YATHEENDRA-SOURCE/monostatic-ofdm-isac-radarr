"""
detection.py
------------
Two-dimensional cell-averaging CFAR (CA-CFAR) detection on the RDM, followed
by sub-bin refinement of every detected peak.

CA-CFAR [Finn and Johnson 1968; Richards 2014]: for each cell under test
(CUT) the noise power is estimated as the mean of N_ref reference cells in a
rectangular ring around it, separated from the CUT by guard cells.  The CUT
is declared a detection if its power exceeds alpha times that estimate, with

        alpha = N_ref (P_fa^(-1/N_ref) - 1),

which gives the design false-alarm probability P_fa for exponentially
distributed (Gaussian-noise) cells.  CFAR is run on the map without zero
padding, so that reference cells are not correlated by interpolation.

Refinement: three-point parabolic interpolation of the log-magnitude around
the peak of the zero-padded map [Jacobsen and Kootsookos 2007]:

        delta = 0.5 (y_-1 - y_+1) / (y_-1 - 2 y_0 + y_+1).
"""

import numpy as np


def cfar_alpha(n_ref, pfa):
    return n_ref * (pfa ** (-1.0 / n_ref) - 1.0)


def _box_sum(P, hv, hr):
    """Sum of P over a (2hv+1) x (2hr+1) box centred on every cell, with
    circular wrap in Doppler and zero padding in range."""
    Pv = np.concatenate([P[-hv:], P, P[:hv]], axis=0)
    Pp = np.pad(Pv, ((0, 0), (hr, hr)))
    S = np.cumsum(np.cumsum(Pp, axis=0), axis=1)
    S = np.pad(S, ((1, 0), (1, 0)))
    a, b = 2 * hv + 1, 2 * hr + 1
    return S[a:, b:] - S[:-a, b:] - S[a:, :-b] + S[:-a, :-b]


class CACFAR:
    def __init__(self, guard=(2, 3), train=(4, 8), pfa=1e-6):
        self.gv, self.gr = guard
        self.tv, self.tr = train
        self.pfa = pfa
        outer = (2 * (self.gv + self.tv) + 1) * (2 * (self.gr + self.tr) + 1)
        inner = (2 * self.gv + 1) * (2 * self.gr + 1)
        self.n_ref = outer - inner
        self.alpha = cfar_alpha(self.n_ref, pfa)

    def noise_estimate(self, P):
        outer = _box_sum(P, self.gv + self.tv, self.gr + self.tr)
        inner = _box_sum(P, self.gv, self.gr)
        n_ref = _box_sum(np.ones_like(P), self.gv + self.tv, self.gr + self.tr) \
            - _box_sum(np.ones_like(P), self.gv, self.gr)   # fewer at range edges
        return (outer - inner) / n_ref

    def statistic(self, P):
        """CUT power divided by the reference-cell mean."""
        return P / self.noise_estimate(P)

    def detect(self, P):
        return self.statistic(P) > self.alpha


def parabolic(ym, y0, yp):
    den = ym - 2 * y0 + yp
    if abs(den) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (ym - yp) / den, -1, 1))


def refine(RDMp, r_axp, v_axp, iv, ir, interpolate=True):
    """Sub-bin estimate around cell (iv, ir) of the zero-padded map."""
    L = 20 * np.log10(np.abs(RDMp) + 1e-15)
    nv, nr = L.shape
    dr = dv = 0.0
    if interpolate:
        if 0 < ir < nr - 1:
            dr = parabolic(L[iv, ir - 1], L[iv, ir], L[iv, ir + 1])
        dv = parabolic(L[(iv - 1) % nv, ir], L[iv, ir], L[(iv + 1) % nv, ir])
    return (r_axp[ir] + dr * (r_axp[1] - r_axp[0]),
            v_axp[iv] + dv * (v_axp[1] - v_axp[0]))


def local_peak(RDMp, iv, ir, hv=2, hr=2):
    """Move (iv, ir) to the strongest cell within +/-(hv, hr)."""
    nv, nr = RDMp.shape
    best, bv, br = -1, iv, ir
    for a in range(-hv, hv + 1):
        for b in range(-hr, hr + 1):
            v, r = (iv + a) % nv, ir + b
            if 0 <= r < nr and abs(RDMp[v, r]) > best:
                best, bv, br = abs(RDMp[v, r]), v, r
    return bv, br


def cluster_peaks(P, mask, hv, hr):
    """Keep detected cells that are the maximum of P in their neighbourhood,
    so that one target gives one report."""
    out = []
    vv, rr = np.nonzero(mask)
    nv, nr = P.shape
    for v, r in zip(vv, rr):
        v0, v1 = v - hv, v + hv + 1
        r0, r1 = max(0, r - hr), min(nr, r + hr + 1)
        blk = P[np.arange(v0, v1) % nv][:, r0:r1]
        if P[v, r] >= blk.max():
            out.append((v, r))
    return out


def refine_iterative(cfg, Dw, ivp, irp, pad=2, iters=6):
    """Iterated parabolic refinement (see fast_estimate) starting from cell
    (ivp, irp) of the fftshifted, pad-times zero-padded map."""
    NF, MF = pad * cfg.N, pad * cfg.M
    kc, pc = float(ivp - MF // 2), float(irp)
    h = 1.0
    for _ in range(iters):
        G = 20 * np.log10(np.abs(_dtft(Dw, kc + h * np.array([-1, 0, 1]),
                                       pc + h * np.array([-1, 0, 1]), MF, NF)) + 1e-300)
        pc += h * parabolic(G[1, 0], G[1, 1], G[1, 2])
        kc += h * parabolic(G[0, 1], G[1, 1], G[2, 1])
        h *= 0.5
    C = 299_792_458.0
    return (pc * C / (2 * NF * cfg.delta_f),
            kc * cfg.wavelength / (2 * MF * cfg.T_sym))


def detect_scene(cfg, RDM0, r0, v0, RDMp, rp, vp, cfar, r_min=2.0,
                 interpolate=True, Dw=None):
    """CFAR on the unpadded map RDM0, refinement on the padded map RDMp
    (iterated refinement on the windowed grid Dw when it is supplied)."""
    P = np.abs(RDM0) ** 2
    mask = cfar.detect(P)
    mask[:, r0 < r_min] = False
    mask[:, r0 > cfg.max_range_cp] = False
    peaks = cluster_peaks(P, mask, cfar.gv, cfar.gr)
    fr, fv = len(rp) // len(r0), len(vp) // len(v0)
    dets = []
    for iv, ir in peaks:
        # same physical point on the padded grid
        ivp = int(np.argmin(np.abs(vp - v0[iv])))
        irp = ir * fr
        ivp, irp = local_peak(RDMp, ivp, irp, fv, fr)
        if interpolate and Dw is not None:
            R, v = refine_iterative(cfg, Dw, ivp, irp, fr)
        else:
            R, v = refine(RDMp, rp, vp, ivp, irp, interpolate)
        dets.append({"range_m": R, "velocity_mps": v,
                     "stat_db": 10 * np.log10(cfar.statistic(P)[iv, ir])})
    return sorted(dets, key=lambda d: d["range_m"])


def strongest_peak(RDMp, rp, vp, r_min, r_max, interpolate=True):
    """Single-target estimator used in the Monte Carlo studies."""
    sel = (rp >= r_min) & (rp <= r_max)
    A = np.abs(RDMp[:, sel])
    iv, irs = np.unravel_index(np.argmax(A), A.shape)
    ir = np.nonzero(sel)[0][irs]
    return refine(RDMp, rp, vp, iv, ir, interpolate)


def match(targets, dets, cfg):
    """Nearest detection within two resolution cells in range and velocity."""
    rows, used = [], set()
    for t in targets:
        best, bj = None, None
        for j, d in enumerate(dets):
            if j in used:
                continue
            e = (abs(d["range_m"] - t.R) / cfg.range_resolution
                 + abs(d["velocity_mps"] - t.v) / cfg.velocity_resolution)
            if e < 4 and (best is None or e < best):
                best, bj = e, j
        if bj is None:
            rows.append({"name": t.name, "R": t.R, "v": t.v, "detected": False})
        else:
            used.add(bj)
            d = dets[bj]
            rows.append({"name": t.name, "R": t.R, "v": t.v, "detected": True,
                         "R_hat": d["range_m"], "v_hat": d["velocity_mps"],
                         "err_R": d["range_m"] - t.R,
                         "err_v": d["velocity_mps"] - t.v})
    false = [d for j, d in enumerate(dets) if j not in used]
    return rows, false


def _dtft(Dw, k, p, MF, NF):
    """Zero-padded 2D spectrum of Dw at (possibly fractional) Doppler indices
    k (signed) and range indices p: exactly the value the MF x NF zero-padded
    FFT would give at integer indices."""
    M, N = Dw.shape
    Av = np.exp(-2j * np.pi * np.outer(k, np.arange(M)) / MF)
    Ar = np.exp(2j * np.pi * np.outer(np.arange(N), p) / NF) / NF
    return Av @ Dw @ Ar


def fast_estimate(cfg, D, window="hann", r_min=2.0, r_max=None, pad=2,
                  iters=6):
    """Single-target estimator.

    1. Coarse peak on the unpadded 2D FFT.
    2. Peak of the pad-times zero-padded spectrum on a small patch around it
       (identical to searching the full zero-padded map).
    3. Three-point parabolic fit of the log-magnitude along each axis
       [Jacobsen and Kootsookos 2007], iterated `iters` times with the
       sample spacing halved each time.  A single fit (iters = 1) leaves a
       bias that depends on the window; iterating removes it because the
       parabola becomes exact as the spacing shrinks.

    Returns ((R, v) refined, (R, v) on the padded grid only, (R, v) after a
    single parabolic step)."""
    from radar_receiver import make_2d_window
    C = 299_792_458.0
    M, N = cfg.M, cfg.N
    Dw = D * make_2d_window(M, N, window)
    coarse = np.fft.fftshift(np.fft.fft(np.fft.ifft(Dw, axis=1), axis=0), axes=0)
    r0 = np.arange(N) * C / (2 * N * cfg.delta_f)
    r_max = cfg.max_range_cp if r_max is None else r_max
    sel = (r0 >= r_min) & (r0 <= r_max)
    A = np.abs(coarse[:, sel])
    iv, irs = np.unravel_index(np.argmax(A), A.shape)
    ir = np.nonzero(sel)[0][irs]
    NF, MF = pad * N, pad * M
    k = pad * (iv - M // 2) + np.arange(-2, 3)
    p = pad * ir + np.arange(-2, 3)
    V = np.abs(_dtft(Dw, k, p, MF, NF))
    a, b = np.unravel_index(np.argmax(V[1:-1, 1:-1]), (3, 3))
    kc, pc = float(k[a + 1]), float(p[b + 1])
    rbin = C / (2 * NF * cfg.delta_f)
    vbin = cfg.wavelength / (2 * MF * cfg.T_sym)
    grid = (pc * rbin, kc * vbin)
    h, first = 1.0, None
    for it in range(iters):
        G = 20 * np.log10(np.abs(_dtft(Dw, kc + h * np.array([-1, 0, 1]),
                                       pc + h * np.array([-1, 0, 1]), MF, NF)) + 1e-300)
        pc += h * parabolic(G[1, 0], G[1, 1], G[1, 2])
        kc += h * parabolic(G[0, 1], G[1, 1], G[2, 1])
        if first is None:
            first = (pc * rbin, kc * vbin)
        h *= 0.5
    return (pc * rbin, kc * vbin), grid, first

"""
pmsp/lo_bstar.py (Entrada 323, passo E da nona revisao cega): B* com erro controlado.
=====================================================================================
O resolvedor antigo (pmsp/lo_bamdp, lo_drift, lo_misspec) usa uma grade do simplex com interpolacao LINEAR. O valor e' convexo na crenca, logo cada interpolacao o superestima; o deslocamento
da crenca por falha e' O(1/n), muito menor que a malha, e o erro se acumula por T passos (difusao numerica de primeira ordem na malha).
Aqui a crenca de tres valores e' (x, y) = (log b1/b0, log b2/b1), atomos em ordem crescente de q (a borda da grade e' entao uma crenca ja' decidida). Uma observacao soma a (x, y) um deslocamento que so' depende do nivel e do resultado; a interpolacao cubica de Lagrange com
pesos iguais em toda a grade e' barata e de ordem alta. Com deriva, a crenca passa por b <- b K (mapa por ponto, tambem cubico).
  solve(...)     valor de B* (aproximado: converge com a malha h, sem sinal garantido) e, se pedido, a vantagem V1 - V0 em fatias de tempo;
  simulate(...)  executa a politica assim obtida com a crenca EXATA: a media e' um limite inferior de B* (qualquer politica e'), com erro so' de Monte Carlo.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_exact as LX


def _cubic(s):
    """pesos de Lagrange nos nos -1, 0, 1, 2 para a posicao s em [0, 1)."""
    return np.stack([-s * (s - 1) * (s - 2) / 6, (s + 1) * (s - 1) * (s - 2) / 2, -(s + 1) * s * (s - 2) / 2, (s + 1) * s * (s - 1) / 6], axis=-1)


def _shift(d, h):
    k = np.floor(d / h + 1e-12).astype(np.int64)
    return k, _cubic(d / h - k)


@njit(cache=True, fastmath=True)
def _apply_shift(V, kx, wx, ky, wy, out, tmp):
    """out(x, y) = V(x + dx, y + dy), com repeticao da borda."""
    nx, ny = V.shape
    for a in range(nx):
        r = tmp[a]
        r[:] = 0.0
        for m in range(4):
            j = min(max(a + kx - 1 + m, 0), nx - 1)
            w = wx[m]
            src = V[j]
            for c in range(ny):
                r[c] += w * src[c]
        lo = min(max(0, 1 - ky), ny)
        hi = max(min(ny, ny - 2 - ky), lo)
        o = out[a]
        for c in range(lo):
            s = 0.0
            for m in range(4):
                s += wy[m] * r[min(max(c + ky - 1 + m, 0), ny - 1)]
            o[c] = s
        w0, w1, w2, w3 = wy[0], wy[1], wy[2], wy[3]
        for c in range(lo, hi):
            b = c + ky
            o[c] = w0 * r[b - 1] + w1 * r[b] + w2 * r[b + 1] + w3 * r[b + 2]
        for c in range(hi, ny):
            s = 0.0
            for m in range(4):
                s += wy[m] * r[min(max(c + ky - 1 + m, 0), ny - 1)]
            o[c] = s


@njit(cache=True, fastmath=True)
def _map(V, pos, wt, out):
    nx, ny = V.shape
    for a in range(nx):
        for c in range(ny):
            s = 0.0
            for m in range(4):
                i = min(max(pos[a, c, 0] - 1 + m, 0), nx - 1)
                r = 0.0
                for l in range(4):
                    r += wt[a, c, 1, l] * V[i, min(max(pos[a, c, 1] - 1 + l, 0), ny - 1)]
                s += wt[a, c, 0, m] * r
            out[a, c] = s


@njit(cache=True, fastmath=True)
def _solve(n, T, ps, informative, KS, WS, KF, WF, drift, pos, wt, nx, ny, slice_of, A):
    V = np.empty((n, nx, ny))
    for i in range(n):
        V[i, :, :] = 100.0 * i / n
    U = np.empty((nx, ny)); W = np.empty((nx, ny)); S = np.empty((nx, ny)); F = np.empty((nx, ny)); tmp = np.empty((nx, ny))
    val = np.empty((2, nx, ny))
    for t in range(T - 1, -1, -1):
        W[:, :] = 100.0
        sl = slice_of[t]
        for i in range(n - 1, -1, -1):
            if drift:
                _map(V[i], pos, wt, U)
            else:
                U[:, :] = V[i]
            for a in range(2):
                p = ps[a, i]
                if informative[a, i]:
                    _apply_shift(W, KS[a, i, 0], WS[a, i, 0], KS[a, i, 1], WS[a, i, 1], S, tmp)
                    _apply_shift(U, KF[a, i, 0], WF[a, i, 0], KF[a, i, 1], WF[a, i, 1], F, tmp)
                    for c in range(nx):
                        for d in range(ny):
                            val[a, c, d] = p[c, d] * S[c, d] + (1.0 - p[c, d]) * F[c, d]
                else:
                    for c in range(nx):
                        for d in range(ny):
                            val[a, c, d] = U[c, d] + p[c, d] * (W[c, d] - U[c, d])
            v0, v1 = val[0], val[1]
            for c in range(nx):
                for d in range(ny):
                    V[i, c, d] = max(v0[c, d], v1[c, d])
            if sl >= 0:
                for c in range(nx):
                    for d in range(ny):
                        A[sl, i, c, d] = v1[c, d] - v0[c, d]
            for c in range(nx):
                for d in range(ny):
                    W[c, d] = 0.5 * (U[c, d] + W[c, d])
    return V


def solve(n, T, P1q, P2q, w0, h_switch=0.0, h=0.5, lim=(-10.0, 10.0, -10.0, 10.0), nslices=0):
    """P1q, P2q [3, n+1]; w0 a prior; h_switch a probabilidade de troca por passo. Devolve (valor, politica ou None)."""
    P = np.stack([np.asarray(P1q, float)[:, :n], np.asarray(P2q, float)[:, :n]])         # [a, z, i]
    w0 = np.asarray(w0, float) / np.sum(w0)
    gx, gy = np.arange(lim[0], lim[1] + h / 2, h), np.arange(lim[2], lim[3] + h / 2, h)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    L = np.stack([np.zeros_like(X), X, X + Y])
    b = np.exp(L - L.max(axis=0)); b /= b.sum(axis=0)                                       # [z, nx, ny]
    ps = np.einsum("zxy,azi->aixy", b, P)
    inf = np.abs(P - P[:, :1]).max(axis=1) > 1e-15                                          # [a, i]
    lp, lq = np.log(np.maximum(P, 1e-300)), np.log(np.maximum(1.0 - P, 1e-300))
    dS = np.clip(np.stack([lp[:, 1] - lp[:, 0], lp[:, 2] - lp[:, 1]], axis=-1), -40, 40)    # [a, i, 2]
    dF = np.clip(np.stack([lq[:, 1] - lq[:, 0], lq[:, 2] - lq[:, 1]], axis=-1), -40, 40)
    KS, WS = _shift(dS, h); KF, WF = _shift(dF, h)
    pos, wt = np.zeros((1, 1, 2), np.int64), np.zeros((1, 1, 2, 4))
    if h_switch > 0:
        K = np.full((3, 3), h_switch / 2); np.fill_diagonal(K, 1 - h_switch)
        bk = np.einsum("zxy,zv->vxy", b, K)
        u = np.stack([(np.log(bk[1] / bk[0]) - gx[0]) / h, (np.log(bk[2] / bk[1]) - gy[0]) / h], axis=-1)
        u = np.clip(u, 0, [len(gx) - 1, len(gy) - 1])
        pos = np.floor(u + 1e-12).astype(np.int64)
        wt = _cubic(u - pos)
    slice_of = np.full(T, -1, np.int64)
    ts = np.unique(np.linspace(0, T - 1, nslices).astype(np.int64)) if nslices else np.zeros(0, np.int64)
    slice_of[ts] = np.arange(len(ts))
    A = np.zeros((max(len(ts), 1), n, len(gx), len(gy)), np.float32)
    V = _solve(n, T, ps, inf, KS, WS, KF, WF, h_switch > 0, pos, wt, len(gx), len(gy), slice_of, A)
    d0 = LX.initial_distribution(n)
    v0 = np.tensordot(d0[:n], V, axes=(0, 0)) + d0[n] * 100.0
    x0, y0 = np.log(w0[1] / w0[0]), np.log(w0[2] / w0[1])
    ux, uy = (x0 - gx[0]) / h, (y0 - gy[0]) / h
    ix, iy = int(np.floor(ux + 1e-12)), int(np.floor(uy + 1e-12))
    val = float(_cubic(np.float64(ux - ix)) @ v0[ix - 1:ix + 3, iy - 1:iy + 3] @ _cubic(np.float64(uy - iy)))
    return val, (dict(A=A, ts=ts, gx0=gx[0], gy0=gy[0], h=h) if nslices else None)


@njit(cache=True)
def _simulate(n, T, P, w0, hs, A, ts, gx0, gy0, h, nrep, seed):
    out = np.zeros(nrep); z0 = np.zeros(nrep, np.int64); n2 = np.zeros(nrep)
    nx, ny = A.shape[2], A.shape[3]
    lb0 = np.log(w0)
    for r in range(nrep):
        np.random.seed(seed + r)
        z = r % 3                                      # estratificado em z; pesos w0 na media
        z0[r] = z
        i = 0
        while i < n and np.random.random() < 0.5:
            i += 1
        x, y = lb0[1] - lb0[0], lb0[2] - lb0[1]
        s = 0
        for t in range(T):
            if i >= n:
                break
            while s + 1 < len(ts) and 2 * t >= ts[s] + ts[s + 1]:
                s += 1
            ux = min(max((x - gx0) / h, 0.0), nx - 1.000001); uy = min(max((y - gy0) / h, 0.0), ny - 1.000001)
            a0, c0 = int(ux), int(uy)
            fx, fy = ux - a0, uy - c0
            M = A[s, i]
            adv = (1 - fx) * ((1 - fy) * M[a0, c0] + fy * M[a0, c0 + 1]) + fx * ((1 - fy) * M[a0 + 1, c0] + fy * M[a0 + 1, c0 + 1])
            a = 1 if adv > 0 else 0
            n2[r] += a
            up = np.random.random() < P[a, z, i]
            if up:
                p0, p1, p2 = P[a, 0, i], P[a, 1, i], P[a, 2, i]
            else:
                p0, p1, p2 = 1 - P[a, 0, i], 1 - P[a, 1, i], 1 - P[a, 2, i]
            if p0 != p1 or p0 != p2:
                x += np.log(max(p1, 1e-300) / max(p0, 1e-300)); y += np.log(max(p2, 1e-300) / max(p1, 1e-300))
            if up:
                i += 1
                while i < n and np.random.random() < 0.5:
                    i += 1
            if hs > 0:
                m = max(0.0, x, x + y)
                b0, b1, b2 = np.exp(-m), np.exp(x - m), np.exp(x + y - m)
                tot = b0 + b1 + b2
                k0 = b0 * (1 - 1.5 * hs) + tot * hs / 2; k1 = b1 * (1 - 1.5 * hs) + tot * hs / 2; k2 = b2 * (1 - 1.5 * hs) + tot * hs / 2
                x, y = np.log(k1 / k0), np.log(k2 / k1)
                if np.random.random() < hs:
                    z = (z + (1 if np.random.random() < 0.5 else 2)) % 3
        out[r] = 100.0 * i / n
    return out, z0, n2


def simulate(n, T, P1q, P2q, w0, policy, nrep, seed, h_switch=0.0):
    """media e meia-largura de 90% da politica com crenca exata: limite inferior de B*."""
    P = np.stack([np.asarray(P1q, float)[:, :n + 1], np.asarray(P2q, float)[:, :n + 1]])
    w0 = np.asarray(w0, float) / np.sum(w0)
    x, z, _ = _simulate(n, T, P, w0, h_switch, policy["A"], policy["ts"], policy["gx0"], policy["gy0"], policy["h"], nrep, seed)
    m = sum(w0[k] * x[z == k].mean() for k in range(3))
    v = sum(w0[k] ** 2 * x[z == k].var(ddof=1) / (z == k).sum() for k in range(3))
    return float(m), float(1.645 * np.sqrt(v))

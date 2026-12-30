"""Laplace equation between two concentric square electrodes - EE303 Project 6.

Inner electrode: filled square, half-side a (side 2a), potential V_a.
Outer electrode: square frame, inner half-side b (inner side 2b), potential V_b.

Two independent solutions are provided:
  * exact_*   : conformal map (Jacobi elliptic functions), valid for concentric, aligned squares.
                One octant of the region is mapped onto a rectangle; dz/du = C / sqrt(dn(u|m)).
  * solve_laplace_square : second-order finite differences on a Cartesian tensor grid whose lines
                pass exactly through the electrode edges; red-black SOR. The four inner and four
                outer edge distances may differ, so the *measured* geometry can be used.

Units: SI (m, V, V/m). Only NumPy / SciPy are used.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipj, ellipk

SIDES = ("right", "top", "left", "bottom")


# ================================================================ exact solution
def _gauss(n=64):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _dn_complex(u, m):
    """dn(x + i y | m) for 0 <= m < 1 from real Jacobi functions (addition theorem)."""
    u = np.asarray(u, dtype=complex)
    s, c, d, _ = ellipj(u.real, m)
    s1, c1, d1, _ = ellipj(u.imag, 1.0 - m)
    return (d * c1 * d1 - 1j * m * s * c * s1) / (c1 * c1 + m * s * s * s1 * s1)


def _side_integrals(m):
    """X = int_0^K dn(x|m)^(-1/2) dx  and  Y = int_0^K' [cn(y|m')/dn(y|m')]^(1/2) dy."""
    t, w = _gauss()
    K, K1 = ellipk(m), ellipk(1.0 - m)
    X = K * np.sum(w / np.sqrt(ellipj(K * t, m)[2]))
    s = 1.0 - (1.0 - t) ** 2                     # removes the square-root zero of cn at y = K'
    _, cn, dn, _ = ellipj(K1 * s, 1.0 - m)
    Y = K1 * np.sum(w * 2.0 * (1.0 - t) * np.sqrt(np.maximum(cn, 0.0) / dn))
    return X, Y


def exact_parameters(a, b):
    """Elliptic parameter m, quarter periods K, K' and scale C of the octant map."""
    if not 0.0 < a < b:
        raise ValueError("need 0 < a < b")
    ratio = a / (b - a)
    if not 0.02 <= ratio <= 6.0:
        raise ValueError("exact map implemented for 0.02 <= a/(b-a) <= 6 only")

    def f(lm):
        X, Y = _side_integrals(1.0 / (1.0 + np.exp(-lm)))
        return Y / X - ratio

    m = 1.0 / (1.0 + np.exp(-brentq(f, -30.0, 25.0, xtol=1e-13)))
    X, _ = _side_integrals(m)
    return {"m": m, "K": float(ellipk(m)), "K1": float(ellipk(1.0 - m)), "C": (b - a) / X, "a": a, "b": b}


def exact_resistance_ratio(a, b):
    """R / R_s between the two electrodes: eight octants in parallel, each K/K' squares long."""
    p = exact_parameters(a, b)
    return p["K"] / (8.0 * p["K1"])


def _z_of_u(u, p):
    """z(u) = a + C int_0^u dn^(-1/2); path: real axis to Re u, then vertically to u."""
    t, w = _gauss()
    u = np.atleast_1d(np.asarray(u, dtype=complex))
    x, y = u.real[:, None], u.imag[:, None]
    z = (x * w / np.sqrt(ellipj(x * t, p["m"])[2])).sum(axis=1).astype(complex)
    s = 1.0 - (1.0 - t) ** 2
    z += (1j * y * w * 2.0 * (1.0 - t) / np.sqrt(_dn_complex(x + 1j * y * s, p["m"]))).sum(axis=1)
    return p["a"] + p["C"] * z


def exact_phi(x, y, a, b, tol=1e-12):
    """phi = (V - V_b)/(V_a - V_b) at points (x, y); 1 on the inner, 0 on the outer electrode."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    X, Y = np.abs(x).ravel(), np.abs(y).ravel()
    X, Y = np.maximum(X, Y), np.minimum(X, Y)     # fold into the octant 0 <= y <= x
    folded, inverse = np.unique(np.round(np.column_stack([X, Y]), 12), axis=0, return_inverse=True)
    X, Y = folded.T
    out = np.full(X.shape, np.nan)
    out[X <= a] = 1.0
    out[X >= b] = 0.0
    q = np.where((X > a) & (X < b))[0]
    if q.size:
        p = exact_parameters(a, b)
        K, K1 = p["K"], p["K1"]
        target = X[q] + 1j * Y[q]
        # start: integrate du/dz = sqrt(dn(u))/C along y = 0 and then up to the point (RK4) ...
        u = np.zeros(q.size, dtype=complex)

        def step(u, dz):
            def f(v):
                v = np.clip(v.real, 0.0, K) + 1j * np.clip(v.imag, 0.0, K1 * (1 - 1e-9))
                return np.sqrt(_dn_complex(v, p["m"])) / p["C"] * dz
            k1 = f(u); k2 = f(u + k1 / 2); k3 = f(u + k2 / 2); k4 = f(u + k3)
            return u + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        n = 60
        for dz in ((X[q] - a) / n, 1j * Y[q] / n):
            for _ in range(n):
                u = step(u, dz)
        u = np.clip(u.real, 0.0, K) + 1j * np.clip(u.imag, 0.0, K1 * (1 - 1e-9))
        # ... then Newton with the exact derivative; keep an update only where it reduces the error
        r = _z_of_u(u, p) - target
        busy = np.arange(q.size)
        for _ in range(60):
            busy = busy[np.abs(r[busy]) > tol * b]
            if busy.size == 0:
                break
            u0, r0 = u[busy], r[busy]
            du = -r0 * np.sqrt(_dn_complex(u0, p["m"])) / p["C"]
            # near the outer corner z - z_c ~ sqrt(u - u_c): iterate on the regular quantity (z - z_c)^2
            zc = b * (1 + 1j)
            near = np.abs(target[busy] - zc) < 0.2 * b
            zt, zn = target[busy] - zc, r0 + target[busy] - zc
            du = np.where(near & (np.abs(zn) > 1e-12 * b), du * (zn + zt) / (2 * np.where(zn == 0, 1, zn)), du)
            left = np.ones(busy.size, dtype=bool)
            for shrink in (1.0, 0.5, 0.25, 0.1, 0.02):
                k = np.where(left)[0]
                if k.size == 0:
                    break
                v = u0[k] + shrink * du[k]
                v = np.clip(v.real, 0.0, K) + 1j * np.clip(v.imag, 0.0, K1 * (1 - 1e-12))
                rv = _z_of_u(v, p) - target[busy[k]]
                ok = np.abs(rv) < np.abs(r0[k])
                u[busy[k[ok]]], r[busy[k[ok]]] = v[ok], rv[ok]
                left[k[ok]] = False
            busy = busy[~left]                   # no further improvement possible: rounding level
        if np.max(np.abs(r)) > 1e-6 * b:      # position error; phi error is smaller still
            raise RuntimeError("exact_phi: Newton iteration did not converge")
        out[q] = 1.0 - u.real / K
    return out[np.ravel(inverse)].reshape(x.shape)


# ================================================================ finite differences
def edges(half):
    """Scalar half-side -> four equal distances (right, top, left, bottom); sequences pass through."""
    e = np.asarray(half, dtype=float).ravel()
    if e.size == 1:
        e = np.repeat(e, 4)
    if e.size != 4 or np.any(e <= 0):
        raise ValueError("give one half-side or four positive distances (right, top, left, bottom)")
    return e


def _axis(neg_out, neg_in, pos_in, pos_out, h):
    """Grid lines through -neg_out, -neg_in, pos_in, pos_out; each segment uniform, step ~ h."""
    parts = []
    for lo, hi in ((-neg_out, -neg_in), (-neg_in, pos_in), (pos_in, pos_out)):
        n = max(2, int(round((hi - lo) / h)))
        parts.append(np.linspace(lo, hi, n + 1)[:-1])
    return np.append(np.concatenate(parts), pos_out)


def make_grid(inner, outer, h):
    i, o = edges(inner), edges(outer)
    if np.any(i >= o):
        raise ValueError("every inner edge must lie inside the outer frame")
    return _axis(o[2], i[2], i[0], o[0], h), _axis(o[3], i[3], i[1], o[1], h)


def _coefficients(x, y):
    """Five-point conservative scheme, control volumes bounded by mid-lines."""
    dx, dy = np.diff(x), np.diff(y)
    wx, wy = 0.5 * (dx[:-1] + dx[1:]), 0.5 * (dy[:-1] + dy[1:])
    cE = wy[None, :] / dx[1:, None]
    cW = wy[None, :] / dx[:-1, None]
    cN = wx[:, None] / dy[None, 1:]
    cS = wx[:, None] / dy[None, :-1]
    return cE, cW, cN, cS


def solve_laplace_square(inner, outer, h, v_inner, v_outer=0.0, tol=1e-11, omega=None,
                         max_iter=200000, method="sor"):
    """Solve on the tensor grid. inner/outer: half-side or four distances (right, top, left, bottom).

    method "sor": red-black SOR, stops when the largest Gauss-Seidel correction / max|BC| <= tol
    (checked every 10 sweeps). method "direct": sparse LU of the same equations (fine grids).
    Returns x, y, V[ix, iy] (nodes inside the inner electrode hold v_inner), iterations, converged.
    """
    i, o = edges(inner), edges(outer)
    x, y = make_grid(i, o, h)
    nx, ny = len(x), len(y)
    eps = 1e-9 * o.max()
    metal = ((x[:, None] >= -i[2] - eps) & (x[:, None] <= i[0] + eps)
             & (y[None, :] >= -i[3] - eps) & (y[None, :] <= i[1] + eps))
    V = np.full((nx, ny), float(v_outer))
    V[metal] = v_inner
    free = ~metal
    free[0] = free[-1] = False
    free[:, 0] = free[:, -1] = False
    cE, cW, cN, cS = _coefficients(x, y)
    den = cE + cW + cN + cS
    vref = max(abs(v_inner), abs(v_outer)) or 1.0

    def gs():
        return (cE * V[2:, 1:-1] + cW * V[:-2, 1:-1] + cN * V[1:-1, 2:] + cS * V[1:-1, :-2]) / den

    fi = free[1:-1, 1:-1]
    residual, converged, it = np.inf, False, 0
    if method == "direct":
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve
        num = -np.ones((nx, ny), dtype=int)
        num[free] = np.arange(free.sum())
        I, J = np.where(free)
        rows, cols, vals = [np.arange(I.size)], [np.arange(I.size)], [den[I - 1, J - 1]]
        rhs = np.zeros(I.size)
        for c, di, dj in ((cE, 1, 0), (cW, -1, 0), (cN, 0, 1), (cS, 0, -1)):
            cc, nb = c[I - 1, J - 1], num[I + di, J + dj]
            k = nb >= 0
            rows.append(np.where(k)[0]); cols.append(nb[k]); vals.append(-cc[k])
            rhs[~k] += cc[~k] * V[I + di, J + dj][~k]
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
        V[free] = spsolve(A, rhs)
        residual = float(np.max(np.abs(gs() - V[1:-1, 1:-1])[fi]) / vref)
        converged = residual < 1e-9
    else:
        if omega is None:
            omega = 2.0 / (1.0 + np.sin(np.pi / max(nx - 1, ny - 1)))
        chk = (np.add.outer(np.arange(nx - 2), np.arange(ny - 2)) % 2) == 0
        red, black = fi & chk, fi & ~chk
        while it < max_iter:
            for mask in (red, black):
                core = V[1:-1, 1:-1]
                core[mask] += omega * (gs() - core)[mask]
            it += 1
            if it % 10 == 0:
                residual = float(np.max(np.abs(gs() - V[1:-1, 1:-1])[fi]) / vref)
                if residual <= tol:
                    converged = True
                    break
    return {"x": x, "y": y, "V": V, "free": free, "metal": metal, "inner": i, "outer": o, "h": h,
            "iterations": it, "residual": residual, "converged": converged, "method": method,
            "omega": None if method == "direct" else float(omega), "tol": tol,
            "v_inner": float(v_inner), "v_outer": float(v_outer)}


def flux(sol):
    """Net flux of -grad V out of the inner and into the outer electrode (V; times 1/R_s = current)."""
    x, y, V, metal = sol["x"], sol["y"], sol["V"], sol["metal"]
    cE, cW, cN, cS = _coefficients(x, y)
    fr = sol["free"]
    q_in = 0.0
    I, J = np.where(fr)
    for c, di, dj in ((cE, 1, 0), (cW, -1, 0), (cN, 0, 1), (cS, 0, -1)):
        k = metal[I + di, J + dj]
        q_in += np.sum(c[I[k] - 1, J[k] - 1] * (V[I[k] + di, J[k] + dj] - V[I[k], J[k]]))
    wx, wy = np.gradient(x)[1:-1], np.gradient(y)[1:-1]
    q_out = (np.sum(wy * (V[1, 1:-1] - V[0, 1:-1])) / (x[1] - x[0])
             + np.sum(wy * (V[-2, 1:-1] - V[-1, 1:-1])) / (x[-1] - x[-2])
             + np.sum(wx * (V[1:-1, 1] - V[1:-1, 0])) / (y[1] - y[0])
             + np.sum(wx * (V[1:-1, -2] - V[1:-1, -1])) / (y[-1] - y[-2]))
    return float(q_in), float(q_out)


def resistance_ratio(sol):
    """R / R_s from the numerical flux."""
    return (sol["v_inner"] - sol["v_outer"]) / flux(sol)[0]


def interpolate(sol, x, y):
    """Bilinear interpolation of V."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((sol["x"], sol["y"]), sol["V"], method="linear")
    return f(np.column_stack([np.ravel(x), np.ravel(y)]))


def electric_field(sol):
    """E = -grad V at the nodes (second order in the paper; not meaningful inside the electrode)."""
    ex = -np.gradient(sol["V"], sol["x"], axis=0, edge_order=2)
    ey = -np.gradient(sol["V"], sol["y"], axis=1, edge_order=2)
    ex[sol["metal"]] = ey[sol["metal"]] = np.nan
    return ex, ey


# ================================================================ reference used with measured data
def reference(inner, outer, n_fine=2):
    """phi(x, y) callable + R/R_s for the given electrode distances.

    Equal distances on all four sides -> exact conformal solution. Otherwise finite differences with
    Richardson extrapolation of two grids; the error order 4/3 comes from the 270-degree corners of
    the inner electrode.
    """
    i, o = edges(inner), edges(outer)
    if np.ptp(i) < 1e-9 and np.ptp(o) < 1e-9:
        a, b = float(i[0]), float(o[0])
        return (lambda x, y: exact_phi(x, y, a, b)), exact_resistance_ratio(a, b), "exact"
    h = 0.001
    s1 = solve_laplace_square(i, o, h, 1.0, method="direct")
    s2 = solve_laplace_square(i, o, h / n_fine, 1.0, method="direct")
    k = float(n_fine) ** (4.0 / 3.0)

    def phi(x, y):
        return (k * interpolate(s2, x, y) - interpolate(s1, x, y)) / (k - 1.0)
    g1, g2 = 1.0 / resistance_ratio(s1), 1.0 / resistance_ratio(s2)
    return phi, 1.0 / ((k * g2 - g1) / (k - 1.0)), "finite differences (Richardson)"

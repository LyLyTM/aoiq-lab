"""Exact age-of-information calculations for slotted FCFS G/G/1/C queues.

Implements, for finite-support arrival-gap law X and service law T
(dicts {positive int: Fraction}), three independent exact routes to the
stationary age law of Cao, "A Recursive Characterization of Age of
Information in G/G/1/C Queues" (arXiv:2612.28057):

* backward packet-position recursion (Theorem 1, eqs. (4)-(10)) with the
  physical arrival countdown clock;
* forward admission chain (Appendix A, Lemma 2, eq. (40));
* post-offer balance with a rational (here: bounded) service clock
  (Section IV-B2, eqs. (12)-(13)), exact for finite support and float
  for the capped-service example of Section VII-B.

Plus: geometric-input mixture (Proposition 4) and optimal-capacity
growth (Theorem 4), the workload lower bound and finite capacity
search (Lemma 1 / Theorem 3, eqs. (22)-(26)), the signed-coordinate
rational example of Section VII-A evaluated exactly at rational z
(and by DFT for its Table I), the certified truncation bound of
Proposition 2 / Table II, and the equal-moments example of
Section VII-C.  Standard library only; exact arithmetic is Fraction.
"""
from fractions import Fraction
from math import comb, exp, log, sqrt
import random

F = Fraction
ZERO = F(0)
ONE = F(1)


# ----------------------------------------------------------------------
# distributions on positive integers, finite support, Fraction masses
# ----------------------------------------------------------------------
def dist(pairs):
    """Build a normalized distribution from {value: weight} or pairs."""
    items = pairs.items() if isinstance(pairs, dict) else pairs
    d = {}
    for k, w in items:
        k = int(k)
        w = F(w)
        if k < 1:
            raise ValueError("support must be positive integers")
        if w:
            d[k] = d.get(k, ZERO) + w
    total = sum(d.values(), ZERO)
    if total <= 0:
        raise ValueError("empty distribution")
    return {k: w / total for k, w in sorted(d.items())}


def mean(d):
    return sum((F(k) * w for k, w in d.items()), ZERO)


def moment(d, r):
    return sum((F(k) ** r * w for k, w in d.items()), ZERO)


def survival(d, k):
    """P(Z > k)."""
    return sum((w for v, w in d.items() if v > k), ZERO)


def integrated_tail(d, k):
    """f_Z(k) = E[(Z-k)^+] = sum_{v>=k} P(Z>v)."""
    return sum((F(v - k) * w for v, w in d.items() if v > k), ZERO)


def pgf(d, z):
    return sum((w * z ** k for k, w in d.items()), ZERO)


def convolve(d1, d2):
    out = {}
    for a, wa in d1.items():
        for b, wb in d2.items():
            out[a + b] = out.get(a + b, ZERO) + wa * wb
    return dict(sorted(out.items()))


def deterministic(k):
    return {int(k): ONE}


def uniform(lo, hi):
    return dist({k: 1 for k in range(lo, hi + 1)})


def two_point(a, pa, b):
    return dist({a: F(pa), b: ONE - F(pa)})


# ----------------------------------------------------------------------
# small dense linear algebra over Fraction / float / complex
# ----------------------------------------------------------------------
def zeros(n, m, zero=ZERO):
    return [[zero] * m for _ in range(n)]


def identity(n, zero=ZERO, one=ONE):
    out = zeros(n, n, zero)
    for i in range(n):
        out[i][i] = one
    return out


def mat_mul(A, B):
    n, inner, m = len(A), len(B), len(B[0])
    zero = A[0][0] * 0
    out = [[zero] * m for _ in range(n)]
    for i in range(n):
        Ai, Oi = A[i], out[i]
        for k in range(inner):
            aik = Ai[k]
            if aik:
                Bk = B[k]
                for j in range(m):
                    Oi[j] += aik * Bk[j]
    return out


def row_mat(v, A):
    zero = v[0] * 0 if v else ZERO
    out = [zero] * len(A[0])
    for i, vi in enumerate(v):
        if vi:
            Ai = A[i]
            for j in range(len(out)):
                out[j] += vi * Ai[j]
    return out


def mat_vec(A, v):
    return [sum((A[i][j] * v[j] for j in range(len(v))), A[i][0] * 0)
            for i in range(len(A))]


def mat_pow(A, e):
    n = len(A)
    zero, one = A[0][0] * 0, A[0][0] * 0 + 1
    out = identity(n, zero, one)
    base = [row[:] for row in A]
    while e:
        if e & 1:
            out = mat_mul(out, base)
        e >>= 1
        if e:
            base = mat_mul(base, base)
    return out


def solve_linear(A, b):
    """Solve A x = b (square, nonsingular) by Gauss-Jordan."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                factor = M[r][col]
                M[r] = [x - factor * y for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def solve_underdetermined(rows, rhs, nvars):
    """One exact solution of rows x = rhs (free variables set to 0)."""
    M = [row[:] + [rhs[i]] for i, row in enumerate(rows)]
    pivots = []
    r = 0
    for col in range(nvars):
        piv = None
        for i in range(r, len(M)):
            if M[i][col]:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][col]
        M[r] = [x / pv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col]:
                factor = M[i][col]
                M[i] = [x - factor * y for x, y in zip(M[i], M[r])]
        pivots.append(col)
        r += 1
        if r == len(M):
            break
    for row in M:
        if all(row[c] == 0 for c in range(nvars)) and row[nvars]:
            raise ValueError("inconsistent system")
    x = [ZERO] * nvars
    for i, col in enumerate(pivots):
        x[col] = M[i][nvars]
    return x


def cesaro_stationary(P, x0):
    """Cesaro-limit stationary row of P starting from x0 (Appendix B).

    Solves yP = y, sum y = 1, y - x0 in the row space of I - P, i.e.
    y - w(I-P) = x0 for some w.  This selects the empty-start law
    even for periodic inputs.
    """
    n = len(P)
    rows, rhs = [], []
    # y(P - I) = 0
    for j in range(n):
        row = [ZERO] * (2 * n)
        for i in range(n):
            row[i] = P[i][j] - (ONE if i == j else ZERO)
        rows.append(row)
        rhs.append(ZERO)
    # y - w(I - P) = x0
    for j in range(n):
        row = [ZERO] * (2 * n)
        row[j] = ONE
        for i in range(n):
            row[n + i] = -((ONE if i == j else ZERO) - P[i][j])
        rows.append(row)
        rhs.append(F(x0[j]))
    row = [ZERO] * (2 * n)
    for i in range(n):
        row[i] = ONE
    rows.append(row)
    rhs.append(ONE)
    sol = solve_underdetermined(rows, rhs, 2 * n)
    return sol[:n]


def solve_stationary(P, x0):
    """Stationary row: unique-solve fast path, Cesaro fallback.

    The replaced-equation system is nonsingular iff the stationary
    law is unique (periodic single class included); only with
    several closed classes does the empty-start Cesaro selection
    of Appendix B matter.
    """
    try:
        return stationary_unique(P)
    except ValueError:
        return cesaro_stationary(P, x0)


def stationary_unique(P):
    """Stationary row via one replaced equation (aperiodic chains)."""
    n = len(P)
    A = [[P[i][j] - (ONE if i == j else ZERO) for i in range(n)]
         for j in range(n)]
    A[-1] = [ONE] * n
    b = [ZERO] * (n - 1) + [ONE]
    return solve_linear(A, b)


# ----------------------------------------------------------------------
# polynomials in z with Fraction coefficients (list, index = degree)
# ----------------------------------------------------------------------
def poly_add(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else ZERO) + (b[i] if i < len(b) else ZERO)
            for i in range(n)]


def poly_mul(a, b):
    if not a or not b:
        return []
    out = [ZERO] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return out


def poly_scale(a, s):
    return [x * s for x in a]


def poly_eval(a, z):
    out = ZERO
    for c in reversed(a):
        out = out * z + c
    return out


def trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def pmf_from_poly(p):
    return {k: c for k, c in enumerate(p) if c}


def poly_mean(p):
    return sum((F(k) * c for k, c in enumerate(p)), ZERO)


def poly_violation(p, h):
    return ONE - sum(p[:h + 1], ZERO)


# ----------------------------------------------------------------------
# backward packet-position recursion (Theorem 1), finite support
# ----------------------------------------------------------------------
class BackwardResult:
    pass


def backward_age(X, T, C):
    """Exact stationary age law via eqs. (4)-(10).

    Arrival clock: physical countdown r = 1..max(X); state r means the
    next offer is r-1 slots away.  Returns a BackwardResult with the
    age pmf polynomial, delay pmf, occupancy rows pi_n, local terms
    b_j / d_j, throughput and blocking probability -- all Fraction.
    """
    d = max(X)
    alpha = [X.get(r, ZERO) for r in range(1, d + 1)]
    Q = zeros(d, d)
    for r in range(2, d + 1):
        Q[r - 1][r - 2] = ONE
    q = [ONE - sum(Q[r], ZERO) for r in range(d)]
    Mmat = [[Q[i][j] + q[i] * alpha[j] for j in range(d)] for i in range(d)]

    # single-decision matrix S, blocks: star, 1, ..., C  (eq. 7)
    n = 1 + C * d

    def blk(b):
        return 1 + (b - 1) * d

    S = zeros(n, n)
    for j in range(d):
        S[0][blk(1) + j] = alpha[j]
    for lev in range(1, C + 1):
        for i in range(d):
            for j in range(d):
                S[blk(lev) + i][blk(lev) + j] += Q[i][j]
                if lev < C:
                    S[blk(lev) + i][blk(lev + 1) + j] += q[i] * alpha[j]
                else:
                    S[blk(lev) + i][blk(lev) + j] += q[i] * alpha[j]
    GS = zeros(n, n)
    Spow = identity(n)
    for t in range(1, max(T) + 1):
        Spow = mat_mul(Spow, S)
        if t in T:
            g = T[t]
            for i in range(n):
                for j in range(n):
                    GS[i][j] += g * Spow[i][j]

    def xi_of(pi):
        xi = [ZERO] * n
        xi[0] = sum(pi[0], ZERO)
        for lev in range(1, C):
            for j in range(d):
                xi[blk(lev) + j] = pi[lev][j]
        return xi

    def step(pi):
        y = row_mat(xi_of(pi), GS)
        return [y[blk(k + 1):blk(k + 1) + d] for k in range(C)]

    # transition on flattened pi, Cesaro-selected from empty start
    flat0 = [ZERO] * (C * d)
    xi_init = [ZERO] * n
    xi_init[0] = ONE
    y0 = row_mat(xi_init, GS)
    pi_init = [y0[blk(k + 1):blk(k + 1) + d] for k in range(C)]
    P = zeros(C * d, C * d)
    for col in range(C * d):
        basis = [[ZERO] * d for _ in range(C)]
        basis[col // d][col % d] = ONE
        img = step(basis)
        for k in range(C):
            for j in range(d):
                P[col][k * d + j] = img[k][j]
    flat_init = [pi_init[k][j] for k in range(C) for j in range(d)]
    flat = solve_stationary(P, flat_init)
    pi = [flat[k * d:(k + 1) * d] for k in range(C)]
    xi = xi_of(pi)

    # local terms b_j(z), d_j(z)  (eqs. 9-10)
    h = []
    for j in range(C):
        col = [ZERO] * n
        if j == 0:
            col[0] = ONE
        else:
            for i in range(d):
                col[blk(j) + i] = q[i]
        h.append(col)
    # w[u][j] for u = 1..max(T)
    w = {}
    vec = xi[:]
    for u in range(1, max(T) + 1):
        w[u] = [sum((vec[i] * h[j][i] for i in range(n)), ZERO)
                for j in range(C)]
        vec = row_mat(vec, S)
    Qpow = [identity(d)]
    Mpow = [identity(d)]
    for _ in range(max(max(T), d) + 1):
        Qpow.append(mat_mul(Qpow[-1], Q))
        Mpow.append(mat_mul(Mpow[-1], Mmat))
    b = [[ZERO] for _ in range(C)]
    dpoly = [[None] for _ in range(C)]  # dpoly[j][age] = row vector
    for j in range(C):
        coeffs = {}
        rows = {}
        for t, g in T.items():
            for u in range(1, t + 1):
                age = t - u + 1
                mass = g * w[u][j]
                if not mass:
                    continue
                coeffs[age] = coeffs.get(age, ZERO) + mass
                mat = Qpow[age - 1] if j < C - 1 else Mpow[age - 1]
                row = row_mat(alpha, mat)
                cur = rows.get(age, [ZERO] * d)
                rows[age] = [cur[i] + mass * row[i] for i in range(d)]
        top = max(coeffs) if coeffs else 0
        b[j] = [coeffs.get(a, ZERO) for a in range(top + 1)]
        dpoly[j] = [rows.get(a, [ZERO] * d) for a in range(top + 1)]

    # backward recursion (eq. 4)
    Gpoly = [ZERO] * (max(T) + 1)
    for t, g in T.items():
        Gpoly[t] = g
    a = [None] * (C + 1)
    e = [None] * (C + 1)
    a[C] = []
    e[C] = []
    for j in range(C - 1, -1, -1):
        a[j] = trim(poly_add(b[j], poly_mul(Gpoly, a[j + 1])))
        # e_{j+1}(z) G(zQ): coeff shift by t, row times Q^t
        shifted = {}
        for k, row in enumerate(e[j + 1]):
            if not any(row):
                continue
            for t, g in T.items():
                r2 = row_mat(row, Qpow[t])
                cur = shifted.get(k + t, [ZERO] * d)
                shifted[k + t] = [cur[i] + g * r2[i] for i in range(d)]
        top = max([len(dpoly[j]) - 1] + list(shifted))
        e[j] = []
        for k in range(top + 1):
            base = dpoly[j][k] if k < len(dpoly[j]) else [ZERO] * d
            add = shifted.get(k, [ZERO] * d)
            e[j].append([base[i] + add[i] for i in range(d)])

    # ell(z) = sum_u z^u Q^{u+1} 1 ; U_T(z) = sum_k P(T>k) z^k
    ell = []
    for u in range(d + 1):
        col = mat_vec(Qpow[u + 1], [ONE] * d)
        if any(col):
            ell.append(col)
    UT = [survival(T, k) for k in range(max(T))]
    e0_ell = []
    for k, row in enumerate(e[0]):
        for u, col in enumerate(ell):
            val = sum((row[i] * col[i] for i in range(d)), ZERO)
            while len(e0_ell) <= k + u:
                e0_ell.append(ZERO)
            e0_ell[k + u] += val
    ell1 = [sum((ell[u][i] for u in range(len(ell))), ZERO)
            for i in range(d)]
    ybar = mean(T) + sum((pi[0][i] * ell1[i] for i in range(d)), ZERO)
    H = poly_scale(
        poly_add(poly_mul(a[0], UT), poly_mul(Gpoly, e0_ell)),
        ONE / ybar)
    res = BackwardResult()
    res.age_poly = trim(H)
    res.age_pmf = pmf_from_poly(res.age_poly)
    res.mean_age = poly_mean(res.age_poly)
    res.delay_poly = a[0]
    res.pi = pi
    res.occupancy = [sum(row, ZERO) for row in pi]
    res.b = b
    res.d = dpoly
    res.a = a
    res.e = e
    res.ybar = ybar
    res.throughput = ONE / ybar
    res.blocking = ONE - res.throughput * mean(X)
    res.idle_mean = ybar - mean(T)
    res.C = C
    return res


def violation(res_or_poly, h):
    p = getattr(res_or_poly, "age_poly", res_or_poly)
    return poly_violation(p, h)


# ----------------------------------------------------------------------
# forward admission chain (Appendix A, Lemma 2, eq. (40))
# ----------------------------------------------------------------------
def renewal_u(X, vmax):
    """u_v = P(offer v slots after an offer), u_0 = 1."""
    u = [ZERO] * (vmax + 1)
    u[0] = ONE
    for v in range(1, vmax + 1):
        u[v] = sum((X.get(x, ZERO) * u[v - x]
                    for x in range(1, v + 1)), ZERO)
    return u


def _drain(X, T, C, state, t):
    """Distribution after t slots from post-admission state (n, r).

    Returns dict over (n, r) or None for empty, before the admission
    that ends the interval.  Head residual r includes the coming slot.
    """
    cur = {state: ONE}
    for _ in range(t):
        nxt = {}
        for st, prob in cur.items():
            if st is None:
                nxt[None] = nxt.get(None, ZERO) + prob
                continue
            n, r = st
            if r > 1:
                key = (n, r - 1)
                nxt[key] = nxt.get(key, ZERO) + prob
            elif n == 1:
                nxt[None] = nxt.get(None, ZERO) + prob
            else:
                for tt, g in T.items():
                    key = (n - 1, tt)
                    nxt[key] = nxt.get(key, ZERO) + prob * g
        cur = nxt
    return cur


def forward_age(X, T, C):
    """Exact age law from the admission chain, eq. (40)."""
    max_t = max(T)
    states = [(n, r) for n in range(1, C + 1) for r in range(1, max_t + 1)]
    idx = {s: i for i, s in enumerate(states)}
    u = renewal_u(X, max_t + max(X))
    info = {}
    P = zeros(len(states), len(states))
    for s in states:
        n, r = s
        ds = 1 if n < C else r
        ks = sum(u[:ds], ZERO)
        lt = {}
        for t in range(ds, ds + max(X)):
            lt[t] = sum((u[v] * X.get(t - v, ZERO)
                         for v in range(ds)), ZERO)
        lt = {t: p for t, p in lt.items() if p}
        info[s] = (ds, ks, lt)
        for t, pt in lt.items():
            for st, prob in _drain(X, T, C, s, t).items():
                if st is None:
                    for tt, g in T.items():
                        P[idx[s]][idx[(1, tt)]] += pt * prob * g
                else:
                    nn, rr = st
                    assert nn < C, "admission into a full queue"
                    P[idx[s]][idx[(nn + 1, rr)]] += pt * prob
    x0 = [ZERO] * len(states)
    for tt, g in T.items():
        x0[idx[(1, tt)]] = g
    sigma = solve_stationary(P, x0)
    kappa = sum((sigma[idx[s]] * info[s][1] for s in states), ZERO)
    # delay law m_s(b): r + sum of n-1 fresh services
    inner = [ZERO]
    for s in states:
        n, r = s
        if not sigma[idx[s]]:
            continue
        delay = {r: ONE}
        for _ in range(n - 1):
            delay = convolve(delay, T)
        for bb, mb in delay.items():
            for t, lt in info[s][2].items():
                base = max(bb - t, 0)
                for v in range(t):
                    deg = base + v
                    while len(inner) <= deg:
                        inner.append(ZERO)
                    inner[deg] += sigma[idx[s]] * mb * lt
    Gpoly = [ZERO] * (max_t + 1)
    for t, g in T.items():
        Gpoly[t] = g
    H = poly_scale(poly_mul(Gpoly, inner), ONE / (mean(X) * kappa))
    res = BackwardResult()
    res.age_poly = trim(H)
    res.age_pmf = pmf_from_poly(res.age_poly)
    res.mean_age = poly_mean(res.age_poly)
    res.sigma = {s: sigma[idx[s]] for s in states if sigma[idx[s]]}
    res.kappa = kappa
    res.throughput = ONE / (mean(X) * kappa)
    res.blocking = ONE - res.throughput * mean(X)
    res.C = C
    return res


# ----------------------------------------------------------------------
# post-offer balance, rational service clock (Section IV-B2, eq. 13)
# ----------------------------------------------------------------------
def _post_offer_setup(T, C, zero, one):
    """Drain matrix D on blocks n=1..C, head residual r=1..max(T)."""
    d = max(T)
    n = C * d
    D = [[zero] * n for _ in range(n)]
    beta = [T.get(r, zero) for r in range(1, d + 1)]
    for lev in range(1, C + 1):
        base = (lev - 1) * d
        for r in range(1, d + 1):
            if r > 1:
                D[base + r - 1][base + r - 2] += one
            elif lev > 1:
                prev = (lev - 2) * d
                for j in range(d):
                    D[base][prev + j] += beta[j]
    return D, beta, d


def post_offer_age(X, T, C, h):
    """Exact age coefficients p(1..h) via eqs. (12)-(13), finite support."""
    D, beta, d = _post_offer_setup(T, C, ZERO, ONE)
    n = C * d
    FD = zeros(n, n)
    Dpow = identity(n)
    for x in range(1, max(X) + 1):
        Dpow = mat_mul(Dpow, D)
        if x in X:
            for i in range(n):
                for j in range(n):
                    FD[i][j] += X[x] * Dpow[i][j]
    # rho transition: y = rho F(D); block j -> min(j+1, C); missing -> 1
    P = zeros(n, n)
    for i in range(n):
        y = FD[i]
        missing = ONE - sum(y, ZERO)
        for j in range(d):
            P[i][j] += missing * beta[j]
        for lev in range(1, C + 1):
            dest = min(lev + 1, C)
            for j in range(d):
                P[i][(dest - 1) * d + j] += y[(lev - 1) * d + j]
    x0 = [ZERO] * n
    for j in range(d):
        x0[j] = beta[j]
    rho = solve_stationary(P, x0)
    return _post_offer_coeffs(X, mean(X), T, C, h, rho, D, beta, d,
                              exact=True)


def _post_offer_coeffs(x_pmf, mu_x, T, C, h, rho, D, beta, d, exact):
    """Age coefficients through h from a post-offer row rho (eq. 13).

    x_pmf may be a truncated prefix: only gap masses x < C*max(T)
    enter F(V) / eta / i through degree h, exactly as in
    Proposition 1.  Works over Fraction (exact=True) or float.
    """
    zero = ZERO if exact else 0.0
    one = ONE if exact else 1.0
    n = C * d
    # V: head-residual countdown inside one block
    V = [[zero] * d for _ in range(d)]
    for r in range(2, d + 1):
        V[r - 1][r - 2] = one
    FV = [[zero] * d for _ in range(d)]
    Vpow = identity(d, zero, one)
    for x in range(1, C * d + 1):
        Vpow = mat_mul(Vpow, V)
        px = x_pmf.get(x, zero)
        if px:
            for i in range(d):
                for j in range(d):
                    FV[i][j] += px * Vpow[i][j]
        if not any(any(row) for row in Vpow):
            break
    rho_blocks = [rho[(lev - 1) * d:lev * d] for lev in range(1, C + 1)]
    b_adm = []
    for lev in range(1, C + 1):
        if lev < C:
            b_adm.append(rho_blocks[lev - 1][:])
        else:
            sub = row_mat(rho_blocks[lev - 1], FV)
            b_adm.append([rho_blocks[lev - 1][j] - sub[j]
                          for j in range(d)])
    # eta series: eta_n = b_n (n<C); eta_C coeffs E_k (eq. 12)
    eta = []
    for lev in range(1, C + 1):
        if lev < C:
            eta.append([b_adm[lev - 1][:]] + [[zero] * d] * h)
        else:
            E = [b_adm[lev - 1][:]]
            Vpows = [identity(d, zero, one)]
            for _ in range(h):
                Vpows.append(mat_mul(Vpows[-1], V))
            for k in range(1, h + 1):
                row = [zero] * d
                for x in range(1, k + 1):
                    px = x_pmf.get(x, zero)
                    if px:
                        shifted = row_mat(E[k - x], Vpows[x])
                        row = [row[j] + px * shifted[j] for j in range(d)]
                E.append(row)
            eta.append(E)
    # u(z) = z (I-zD)^{-1} (I-D) 1 ; i(z) coeffs Fbar_X(k)(1 - D^k 1)
    ones = [one] * n
    Dones = mat_vec(D, ones)
    resid = [ones[i] - Dones[i] for i in range(n)]
    u_coeffs = [[zero] * n]
    vec = resid[:]
    Dk_ones = [ones[:]]
    cur = ones[:]
    for k in range(1, h + 1):
        u_coeffs.append(vec[:])
        vec = mat_vec(D, vec)
        cur = mat_vec(D, cur)
        Dk_ones.append(cur[:])
    # survival of X from prefix: caller supplies full masses when exact;
    # for a truncated prefix the missing tail is added by _surv_x hook
    surv = []
    cum = zero
    for k in range(h + 1):
        if k >= 1:
            cum += x_pmf.get(k, zero)
        surv.append(one - cum)
    i_coeffs = []
    for k in range(h + 1):
        i_coeffs.append([surv[k] * (one - Dk_ones[k][i])
                         for i in range(n)])
    UT = [survival(T, k) if exact else
          sum(w for v, w in T.items() if v > k) for k in range(h + 1)]
    Gc = [T.get(t, zero) for t in range(h + 1)]
    # mu_X H(z) = U_T(z) sum_n b_n u_n(z) + G(z) sum_n eta_n(z) i_n(z)
    first = [zero] * (h + 1)
    for k in range(h + 1):
        total = zero
        for lev in range(1, C + 1):
            blk = u_coeffs[k][(lev - 1) * d:lev * d]
            total += sum(b_adm[lev - 1][j] * blk[j] for j in range(d))
        first[k] = total
    second = [zero] * (h + 1)
    for k in range(h + 1):
        total = zero
        for lev in range(1, C + 1):
            for a in range(k + 1):
                erow = eta[lev - 1][a]
                icol = i_coeffs[k - a][(lev - 1) * d:lev * d]
                total += sum(erow[j] * icol[j] for j in range(d))
        second[k] = total
    coeffs = [zero] * (h + 1)
    for k in range(h + 1):
        val = zero
        for a in range(k + 1):
            val += UT[a] * first[k - a] + Gc[a] * second[k - a]
        coeffs[k] = val / mu_x
    throughput = sum(sum(blk, zero) for blk in b_adm) / mu_x
    return coeffs, throughput, rho_blocks, b_adm



def _apply_D_row(vec, C, d, beta):
    """Row vector times drain matrix D, exploiting its sparse form."""
    out = [0.0] * (C * d)
    for lev in range(1, C + 1):
        base = (lev - 1) * d
        for r in range(1, d):
            out[base + r - 1] += vec[base + r]
        if lev < C:
            src = vec[lev * d]  # state (lev+1, 1) completes
            if src:
                for j in range(d):
                    out[base + j] += src * beta[j]
    return out


def post_offer_age_float(x_pmf, mu_x, T_float, C, h, iters=4000):
    """Float post-offer evaluation for large capped service (VII-B).

    x_pmf: dict of gap masses for x < C*max(T) (exact prefix);
    T_float: dict {t: float}.  rho by power iteration.
    """
    D, beta, d = _post_offer_setup(T_float, C, 0.0, 1.0)
    n = C * d
    rho = [0.0] * n
    for j in range(d):
        rho[j] = beta[j]
    xs = sorted(x for x in x_pmf if x < C * d)
    for _ in range(iters):
        # y = rho F(D) = sum_x p_x rho D^x, iterating D step by step
        y = [0.0] * n
        vec = rho[:]
        prev = 0
        for x in xs:
            for _step in range(x - prev):
                vec = _apply_D_row(vec, C, d, beta)
            prev = x
            px = x_pmf[x]
            for i in range(n):
                y[i] += px * vec[i]
        missing = 1.0 - sum(y)
        nxt = [0.0] * n
        for j in range(d):
            nxt[j] += missing * beta[j]
        for lev in range(1, C + 1):
            dest = min(lev + 1, C)
            for j in range(d):
                nxt[(dest - 1) * d + j] += y[(lev - 1) * d + j]
        delta = max(abs(nxt[i] - rho[i]) for i in range(n))
        rho = nxt
        if delta < 1e-14:
            break
    coeffs, throughput, _, _ = _post_offer_coeffs(
        x_pmf, mu_x, T_float, C, h, rho, D, beta, d, exact=False)
    return coeffs, throughput


# ----------------------------------------------------------------------
# geometric inputs: mixture law (Proposition 4) and growth (Theorem 4)
# ----------------------------------------------------------------------
def geo_Dn_tail(n, h, gamma):
    """P(D_n > h), D_n = sum of n+1 Geo(gamma) services minus 1.

    Equals P(Bin(h+1, gamma) <= n) (Section VI-A).  Exact Fraction.
    """
    if h < 0:
        return ONE
    total = ZERO
    for j in range(0, min(n, h + 1) + 1):
        total += (F(comb(h + 1, j)) * gamma ** j
                  * (ONE - gamma) ** (h + 1 - j))
    return total


def geo_Dstar_tail(h, p, gamma):
    """P(D_* > h), D_* = T_1 + T_2 + X - 1, exact Fraction."""
    if h < 0:
        return ONE
    b = ONE - p
    total = b ** (h + 1)  # X > h+1
    for x in range(1, h + 2):
        px = p * b ** (x - 1)
        k = h + 1 - x  # need T_1+T_2 > k
        if k < 2:
            tail = ONE
        else:
            tail = geo_Dn_tail(1, k - 1, gamma)
        total += px * tail
    return total


def geo_weights(p, gamma, C):
    """Mixture weights of eq. (27): returns (b, [w_1..w_C], Z_C)."""
    a, b = ONE - gamma, ONE - p
    r = p * a / (b * gamma)
    w = [(p / gamma) * r ** (n - 1) for n in range(1, C + 1)]
    return b, w, b + sum(w, ZERO)


def geo_violation(p, gamma, C, h):
    b, w, Z = geo_weights(p, gamma, C)
    val = b * geo_Dstar_tail(h, p, gamma)
    for n in range(1, C + 1):
        val += w[n - 1] * geo_Dn_tail(n, h, gamma)
    return val / Z


def geo_mean(p, gamma, C):
    b, w, Z = geo_weights(p, gamma, C)
    val = b * (F(2) / gamma + ONE / p - ONE)
    for n in range(1, C + 1):
        val += w[n - 1] * (F(n + 1) / gamma - ONE)
    return val / Z


def geo_throughput(p, gamma, C):
    """Admission rate: offers admitted unless full; from mixture Z.

    lambda_C = p * P(not full at an offer); for geometric inputs the
    post-offer occupancy is truncated geometric with ratio r, giving
    lambda_C = (p/gamma) * (something)...  Computed instead from the
    mean interdelivery identity via the C=1..C recursion on blocking:
    blocking_C = w_C / Z_C is verified against finite-support
    truncation in the benchmark; here use lambda = p(1 - w_C/Z_C).
    """
    b, w, Z = geo_weights(p, gamma, C)
    return p * (ONE - w[C - 1] / Z)


def geo_optimal_capacity(p, gamma, h, cap=100000):
    """Least minimizer C_h by the local rule (28); C=1 if p >= gamma."""
    if p >= gamma:
        return 1
    C = 1
    while C < cap:
        if geo_Dn_tail(C + 1, h, gamma) >= geo_violation(p, gamma, C, h):
            return C
        C += 1
    return C


def geo_growth_constants(p, gamma):
    """c, ell_* of Theorem 4 (floats), for 0 < p < gamma < 1."""
    pf, gf = float(p), float(gamma)
    a, b = 1 - gf, 1 - pf
    target = -log(b)

    def rate(x):
        return x * log(x / gf) + (1 - x) * log((1 - x) / a)

    lo, hi = 1e-12, gf - 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        if rate(mid) > target:
            lo = mid
        else:
            hi = mid
    c = (lo + hi) / 2
    ell = log(gf * (1 - c) / (a * c))
    return c, ell


def geo_infinite(p, gamma, h=None):
    """C -> infinity limits when r < 1 (below saturation)."""
    a, b = ONE - gamma, ONE - p
    r = p * a / (b * gamma)
    if r >= 1:
        raise ValueError("infinite capacity needs r < 1")
    w1 = p / gamma
    Z = b + w1 / (ONE - r)
    mean_inf = (b * (F(2) / gamma + ONE / p - ONE)
                + w1 * ((ONE / gamma) * (ONE / (ONE - r) ** 2)
                        + (ONE / gamma - ONE) / (ONE - r))) / Z
    out = {"Z": Z, "mean": mean_inf}
    if h is not None:
        # sum_{n>=1} w_n P(D_n>h): terms decay like r^n, sum exactly
        # to n = h+2 (tail = 1 beyond) plus geometric remainder
        val = b * geo_Dstar_tail(h, p, gamma)
        n = 1
        while n <= h + 1:
            val += w1 * r ** (n - 1) * geo_Dn_tail(n, h, gamma)
            n += 1
        val += w1 * r ** (h + 1) / (ONE - r)
        out["violation"] = val / Z
    return out


# ----------------------------------------------------------------------
# workload lower bound (Lemma 1) and finite capacity search (Thm 3)
# ----------------------------------------------------------------------
def workload_stationary(X, T, m):
    """Stationary law of Z_m (eq. 22), states 1..m, exact Fraction."""
    P = zeros(m, m)
    for z in range(1, m + 1):
        for x, px in X.items():
            base = max(z - x, 0)
            for t, g in T.items():
                P[z - 1][min(m, base + t) - 1] += px * g
    x0 = [ZERO] * m
    for t, g in T.items():
        x0[min(m, t) - 1] += g
    return solve_stationary(P, x0)


def workload_bound(X, T, m, h=None):
    """l at cap m: violation bound (24) if h given, else mean (25)."""
    pi = workload_stationary(X, T, m)
    mu_x = mean(X)
    if h is not None:
        acc = ZERO
        for z in range(1, m + 1):
            if not pi[z - 1]:
                continue
            for x, px in X.items():
                resid = max(z - x, 0)
                for t, g in T.items():
                    room = h + 1 - t - resid
                    acc += pi[z - 1] * px * g * min(x, max(room, 0))
        return ONE - acc / mu_x
    acc = ZERO
    for z in range(1, m + 1):
        if not pi[z - 1]:
            continue
        for x, px in X.items():
            acc += pi[z - 1] * px * x * max(z - x, 0)
    return (mean(T) + (moment(X, 2) - mu_x) / (2 * mu_x)
            + acc / mu_x)


def capacity_cost(X, T, C, h=None):
    res = backward_age(X, T, C)
    return violation(res, h) if h is not None else res.mean_age


def certified_optimum(X, T, h=None, kmax=60):
    """Theorem 3 search: evaluate c_C, stop when l_K > min_{C<K} c_C.

    Returns dict with costs, bounds tried, stopping K (or None),
    argmin set over evaluated capacities, and tie-case flags.
    """
    t0 = min(T)
    tie_all = all(t <= x for t in T for x in X)
    if h is not None and h < t0:
        return {"tie": "h<t0", "costs": {}, "bounds": {}, "K": None,
                "argmin": None}
    if tie_all:
        return {"tie": "P(T>X)=0", "costs": {1: capacity_cost(X, T, 1, h)},
                "bounds": {}, "K": None, "argmin": [1]}
    costs = {1: capacity_cost(X, T, 1, h)}
    bounds = {}
    K = 2
    while K <= kmax:
        m_k = 1 + (K - 1) * t0
        bounds[K] = workload_bound(X, T, m_k, h)
        if bounds[K] > min(costs.values()):
            best = min(costs.values())
            return {"tie": None, "costs": costs, "bounds": bounds,
                    "K": K,
                    "argmin": sorted(c for c, v in costs.items()
                                     if v == best)}
        costs[K] = capacity_cost(X, T, K, h)
        K += 1
    best = min(costs.values())
    return {"tie": None, "costs": costs, "bounds": bounds, "K": None,
            "argmin": sorted(c for c, v in costs.items() if v == best)}


# ----------------------------------------------------------------------
# Monte Carlo simulator (independent sanity check, float)
# ----------------------------------------------------------------------
def simulate(X, T, C, slots=400000, seed=1, warmup=20000):
    """Boundary-convention simulation; returns (mean age, V(h) dict)."""
    rng = random.Random(seed)
    xs = sorted(X.items())
    ts = sorted(T.items())

    def draw(items):
        u = rng.random()
        acc = 0.0
        for k, w in items:
            acc += float(w)
            if u < acc:
                return k
        return items[-1][0]

    queue = []          # ages of residents, head first
    head_rem = 0
    countdown = 0       # slots until next offer boundary; 0 = now
    delta = None
    total = 0
    count = 0
    viol = {h: 0 for h in (2, 4, 8, 16)}
    for s in range(slots):
        if delta is not None and s >= warmup:
            total += delta
            count += 1
            for h in viol:
                if delta > h:
                    viol[h] += 1
        if countdown == 0:
            if len(queue) < C:
                queue.append(0)
                if len(queue) == 1:
                    head_rem = draw(ts)
            countdown = draw(xs)
        # advance one slot
        queue = [a + 1 for a in queue]
        if delta is not None:
            delta += 1
        countdown -= 1
        if queue:
            head_rem -= 1
            if head_rem == 0:
                delta = queue.pop(0)
                if queue:
                    head_rem = draw(ts)
    return total / count, {h: v / count for h, v in viol.items()}


# ----------------------------------------------------------------------
# rational PGFs and signed coordinates (Section IV-A, VII-A)
# ----------------------------------------------------------------------
def _poly_from_roots_form(a, c, b):
    """R(z) = 1/(1-a z) + b (1-c a z)/(1-2 c a z + a^2 z^2).

    Returns (num, den) Fraction polynomials with R = num/den.
    """
    # den = (1-a z)(1-2ca z+a^2 z^2)
    den = [ONE,
           -(a + 2 * c * a),
           a * a + 2 * c * a * a,
           -a ** 3]
    # num = (1-2ca z+a^2 z^2) + b(1-ca z)(1-a z)
    num = [ONE + b,
           -2 * c * a - b * a * (c + ONE),
           a * a + b * c * a * a]
    return num, den


def rational_pgf(a, c, b):
    """PGF of mass prop. to a^k (1+b cos k theta), theta=arccos c.

    G(z) = z R(z)/R(1); returns (num, den) with G = num/den, den(0)=1
    up to the normalization folded into num.
    """
    num, den = _poly_from_roots_form(F(a), F(c), F(b))
    r1 = poly_eval(num, ONE) / poly_eval(den, ONE)
    gnum = [ZERO] + [x / r1 for x in num]
    return gnum, den


def pgf_series(num, den, terms):
    """Series coefficients of num/den (den[0] != 0), exact Fraction."""
    out = []
    for k in range(terms):
        val = num[k] if k < len(num) else ZERO
        for i in range(1, min(k, len(den) - 1) + 1):
            val -= den[i] * out[k - i]
        out.append(val / den[0])
    return out


def lemma3_clock(num, den):
    """Finite residual representation (alpha, Q) from Lemma 3.

    d = max(deg num, deg den); s_i = P(Z > i); Q superdiagonal
    s_{i+1}/s_i, last row -d_{d-j} s_j / s_{d-1} with d_i = [z^i]den
    normalized to den(0)=1.
    """
    d = max(len(trim(num)) - 1, len(trim(den)) - 1)
    coeffs = pgf_series(num, den, d + 2)
    surv = []
    cum = ZERO
    for i in range(d + 1):
        cum += coeffs[i] if i < len(coeffs) else ZERO
        surv.append(ONE - cum)  # s_i = P(Z > i)
    den_n = [x / den[0] for x in den] + [ZERO] * (d + 1)
    Q = zeros(d, d)
    for i in range(d - 1):
        Q[i][i + 1] = surv[i + 1] / surv[i]
    for j in range(d):
        Q[d - 1][j] = -den_n[d - j] * surv[j] / surv[d - 1]
    alpha = [ONE] + [ZERO] * (d - 1)
    return alpha, Q, surv


def _mat_poly_eval(coeffs, A):
    n = len(A)
    zero = A[0][0] * 0
    out = [[zero] * n for _ in range(n)]
    power = identity(n, zero, zero + 1)
    for c in coeffs:
        if c:
            cc = c + zero  # coerce Fraction into float/complex if needed
            for i in range(n):
                for j in range(n):
                    out[i][j] += cc * power[i][j]
        power = mat_mul(power, A)
    return out


def _mat_function_rational(num, den, A):
    """num(A) den(A)^{-1} via solving den(A) Y = num(A) columnwise.

    num/den commute as polynomials in A, so this is G(A) for
    G = num/den.
    """
    n = len(A)
    numA = _mat_poly_eval(num, A)
    denA = _mat_poly_eval(den, A)
    cols = []
    for j in range(n):
        cols.append(solve_linear([row[:] for row in denA],
                                 [numA[i][j] for i in range(n)]))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def rational_example_age(z, C):
    """Section VII-A example: H_C(z) for rational/complex z.

    X: (a,c,b)=(1/2,3/5,1/2); T: (1/3,5/13,1/3).  Arrival clock from
    Lemma 3 (signed coordinates); service enters through G(S) and the
    augmented block (11).  Exact Fraction when z is Fraction.
    Returns dict with H, b_j, d_j rows, a_0, e_0 ell, pi, throughput.
    """
    fnum, fden = rational_pgf(F(1, 2), F(3, 5), F(1, 2))
    gnum, gden = rational_pgf(F(1, 3), F(5, 13), F(1, 3))
    alpha, Q, _ = lemma3_clock(fnum, fden)
    d = len(alpha)
    zero = z * 0
    one = zero + 1
    Qz = [[x + zero for x in row] for row in Q]
    alphaz = [x + zero for x in alpha]
    q = [one - sum(Qz[r], zero) for r in range(d)]
    Mmat = [[Qz[i][j] + q[i] * alphaz[j] for j in range(d)]
            for i in range(d)]
    n = 1 + C * d

    def blk(b):
        return 1 + (b - 1) * d

    S = [[zero] * n for _ in range(n)]
    for j in range(d):
        S[0][blk(1) + j] = alphaz[j]
    for lev in range(1, C + 1):
        for i in range(d):
            for j in range(d):
                S[blk(lev) + i][blk(lev) + j] += Qz[i][j]
                dest = blk(lev + 1) if lev < C else blk(lev)
                S[blk(lev) + i][dest + j] += q[i] * alphaz[j]
    GS = _mat_function_rational(gnum, gden, S)

    def xi_of(pi):
        xi = [zero] * n
        xi[0] = sum(pi[0], zero)
        for lev in range(1, C):
            for j in range(d):
                xi[blk(lev) + j] = pi[lev][j]
        return xi

    def step(pi):
        y = row_mat(xi_of(pi), GS)
        return [y[blk(k + 1):blk(k + 1) + d] for k in range(C)]

    # stationary pi: linear system pi = step(pi), sum pi = 1
    m = C * d
    A = [[zero] * m for _ in range(m)]
    for col in range(m):
        basis = [[zero] * d for _ in range(C)]
        basis[col // d][col % d] = one
        img = step(basis)
        for k in range(C):
            for j in range(d):
                A[k * d + j][col] = (one if k * d + j == col else zero) \
                    - img[k][j]
    A[-1] = [one] * m
    rhs = [zero] * (m - 1) + [one]
    flat = solve_linear(A, rhs)
    pi = [flat[k * d:(k + 1) * d] for k in range(C)]
    xi = xi_of(pi)

    def block_G(R, B):
        """Upper-right block of G([[S, R], [0, B]])  (eq. 11)."""
        nb = len(B)
        aug = [[zero] * (n + nb) for _ in range(n + nb)]
        for i in range(n):
            for j in range(n):
                aug[i][j] = S[i][j]
            for j in range(nb):
                aug[i][n + j] = R[i][j]
        for i in range(nb):
            for j in range(nb):
                aug[n + i][n + j] = B[i][j]
        GA = _mat_function_rational(gnum, gden, aug)
        return [row[n:] for row in GA[:n]]

    b_vals, d_rows = [], []
    for j in range(C):
        hcol = [zero] * n
        if j == 0:
            hcol[0] = one
        else:
            for i in range(d):
                hcol[blk(j) + i] = q[i]
        Gcal = block_G([[hcol[i]] for i in range(n)], [[z]])
        b_vals.append(z * sum(xi[i] * Gcal[i][0] for i in range(n)))
        R = [[hcol[i] * alphaz[jj] for jj in range(d)] for i in range(n)]
        Bj = Qz if j < C - 1 else Mmat
        Bz = [[z * Bj[i][jj] for jj in range(d)] for i in range(d)]
        Gcal2 = block_G(R, Bz)
        d_rows.append([z * sum(xi[i] * Gcal2[i][jj] for i in range(n))
                       for jj in range(d)])
    # backward recursion at this z
    gz = poly_eval(gnum, z) / poly_eval(gden, z) \
        if not isinstance(z, complex) else \
        sum(complex(c) * z ** i for i, c in enumerate(gnum)) / \
        sum(complex(c) * z ** i for i, c in enumerate(gden))
    # G(zQ): rational function of the matrix zQ
    zQ = [[z * Qz[i][j] for j in range(d)] for i in range(d)]
    GzQ = _mat_function_rational(gnum, gden, zQ)
    a_next, e_next = zero, [zero] * d
    a_vals = [None] * C
    e_vals = [None] * C
    for j in range(C - 1, -1, -1):
        a_vals[j] = b_vals[j] + gz * a_next
        shifted = row_mat(e_next, GzQ)
        e_vals[j] = [d_rows[j][i] + shifted[i] for i in range(d)]
        a_next, e_next = a_vals[j], e_vals[j]
    # ell(z) = Q (I - zQ)^{-1} 1 ; ell(1) likewise
    def ell_at(zz):
        A = [[(one if i == j else zero) - zz * Qz[i][j]
              for j in range(d)] for i in range(d)]
        sol = solve_linear(A, [one] * d)
        return mat_vec(Qz, sol)

    ell_z = ell_at(z)
    ell_1 = ell_at(one)
    # mu_T = G'(1)
    def rat_deriv_at_1(num, den):
        nv = poly_eval(num, ONE)
        dv = poly_eval(den, ONE)
        nd = sum(F(i) * num[i] for i in range(len(num)))
        dd = sum(F(i) * den[i] for i in range(len(den)))
        return (nd * dv - nv * dd) / dv ** 2

    mu_t = rat_deriv_at_1(gnum, gden)
    ybar = mu_t + sum(pi[0][i] * ell_1[i] for i in range(d))
    UT = (one - gz) / (one - z) if z != 1 else mu_t
    e0ell = sum(e_vals[0][i] * ell_z[i] for i in range(d))
    H = (a_vals[0] * UT + gz * e0ell) / ybar
    return {"H": H, "b": b_vals, "d": d_rows, "a0": a_vals[0],
            "e0ell": e0ell, "pi": pi, "throughput": one / ybar,
            "ybar": ybar, "Gz": gz, "alpha": alpha, "Q": Q,
            "mu_t": mu_t, "mu_x": rat_deriv_at_1(fnum, fden)}


def rational_example_table(C, N=512):
    """Table I mean/violation by DFT of H_C on the unit circle."""
    import cmath
    vals = []
    for k in range(N):
        z = cmath.exp(2j * 3.141592653589793 * k / N)
        if k == 0:
            vals.append(1.0 + 0j)
        else:
            vals.append(rational_example_age(z, C)["H"])
    coeffs = []
    for m in range(N):
        s = sum(vals[k] * cmath.exp(-2j * 3.141592653589793 * k * m / N)
                for k in range(N)) / N
        coeffs.append(s.real)
    mean_age = sum(m * coeffs[m] for m in range(N))
    viol8 = 1.0 - sum(coeffs[:9])
    return mean_age, viol8, coeffs


# ----------------------------------------------------------------------
# certified truncation (Proposition 2) and Section VII-B / VII-C laws
# ----------------------------------------------------------------------
def truncation_bound(C, M, eps, f_T_M, u, kappa_tilde, H0):
    """delta_{C,M} of eq. (17).  u: renewal probs u_0..u_{M-1}."""
    delta_star = min(ONE, H0 * eps)
    D_M = f_T_M
    # Fbar_T(v) for v<M is supplied through u-independent caller data:
    # here u entries are (u_v, Fbar_T(v)) pairs if tuples given
    for item in u:
        if isinstance(item, tuple):
            uv, fbar = item
            D_M += uv * min(delta_star, fbar)
    W_M = min(ONE, D_M / kappa_tilde)
    return ONE - (ONE - W_M) * (ONE - eps) ** C, D_M, W_M


def sparse_law_pmf(kind, upto):
    """Section VII-B laws: X: 1 w.p. 1/4 else 3*2^J; T: 1 w.p. 1/2
    else 4*2^J; P(J=j) = (15/16) 16^{-j}.  Masses for values <= upto
    plus exact tail mass above upto."""
    if kind == "X":
        base, p_atom, mult = 1, F(1, 4), 3
    else:
        base, p_atom, mult = 1, F(1, 2), 4
    pmf = {base: p_atom}
    j = 0
    while True:
        v = mult * 2 ** j
        mass = (ONE - p_atom) * F(15, 16) * F(1, 16) ** j
        if v > upto:
            break
        pmf[v] = pmf.get(v, ZERO) + mass
        j += 1
    tail = ONE - sum(pmf.values(), ZERO)
    return pmf, tail


def capped_service(M):
    """T wedge M for the VII-B service law, exact Fraction pmf."""
    pmf, tail = sparse_law_pmf("T", M - 1)
    # mass at exactly M from the uncapped law plus tail above M-1
    # already includes P(T=M) when M is a support point; recompute:
    full, _ = sparse_law_pmf("T", M)
    capped = {v: w for v, w in full.items() if v < M}
    capped[M] = ONE - sum(capped.values(), ZERO)
    return capped


def poly_tail_service_survival(k):
    """Fbar_T(k) for eq. (34), exact Fraction."""
    val = F(8, (k + 2) * (k + 3) * (k + 4))
    if k < 2:
        val += F(2, 3)
    return val


def poly_tail_service_pmf(t):
    return (poly_tail_service_survival(t - 1)
            - poly_tail_service_survival(t))


def poly_tail_f(h):
    """f_T(h) = E[(T-h)^+] for eq. (34); formula for h>=2 in paper."""
    if h >= 2:
        return F(4, (h + 2) * (h + 3))
    return sum((poly_tail_service_survival(v)
                for v in range(h, 2)), ZERO) + poly_tail_f(2)


def geo_gap_c1_age_coeffs(p, service_pmf, service_survival, h):
    """Age coefficients at C=1 with geometric gaps, arbitrary service.

    H_1(z) = [U_T(z)G(z) + G(z)^2 (1-p)/(1-(1-p)z)] / (mu_T+(1-p)/p)
    by memorylessness of the Bernoulli offer process at delivery.
    service_pmf(t), service_survival(k) exact Fraction callables;
    mu_T supplied through service_survival sum identity by caller
    via the returned normalization check.
    """
    b = ONE - p
    G = [ZERO] + [service_pmf(t) for t in range(1, h + 1)]
    UT = [service_survival(k) for k in range(h + 1)]
    first = [sum((UT[a] * G[k - a] for a in range(k + 1)), ZERO)
             for k in range(h + 1)]
    G2 = [sum((G[a] * G[k - a] for a in range(k + 1)), ZERO)
          for k in range(h + 1)]
    second = []
    acc = ZERO
    for k in range(h + 1):
        acc = G2[k] + b * acc
        second.append(b * acc)
    return first, second


def remark1_age1(service):
    """p_{Delta,1}(1) for C=1, X=2: P(T=1)/(2 E[ceil(T/2)]) (Rem. 1)."""
    denom = sum((w * ((t + 1) // 2) for t, w in service.items()), ZERO)
    return service.get(1, ZERO) / (2 * denom)


def sparse_survival(kind, k):
    """P(Z > k) for the VII-B sparse laws, exact Fraction."""
    if kind == "X":
        p_atom, mult = F(1, 4), 3
    else:
        p_atom, mult = F(1, 2), 4
    total = p_atom if k < 1 else ZERO
    j = 0
    while mult * 2 ** j <= k:
        j += 1
    # sum_{i>=j} (1-p_atom)(15/16)16^{-i} = (1-p_atom)16^{-j}
    return total + (ONE - p_atom) * F(1, 16) ** j


def sparse_integrated_tail(kind, k):
    """f_Z(k) = E[(Z-k)^+] for VII-B laws, exact Fraction series."""
    if kind == "X":
        p_atom, mult = F(1, 4), 3
    else:
        p_atom, mult = F(1, 2), 4
    total = ZERO
    if k < 1:
        total += p_atom * (1 - k)
    j = 0
    while j < 200:
        v = mult * 2 ** j
        if v > k:
            total += F(v - k) * (ONE - p_atom) * F(15, 16) * F(1, 16) ** j
        j += 1
    return total


def vii_b_row(M):
    """One row of Table II: capped violation (float) + bound (17)."""
    mu_x = F(149, 56)
    capped = capped_service(M)
    xpmf, _ = sparse_law_pmf("X", 2 * M - 1)
    coeffs, thr = post_offer_age_float(
        {k: float(v) for k, v in xpmf.items()}, float(mu_x),
        {k: float(v) for k, v in capped.items()}, 2, 8)
    viol = 1.0 - sum(coeffs[:9])
    eps = sparse_survival("T", M)
    f_t = sparse_integrated_tail("T", M)
    xfull, _ = sparse_law_pmf("X", M)
    u = renewal_u(xfull, M - 1)
    pairs = [(u[v], sparse_survival("T", v)) for v in range(M)]
    kappa = ONE / (mu_x * F(thr).limit_denominator(10 ** 12))
    delta, d_m, w_m = truncation_bound(2, M, eps, f_t, pairs, kappa,
                                       F(16))
    return {"M": M, "violation": viol, "bound": delta,
            "throughput": thr, "eps": eps, "D_M": d_m, "W_M": w_m}


def poly_tail_throughput(C, terms=60000):
    """Throughput at capacity C, geo gaps p=1/4, service law (34).

    Float: arrival clock is one-dimensional (Q = 1-p), S is
    (1+C)x(1+C); G(S) = sum_t g_t S^t truncated with tail mass
    ~4/terms^2.  pi from the departure balance (8).
    """
    p = 0.25
    d = 1
    n = 1 + C
    S = [[0.0] * n for _ in range(n)]
    S[0][1] = 1.0
    for lev in range(1, C + 1):
        S[lev][lev] += 1 - p
        dest = lev + 1 if lev < C else lev
        S[lev][dest] += p
    GS = [[0.0] * n for _ in range(n)]
    power = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for t in range(1, terms + 1):
        power = mat_mul(power, S)
        g = (8.0 / ((t + 1) * (t + 2) * (t + 3))
             - 8.0 / ((t + 2) * (t + 3) * (t + 4))
             + (2.0 / 3.0 if t == 2 else 0.0))
        if g:
            for i in range(n):
                for j in range(n):
                    GS[i][j] += g * power[i][j]
    # pi_k = [xi G(S)]_{k+1}, xi = (pi_0, pi_1, ..., pi_{C-1}, 0)
    A = [[0.0] * C for _ in range(C)]
    for col in range(C):
        xi = [0.0] * n
        if col == 0:
            xi[0] = 1.0
        else:
            xi[col] = 1.0
        y = row_mat(xi, GS)
        for k in range(C):
            A[k][col] = (1.0 if k == col else 0.0) - y[k + 1]
    A[-1] = [1.0] * C
    pi = solve_linear(A, [0.0] * (C - 1) + [1.0])
    # ell(1) = Q/(1-Q) with Q=1-p  ->  (1-p)/p ; ybar = mu_T + pi_0 ell
    ybar = 2.0 + pi[0] * (1 - p) / p
    return 1.0 / ybar, pi

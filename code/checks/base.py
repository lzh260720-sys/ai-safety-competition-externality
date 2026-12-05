"""Independent base-model solver for the paper-3 v3 logic review (Claude, 2026-12-04).

Written from the model description in paper3_v3.tex (Section 2.1, Appendix C), without
reusing the figure-data code. Pure Python (math only).

Model: firm i chooses x_i, s_iU, s_iT, s_iS >= 0 with x + sum s <= B_i.
  profit_i = F(x_i) - sum_j K_ij h(s_ij) - sum_j w_ij (floor_ij - s_ij)_+ + M * q_i / sum_l q_l
  F(x) = 8 x - x^2 / 2, h(s) = exp(-s), q_i = x_i (+ sum psi_j s_ij in the psi version).
Welfare per firm: F(x_i) - sum_j D_j exp(-s_ij) (rent, fines, compensation are transfers).
"""
import math

A0, A1 = 8.0, 1.0
K0 = (30.0, 18.0, 18.0)
D0 = (30.0, 36.0, 36.0)
B0 = 6.0
J = 3


def F(x):
    return A0 * x - 0.5 * A1 * x * x


def Fp(x):
    return A0 - A1 * x


def bisect(f, lo, hi, tol=1e-14, maxit=400):
    flo = f(lo)
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- safety water-filling
def s_of_mu(mu, K, floor=0.0, w=0.0, nu=1.0):
    """Safety in one class when the shadow price of resources is mu.
    Marginal value m(s) = K nu e^{-s} + w 1[s < floor]."""
    Kn = K * nu
    if floor > 0 and w > 0:
        if mu <= Kn * math.exp(-floor):
            return math.log(Kn / mu)
        if mu <= Kn * math.exp(-floor) + w:
            return floor
        return max(0.0, math.log(Kn / (mu - w)))
    return max(0.0, math.log(Kn / mu))


def safety_alloc(Bs, K, floors=(0, 0, 0), ws=(0, 0, 0), nus=(1, 1, 1)):
    """Split safety budget Bs across classes. Returns (s, mu)."""
    if Bs <= 0:
        mu = max(K[j] * nus[j] + (ws[j] if floors[j] > 0 else 0.0) for j in range(J))
        return (0.0, 0.0, 0.0), mu
    def tot(mu):
        return sum(s_of_mu(mu, K[j], floors[j], ws[j], nus[j]) for j in range(J)) - Bs
    hi = max(K[j] * nus[j] + ws[j] for j in range(J)) + 1.0
    lo = 1e-12
    mu = bisect(tot, lo, hi)
    s = tuple(s_of_mu(mu, K[j], floors[j], ws[j], nus[j]) for j in range(J))
    # renormalise tiny bisection residual (flat region when classes sit at floors)
    return s, mu


def safety_value(s, K, floors=(0, 0, 0), ws=(0, 0, 0), nus=(1, 1, 1)):
    return -sum(K[j] * nus[j] * math.exp(-s[j]) + ws[j] * max(0.0, floors[j] - s[j]) for j in range(J))


# ---------------------------------------------------------------- firm problem (psi = 0)
class Firm:
    def __init__(self, B=B0, K=K0, floors=(0, 0, 0), ws=(0, 0, 0), nus=(1, 1, 1)):
        self.B, self.K, self.floors, self.ws, self.nus = B, tuple(K), tuple(floors), tuple(ws), tuple(nus)

    def alloc_given_x(self, x):
        s, mu = safety_alloc(self.B - x, self.K, self.floors, self.ws, self.nus)
        return s, mu

    def best_response(self, R, M):
        """R = sum of rivals' qualities (= capability when psi = 0)."""
        def dpi(x):
            share_term = M * R / (x + R) ** 2 if (x + R) > 0 else 0.0
            _, mu = self.alloc_given_x(x)
            return Fp(x) + share_term - mu
        lo, hi = 1e-12, self.B - 1e-12
        if dpi(lo) <= 0:
            x = 0.0
        elif dpi(hi) >= 0:
            x = self.B
        else:
            x = bisect(dpi, lo, hi)
        s, mu = self.alloc_given_x(x)
        return x, s, mu

    def profit(self, x, s, R, M):
        share = x / (x + R) if (x + R) > 0 else 0.5
        return F(x) + safety_value(s, self.K, self.floors, self.ws, self.nus) + M * share

    def welfare(self, x, s, D=D0):
        return F(x) - sum(D[j] * self.nus[j] * math.exp(-s[j]) for j in range(J))


def nash(firms, M, x0=None, tol=1e-13, maxit=20000):
    n = len(firms)
    xs = list(x0) if x0 else [2.5] * n
    ss = [None] * n
    for it in range(maxit):
        delta = 0.0
        for i, f in enumerate(firms):
            R = sum(xs) - xs[i]
            x, s, mu = f.best_response(R, M)
            delta = max(delta, abs(x - xs[i]))
            xs[i], ss[i] = x, s
        if delta < tol:
            break
    return xs, ss


def single_firm(K=K0, B=B0):
    """Cooperative benchmark / single firm with M = 0 (fixed budget)."""
    f = Firm(B=B, K=K)
    return f.best_response(0.0, 0.0)


def social_opt(D=D0, B=B0):
    return single_firm(K=D, B=B)


def sym_eq(M, K=K0, B=B0):
    f = Firm(B=B, K=K)
    def g(x):
        _, mu = f.alloc_given_x(x)
        return Fp(x) + M / (4 * x) - mu
    x = bisect(g, 1e-9, B - 1e-12)
    s, mu = f.alloc_given_x(x)
    return x, s, mu


# ---------------------------------------------------------------- psi version (symmetric)
def sym_eq_psi(M, psi, K=K0, B=B0):
    """Symmetric equilibrium with q = x + sum psi_j s_j: solve Lambda * Q(Lambda) = M/4."""
    def alloc(Lam):
        def tot(mu):
            x = max(0.0, A0 + Lam - mu)
            s = 0.0
            for j in range(J):
                d = mu - Lam * psi[j]
                s += max(0.0, math.log(K[j] / d)) if d > 0 else 1e9
            return x + s - B
        lo = max([Lam * p for p in psi] + [0.0]) + 1e-12
        mu = bisect(tot, lo, A0 + Lam + max(K) + 10)
        x = max(0.0, A0 + Lam - mu)
        s = tuple(max(0.0, math.log(K[j] / (mu - Lam * psi[j]))) for j in range(J))
        return x, s, mu
    def h(Lam):
        x, s, mu = alloc(Lam)
        q = x + sum(psi[j] * s[j] for j in range(J))
        return Lam * q - M / 4
    if M == 0:
        return alloc(0.0) + (0.0,)
    Lam = bisect(h, 1e-12, 100.0)
    return alloc(Lam) + (Lam,)


# ---------------------------------------------------------------- long run (expansion cost)
def long_run(K=K0, xi=0.0, mu0=None, B=B0):
    if mu0 is None:
        mu0 = single_firm()[2]
    def demand(mu):
        x = max(0.0, A0 - mu)
        return x + sum(max(0.0, math.log(k / mu)) for k in K)
    if xi == 0:
        mu = mu0
        if demand(mu) < B:
            return single_firm(K=K, B=B)
    elif xi == float('inf'):
        return single_firm(K=K, B=B)
    else:
        mu = bisect(lambda m: m - mu0 - xi * (demand(m) - B), mu0, mu0 + 50)
    x = max(0.0, A0 - mu)
    s = tuple(max(0.0, math.log(k / mu)) for k in K)
    return x, s, mu

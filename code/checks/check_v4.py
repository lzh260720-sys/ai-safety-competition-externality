"""Numbers that v4 adds or restates (2026-12-05). Pure Python 3, uses base.py in this folder.

1. Section 3.1: eq. (7) as a two-term sum, order dependence, welfare interaction.
2. Remark 1: uniform liability multiplier 1 + Lambda^W/mu_W implements the social optimum.
3. Section 3.2: equal cut across interior classes from cooperation to competition.
4. Condition (11) for Figure 7a regime (iv): largest w that satisfies it at floor 2.2, delta = 3.
5. Appendix D.3: convex-expansion example, solved from the parameters stated in v4.
"""
import math
from base import *

ok_all = True


def check(label, got, want, tol):
    global ok_all
    ok = abs(got - want) <= tol
    ok_all &= ok
    print(f"  [{'OK ' if ok else 'BAD'}] {label}: computed {got:.6f}, paper {want}")


K = (30.0, 18.0, 18.0); D = (30.0, 36.0, 36.0); M = 20.0
xW, sW, muW = social_opt(D)
xC, sC, muC = single_firm(K)
xN, sN, muN = sym_eq(M, K)
xND, sND, muND = sym_eq(M, D)
W = lambda x, s: 2 * (F(x) - sum(D[j] * math.exp(-s[j]) for j in range(3)))

print("== 1. Section 3.1, eq. (7) and the two layers ==")
first = math.log(18 / 36 * muW / muC)
race = math.log(muC / muN)
check("eq.(7) first term (cooperation minus optimum), T", first, -0.545, 5e-4)
check("eq.(7) second term (competition minus cooperation), T", race, -0.194, 5e-4)
check("sum equals s_T^N - s_T^W", first + race, sN[1] - sW[1], 1e-9)
check("s_T^N when firms pay the full harm (K = D)", sND[1], 1.421, 5e-4)
check("race share of gap when K = D first", sW[1] - sND[1], 0.243, 5e-4)
check("remaining (partial internalization) share", sND[1] - sN[1], 0.496, 5e-4)
check("welfare cost of competition at benchmark K (C - N)", W(xC, sC) - W(xN, sN), 6.09, 5e-3)
check("welfare cost of race once K = D (W - N(K=D))", W(xW, sW) - W(xND, sND), 1.85, 5e-3)
check("total welfare gap (W - N)", W(xW, sW) - W(xN, sN), 12.01, 5e-3)

print("== 2. Remark 1, uniform multiplier ==")
LamW = M / (4 * xW)
mult = 1 + LamW / muW
check("Lambda^W = M/(4 x^W)", LamW, 4.209, 5e-4)
check("mu_W = F'(x^W)", muW, 6.812, 5e-4)
check("multiplier", mult, 1.62, 5e-3)
xm, sm, _ = sym_eq(M, tuple(mult * d for d in D))
check("equilibrium x under K = mult*D equals x^W", xm, xW, 1e-6)
for j, name in enumerate("UTS"):
    check(f"equilibrium s_{name} under K = mult*D equals s^W", sm[j], sW[j], 1e-6)
# exact pay (K = D) leaves the race: competitive s_T below optimum
check("exact pay K = D: s_T^N(K=D) < s_T^W (gap)", sW[1] - sND[1], 0.243, 5e-4)

print("== 3. Section 3.2, equal cut ==")
for j, name in enumerate("UTS"):
    check(f"s^C - s^N, class {name}", sC[j] - sN[j], 0.194, 5e-4)

print("== 4. Condition (11), Figure 7a regime (iv) ==")
check("delta * floor * min g = 3 * 2.2 * exp(-6)", 3 * 2.2 * math.exp(-6), 0.0164, 5e-5)

print("== 5. Appendix D.3 convex-expansion example (solved from the v4 parameters) ==")
# Parameters as written in v4 Appendix D.3.
a0, a1, Lam, vs = 3.2, 0.8, 1.0, 0.1          # alpha_0, alpha_1, Lambda, spillover varsigma
psiT = -0.3; cB, xi, Bbar = 1.0, 0.6, 7.0
KU = DU = 2.0; nuU = 2.0; KS = DS = 1.6; nuS = 2.3; tauU = tauS = tau = 1.0
nuT, DT, tauV, dV, gam = 3.5, 3.0, 0.65, 1.0, 1.8


def price(B):
    return cB + xi * max(B - Bbar, 0.0)


def solve_given_t(t):
    """Symmetric allocation when third-party safety is t (from the firm FOC or a binding floor)."""
    v = 2 * dV * tauV * (nuT - tau * t) / (gam + 2 * dV * tauV ** 2)  # victim FOC with z = nuT - t - tauV v
    def excess(p):
        x = (a0 + Lam * (1 - vs) - p) / a1
        u = (nuU - p / (KU * tauU)) / tauU
        s = (nuS - p / (KS * tauS)) / tauS
        return price(x + u + t + s) - p
    p = bisect(excess, cB, 10.0)
    x = (a0 + Lam * (1 - vs) - p) / a1
    u = (nuU - p / (KU * tauU)) / tauU
    s = (nuS - p / (KS * tauS)) / tauS
    z = nuT - tau * t - tauV * v
    B = x + u + t + s
    w = 2 * (a0 * x - a1 / 2 * x * x - (cB * B + xi / 2 * max(B - Bbar, 0) ** 2)
             - DU * (nuU - tauU * u) ** 2 / 2 - DT * z * z / 2 - DS * (nuS - tauS * s) ** 2 / 2) - gam / 2 * v * v
    KT = (p - Lam * psiT) / (tau * z)  # liability that supports t through the firm's T first-order condition
    return dict(t=t, p=p, x=x, u=u, s=s, z=z, v=v, w=w, KT=KT)


t0 = bisect(lambda t: solve_given_t(t)["KT"] - 2.4, 0.0, 3.0)
start = solve_given_t(t0)
# optimal liability: golden-section search over t (one-to-one with K_T)
lo, hi = 0.0, 3.49
g = (math.sqrt(5) - 1) / 2
for _ in range(200):
    m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
    if solve_given_t(m1)["w"] > solve_given_t(m2)["w"]:
        hi = m2
    else:
        lo = m1
best = solve_given_t((lo + hi) / 2)
floor = solve_given_t(3.3)
check("optimal K_T", best["KT"], 3.35, 5e-3)
check("welfare gain of optimal liability over K_T = 2.4", best["w"] - start["w"], 0.162, 5e-4)
check("capability at K_T = 2.4", start["x"], 3.135, 5e-4)
check("capability at optimal K_T", best["x"], 3.044, 5e-4)
check("capability % change", 100 * (best["x"] / start["x"] - 1), -2.9, 0.05)
check("capability under hard floor s_T >= 3.3", floor["x"], 2.839, 5e-4)
check("user safety at K_T = 2.4", start["u"], 1.204, 5e-4)
check("user safety under the floor", floor["u"], 1.086, 5e-4)
check("welfare change under the floor", floor["w"] - start["w"], -0.653, 5e-4)

print("ALL OK" if ok_all else "SOME CHECKS FAILED")

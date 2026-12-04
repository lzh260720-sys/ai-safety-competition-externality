# -*- coding: utf-8 -*-
"""数值扩展（附录 A10）：事故暴露随市场份额成比例变化。
利润 pi_i = F(x_i) + sigma_i*[M - 2*sum_j K_ij n_j exp(-alpha s_ij)] - 处罚，sigma_i = x_i/(x_1+x_2)。
只做数值例，不作一般定理。"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

A_=8.0; B_=1.0

def inner(R, Keff, m=None, w=None):
    """把资源 R 在三类安全间分配，最小化 sum Keff_j exp(-s_j) + sum w_j (m_j - s_j)_+ 。"""
    m = np.zeros(3) if m is None else np.asarray(m, float)
    w = np.zeros(3) if w is None else np.asarray(w, float)
    Keff = np.asarray(Keff, float)
    def s_of(mu):
        s = np.zeros(3)
        for j in range(3):
            thr = Keff[j] * np.exp(-m[j])
            if mu < thr: s[j] = np.log(Keff[j] / mu)
            elif mu <= thr + w[j]: s[j] = m[j]
            else: s[j] = max(0.0, np.log(Keff[j] / (mu - w[j])))
        return s
    if R <= 0: return np.zeros(3)
    f = lambda mu: s_of(mu).sum() - R
    hi = float((Keff + w).max()) + 1.0
    lo = 1e-300
    if f(hi) >= 0: return s_of(hi)
    # 乘子平台（全部贴住下限）时取满足预算的最小 mu
    mu = brentq(f, 1e-12, hi, xtol=1e-15, rtol=1e-14, maxiter=600) if f(1e-12) > 0 else 1e-12
    s = s_of(mu)
    if abs(s.sum() - R) > 1e-9:          # 平台情形：余量按边际收益最高者追加
        s = s * (R / s.sum()) if s.sum() > 0 else np.full(3, R / 3)
    return s

def payoff(x, xl, K, B, M, m=None, w=None):
    sig = x / (x + xl)
    s = inner(B - x, 2 * sig * np.asarray(K, float), m, w)
    pen = 0.0 if w is None else float((np.asarray(w) * np.maximum(0, np.asarray(m) - s)).sum())
    return A_ * x - B_ * x * x / 2 + sig * (M - 2 * float((np.asarray(K) * np.exp(-s)).sum())) - pen, s

def best_response(xl, K, B, M, m=None, w=None):
    grid = np.linspace(1e-3, B - 1e-4, 90)
    vals = [payoff(x, xl, K, B, M, m, w)[0] for x in grid]
    k = int(np.argmax(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    r = minimize_scalar(lambda x: -payoff(x, xl, K, B, M, m, w)[0], bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-12))
    x = r.x
    return x, payoff(x, xl, K, B, M, m, w)[1]

def nash(K1, K2, M, B1=6.0, B2=6.0, m1=None, w1=None, m2=None, w2=None, x0=(2.0, 2.0)):
    def phi(x1):
        x2, _ = best_response(x1, K2, B2, M, m2, w2)
        n1, _ = best_response(x2, K1, B1, M, m1, w1)
        return n1 - x1
    lo, hi = 0.02, B1 - 0.02
    xs = np.linspace(lo, hi, 25); ph = [phi(x) for x in xs]
    roots = []
    for k in range(len(xs) - 1):
        if ph[k] == 0 or ph[k] * ph[k + 1] < 0:
            roots.append(brentq(phi, xs[k], xs[k + 1], xtol=1e-11, rtol=1e-12, maxiter=200))
    x1 = roots[0]
    x2, s2 = best_response(x1, K2, B2, M, m2, w2); x1b, s1 = best_response(x2, K1, B1, M, m1, w1)
    sig = x1 / (x1 + x2)
    e1, e2 = np.exp(-s1), np.exp(-s2)
    H = 2 * sig * e1 + 2 * (1 - sig) * e2
    L1 = 2 * float((np.asarray(K1) * e1).sum()); L2 = 2 * float((np.asarray(K2) * e2).sum())
    return dict(x1=x1, x2=x2, s1=s1, s2=s2, share1=sig, H=H, e1=e1, e2=e2, net_rent=(M - L1, M - L2),
                resid=abs(x1b - x1), it=len(roots))

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    K0 = np.array([30, 18, 18.0])
    def KT(k): return np.array([30, k, 18.0])
    for M in (40.0, 60.0):
        print("==== M =", M)
        for name, K1, K2 in [("都不管", K0, K0), ("只管1", KT(36), K0), ("都管", KT(36), KT(36))]:
            r = nash(K1, K2, M)
            print(name, "x", round(r["x1"], 4), round(r["x2"], 4), "s1", r["s1"], "s2", r["s2"], "份额1", round(r["share1"], 4),
                  "T事件", round(r["H"][1], 4), "净租金", np.round(r["net_rent"], 2), "resid", r["resid"], r["it"])
        print("-- 对手对第三方几乎不负责 K2=(30,2,2)；对企业1的 T 下限逐步提高（强执行 w=200）")
        K2 = np.array([30, 2.0, 2.0])
        for m1 in [0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
            r = nash(K0, K2, M, m1=(0, m1, 0), w1=(0, 200.0, 0))
            print(" m1", m1, "x", round(r["x1"], 3), round(r["x2"], 3), "s1", r["s1"], "s2", r["s2"], "份额1", round(r["share1"], 4),
                  "T事件", round(r["H"][1], 4), "净租金", np.round(r["net_rent"], 1), "resid", round(r["resid"], 10))

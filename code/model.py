# -*- coding: utf-8 -*-
"""第三篇（博弈版）数值引擎。
记号与正文一致：x 能力投入；s=(sU,sT,sS) 三类安全；B 资源上限；
F(x)=a x-b x^2/2；h_j(s)=n_j exp(-alpha s)；K 私人损失；D 社会损害；
eta 安全的市场奖励系数；m 安全下限；w 预期处罚率；M 被争夺的市场租金。
"""
import numpy as np
from scipy.optimize import brentq, minimize

J = ("U", "T", "S")

class Firm:
    def __init__(self, a=8.0, b=1.0, B=6.0, K=(30.0, 18.0, 18.0), n=(1.0, 1.0, 1.0),
                 alpha=1.0, eta=(0.0, 0.0, 0.0), m=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0)):
        self.a, self.b, self.B, self.alpha = float(a), float(b), float(B), float(alpha)
        self.K = np.array(K, float); self.n = np.array(n, float)
        self.eta = np.array(eta, float); self.m = np.array(m, float); self.w = np.array(w, float)

    def copy(self, **kw):
        d = dict(a=self.a, b=self.b, B=self.B, K=self.K.copy(), n=self.n.copy(), alpha=self.alpha,
                 eta=self.eta.copy(), m=self.m.copy(), w=self.w.copy())
        d.update(kw); return Firm(**d)

    # ---- 给定影子价格 mu 与边际份额回报 theta 的截断选择（附录式 A2、A6）----
    def _alloc_mu(self, mu, th):
        x = max(0.0, (self.a + th - mu) / self.b)
        A = self.alpha * self.K * self.n
        s = np.zeros(3)
        for j in range(3):
            t = mu - th * self.eta[j]
            if t <= 0:
                s[j] = 1e6; continue
            thr = A[j] * np.exp(-self.alpha * self.m[j])
            if t < thr:
                s[j] = np.log(A[j] / t) / self.alpha            # 高于下限
            elif t <= thr + self.w[j]:
                s[j] = self.m[j]                                 # 贴住下限
            else:
                s[j] = max(0.0, np.log(A[j] / (t - self.w[j])) / self.alpha)  # 低于下限
        return x, s

    def Y(self, th):
        """线性回报问题 max Pi(y)+theta*q(y) 的唯一解：返回 (mu, x, s)。"""
        lo = max(0.0, float(np.max(th * self.eta))) + 1e-12
        hi = self.a + th + float(np.max(self.alpha * self.K * self.n + self.w + th * self.eta)) + 10.0
        f = lambda mu: (lambda x, s: x + s.sum() - self.B)(*self._alloc_mu(mu, th))
        mu = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500)
        x, s = self._alloc_mu(mu, th)
        return mu, x, s

    def quality(self, x, s):
        return x + float((self.eta * s).sum())

    def Q(self, th):
        _, x, s = self.Y(th)
        return self.quality(x, s)

    # ---- 不含市场份额的利润、事件数、福利 ----
    def events(self, s):
        return self.n * np.exp(-self.alpha * np.asarray(s, float))

    def Pi(self, x, s):
        s = np.asarray(s, float)
        return (self.a * x - self.b * x * x / 2 - float((self.K * self.events(s)).sum())
                - float((self.w * np.maximum(0.0, self.m - s)).sum()))

    def welfare(self, x, s, D, a_v=None):
        a_v = self.a if a_v is None else a_v
        return a_v * x - self.b * x * x / 2 - float((np.asarray(D, float) * self.events(s)).sum())


def social(firm, D, a_v=None):
    """社会最优：用 (a_v, D) 代替 (a, K)，无份额回报、无处罚。"""
    f = firm.copy(K=D, a=(firm.a if a_v is None else a_v), eta=(0, 0, 0), m=(0, 0, 0), w=(0, 0, 0))
    return f.Y(0.0)


def sym_eq(firm, M, nfirms=2):
    """对称均衡：theta*Q(theta)=M(n-1)/n^2。"""
    c = M * (nfirms - 1) / nfirms ** 2
    if c == 0:
        mu, x, s = firm.Y(0.0); return 0.0, mu, x, s
    g = lambda th: th * firm.Q(th) - c
    hi = 1.0
    while g(hi) < 0: hi *= 2
    th = brentq(g, 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=500)
    mu, x, s = firm.Y(th)
    return th, mu, x, s


def _share(firm, Qtot, M):
    G = lambda sg: sg * Qtot - firm.Q(M * (1 - sg) / Qtot)
    if G(1.0) <= 0: return 1.0
    if G(0.0) >= 0: return 0.0
    return brentq(G, 0.0, 1.0, xtol=1e-15, rtol=1e-15, maxiter=500)


def nash(firms, M):
    """一般（可不对称、可多家）按比例份额博弈的唯一均衡：份额函数法（附录 A5）。"""
    q0 = [f.Q(0.0) for f in firms]
    Qlo = max(q0) * (1 + 1e-13)
    Qhi = sum(f.B * max(1.0, float(f.eta.max())) for f in firms) + 1.0
    H = lambda Q: sum(_share(f, Q, M) for f in firms) - 1.0
    Qs = brentq(H, Qlo, Qhi, xtol=1e-14, rtol=1e-14, maxiter=500)
    out = []
    for f in firms:
        sg = _share(f, Qs, M); th = M * (1 - sg) / Qs
        mu, x, s = f.Y(th)
        out.append(dict(theta=th, mu=mu, x=x, s=s, q=f.quality(x, s), share=sg))
    return out


def profit(firms, alloc, M, i):
    q = [f.quality(a["x"], a["s"]) for f, a in zip(firms, alloc)]
    Qt = sum(q)
    sh = q[i] / Qt if Qt > 0 else 1.0 / len(firms)
    return firms[i].Pi(alloc[i]["x"], alloc[i]["s"]) + M * sh


def best_response_direct(firm, q_rival, M, starts=None):
    """独立核对：直接对含份额项的真实利润做数值最优化（不使用 theta 的等价刻画）。"""
    def obj(y):
        s = np.maximum(y, 0.0); x = firm.B - s.sum()
        if x < 0: return 1e9 + 1e6 * (-x)
        q = firm.quality(x, s)
        sh = q / (q + q_rival) if q + q_rival > 0 else 0.5
        return -(firm.Pi(x, s) + M * sh)
    best = None
    starts = starts or [[1.4, 0.9, 0.9], [1.6, 1.5, 1.0], [1.2, 1.2, 1.2], [1.0, 2.0, 2.0], [0.5, 0.5, 0.5]]
    for st in starts:
        r = minimize(obj, np.array(st, float), method="Nelder-Mead",
                     options=dict(xatol=1e-11, fatol=1e-14, maxiter=60000, maxfev=60000))
        if best is None or r.fun < best.fun: best = r
    s = np.maximum(best.x, 0.0)
    return firm.B - s.sum(), s

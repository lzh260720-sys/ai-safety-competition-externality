# -*- coding: utf-8 -*-
"""Data for Figures 2-7 and appendix Figures C1, C2, J1 and J2 (Figure 1 is a diagram without data) of "How Competition Crowds Out AI Safety for Non-Customers and Society".

Run:  python fig_data.py
Writes one CSV per figure panel into data/ and prints every check value.
The script stops with an error if any computed value differs from the number printed in the paper.

Sources
  * Figures 2, 3, 4, 7, C1, C2: computed with the base-model code in code/ (model.py, exposure.py, unchanged
    copies of the 2026-11-14 game-version code). Notation in that code differs from the paper:
        code      paper
        theta     Lambda (marginal share return, Lambda*)
        eta       psi    (buyer reward weight on a safety class)
        m         floor  (underline s)
        w         w      (expected shortfall penalty)
        a, b      alpha_0, alpha_1
        n         nu     (baseline exposure)
        K, D, B, M unchanged
  * Figures 5, 6, J1, J2: values copied from Tables G1, G2, G3, G5, G6, J2A, J4 of the online appendix (full model; the
    full-model solver is not part of this package).
"""
import csv, os, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))
import model as md          # noqa: E402
import exposure as ex       # noqa: E402

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def check(name, got, want, tol=5e-4):
    ok = abs(float(got) - float(want)) <= tol
    say(f"  [{'OK ' if ok else 'BAD'}] {name}: computed {float(got):.6f}, paper {want}")
    if not ok:
        raise SystemExit(f"Check failed: {name}")


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([(f"{v:.6f}" if isinstance(v, (float, np.floating)) else v) for v in r])
    say(f"wrote data/{name} ({len(rows)} rows)")


f0 = md.Firm()                      # alpha_0=8, alpha_1=alpha=nu=1, B=6, K=(30,18,18)
D = np.array([30.0, 36.0, 36.0])
M0 = 20.0

# ---------------------------------------------------------------- Figure 2
say("Figure 2 (Section 3.1)")
_, muC, xC, sC = md.sym_eq(f0, 0.0)
muW, xW, sW = md.social(f0, D)
thN, muN, xN, sN = md.sym_eq(f0, M0)
check("cooperation x", xC, 2.128); check("cooperation s_U", sC[0], 1.631); check("cooperation s_T", sC[1], 1.120)
check("social optimum s_T", sW[1], 1.665); check("social optimum x", xW, 1.188)
check("M=20 Lambda*", thN, 1.844); check("M=20 x", xN, 2.712)
check("M=20 s_U", sN[0], 1.437); check("M=20 s_T", sN[1], 0.926)
Ms = np.linspace(0, 40, 81)
rows = []
for M in Ms:
    th, mu, x, s = md.sym_eq(f0, M)
    rows.append([M, th, x, s[0], s[1], s[2]])
write("fig2a_allocation_vs_M.csv", ["M", "Lambda", "x", "s_U", "s_T", "s_S"], rows)
say(f"  reference line: socially optimal s_T = {sW[1]:.6f}")
l1, l2 = sW[1] - sC[1], sC[1] - sN[1]
check("layer 1 (partial internalization)", l1, 0.545); check("layer 2 (competition)", l2, 0.194)
check("total gap", l1 + l2, 0.739)
write("fig2b_three_levels.csv", ["case", "s_T"],
      [["Social optimum", sW[1]], ["Cooperation (M = 0)", sC[1]], ["Competition (M = 20)", sN[1]]])

# ---------------------------------------------------------------- Figure 3
say("Figure 3 (Sections 3.2-3.3)")
K = np.array([30.0, 18.0, 18.0])


def water(bs):
    """Proposition C: minimize sum K_j exp(-s_j) s.t. sum s_j = bs, s_j >= 0."""
    if bs <= 0:
        return np.zeros(3)
    mu = brentq(lambda m: np.maximum(np.log(K / m), 0).sum() - bs, 1e-12, K.max() - 1e-12, xtol=1e-15)
    return np.maximum(np.log(K / mu), 0)


thr = np.log(30 / 18)
check("Proposition C threshold log(30/18)", thr, 0.510826, 1e-6)
s05, s08 = water(0.5), water(0.8)
check("B_safe=0.5 s_U", s05[0], 0.5, 1e-6); check("B_safe=0.5 s_T", s05[1], 0.0, 1e-9)
check("B_safe=0.8 s_U", s08[0], 0.607217, 1e-6); check("B_safe=0.8 s_T", s08[1], 0.096391, 1e-6)
bgrid = np.unique(np.concatenate([np.linspace(0, 3, 301), [thr]]))
write("fig3a_safety_budget.csv", ["B_safe", "s_U", "s_T", "s_S"], [[b, *water(b)] for b in bgrid])
say(f"  reference line: B_safe = log(30/18) = {thr:.6f}")
ps = np.linspace(0, 1.5, 76)
sT_psi = [md.sym_eq(f0.copy(eta=(0, p, 0)), M0)[3][1] for p in ps]
write("fig3b_psiT.csv", ["psi_T", "s_T_competition"], [[p, v] for p, v in zip(ps, sT_psi)])
cross = brentq(lambda p: md.sym_eq(f0.copy(eta=(0, p, 0)), M0)[3][1] - sC[1], 0, 1.5)
check("crossing psi_T", cross, 0.763)
check("s_T at psi_T=1", md.sym_eq(f0.copy(eta=(0, 1.0, 0)), M0)[3][1], 1.171)
say(f"  reference line: cooperative s_T = {sC[1]:.6f}; crossing point psi_T = {cross:.6f}")

# ---------------------------------------------------------------- Figure 4
say("Figure 4 (Section 3.4; values must equal Table C3)")
tableC3 = {2: ((0.926, 28.53), (0.926, 28.53), (0.926, 28.53)),
           3: ((0.943, 42.06), (0.653, 56.23), (0.593, 39.80)),
           4: ((0.966, 54.83), (0.505, 86.95), (0.366, 49.94)),
           6: ((1.000, 79.50), (0.327, 155.68), (0.046, 68.74)),
           8: ((1.022, 103.66), (0.222, 230.75), (0.000, 72.00))}
rows = []
for n in (2, 3, 4, 6, 8):
    a = md.sym_eq(md.Firm(), M0, nfirms=n)[3][1]                                   # per-firm budget 6
    b = md.sym_eq(md.Firm(B=12.0 / n), M0, nfirms=n)[3][1]                          # industry budget 12
    c = md.sym_eq(md.Firm(K=(30.0, 18.0 * 2 / n, 18.0)), M0, nfirms=n)[3][1]        # industry T exposure fixed
    ha, hb, hc = n * 36 * np.exp(-a), n * 36 * np.exp(-b), 72 * np.exp(-c)
    for k, (s, h) in enumerate(((a, ha), (b, hb), (c, hc))):
        check(f"n={n} case {k + 1} s_T", s, tableC3[n][k][0]); check(f"n={n} case {k + 1} harm", h, tableC3[n][k][1], 5e-3)
    rows.append([n, a, ha, b, hb, c, hc])
write("fig4_nfirms.csv", ["n", "sT_per_firm_budget_6", "harm_per_firm_budget_6", "sT_industry_budget_12",
                          "harm_industry_budget_12", "sT_fixed_T_exposure", "harm_fixed_T_exposure"], rows)
say("  reference line in panel (a): two-firm cooperative s_T = 1.120")

# ---------------------------------------------------------------- Figure 5 (from Tables G6, G5)
say("Figure 5 (Section 3.5; copied from Tables G6 and G5)")
# Table G6 'Difference' column; losses are magnitudes, so a fall in a loss is a positive welfare contribution.
g6 = [("Capability benefit", -13.293), ("Public loss", 7.594), ("Non-customer physical harm", 4.022),
      ("User loss", 3.977), ("Release fees", 0.500), ("Victim adaptation cost", 0.428),
      ("Common self-defense cost", 0.384), ("Insurance loading cost", 0.093), ("Financial distress cost", 0.011),
      ("Resource expansion cost", 0.000)]
write("fig5a_decomposition.csv", ["component", "contribution_to_welfare"], g6 + [("Net change in welfare", 3.715)])
say(f"  components sum to {sum(v for _, v in g6):.3f}; Table G6 net is +3.715 (rounding). Plot the net bar as +3.715.")
write("fig5b_speed_gain.csv", ["channel", "burden", "gain_min", "gain_max", "label"],
      [["No catastrophe", "Half of public loss (baseline)", 3.684, 3.762, "+3.684 to +3.762"],
       ["No catastrophe", "Full public loss", 0.388, 0.388, "+0.388"],
       ["Catastrophe on", "Half of public loss (baseline)", 4.113, 4.113, "+4.113"],
       ["Catastrophe on", "Full public loss", 1.137, 1.163, "+1.137 to +1.163"]])

# ---------------------------------------------------------------- Figure 6 (from Tables G1, G3, G2)
say("Figure 6 (Sections 4.1-4.2; copied from Tables G1, G3, G2)")
g1 = {(6, 1.0): "LLL/LLL/LLL", (6, 0.75): "HLL/LLL/LLL", (6, 0.5): "HHH/HHH/HHH",
      (18, 1.0): "MMM/MMM/MMM", (18, 0.75): "HHH/HHH/HHH", (18, 0.5): "HHH/HHH/HHH",
      (72, 1.0): "HHH/HHH/HHH", (72, 0.75): "HHH/HHH/HHH", (72, 0.5): "HHH/HHH/HHH"}
rows = []
for (phi, theta), code in g1.items():
    for ia, a in enumerate((1.0, 1.5, 2.0)):
        for ik, kap in enumerate(("1/3", "2/3", "1")):
            rows.append([phi, theta, a, kap, code.split("/")[ia][ik]])
write("fig6a_liability_tiers.csv", ["phi", "theta", "a", "kappa", "tier"], rows)
assets = ["9", "18", "27", "36", "54", "inf"]
unpaid = {1.0: [-3.566, -3.213, -2.785, -1.983, -0.001, -0.001],
          1.5: [-3.567, -3.209, -2.781, -1.979, 0.031, 0.031],
          2.0: [-3.567, -3.209, -2.781, -1.979, 0.031, 0.031]}
write("fig6b_insurance_unpaid.csv", ["a", "executable_assets", "delta_unpaid_A"],
      [[a, assets[i], v] for a, vals in unpaid.items() for i, v in enumerate(vals)])
say("  note: a = 1.5 and a = 2.0 coincide in Table G3; use distinct markers so both remain visible")
write("fig6c_negligence.csv", ["care_standard", "refusal_counts_as_negligence", "delta_physical_harm"],
      [[0.150, "No", 9.434], [0.150, "Yes", 9.317], [0.300, "No", 9.434], [0.300, "Yes", 6.163],
       [0.675, "No", 7.686], [0.675, "Yes", 0.981]])

# ---------------------------------------------------------------- Figure 7
say("Figure 7 (Section 4.3)")


def W(fs, al):
    return sum(fi.welfare(a["x"], a["s"], D) for fi, a in zip(fs, al))


W0 = W([f0, f0], md.nash([f0, f0], M0))


def reg(m, w, nominal=False, cover=(1, 1)):
    fs = []
    for c in cover:
        if c:
            Kc = f0.K.copy()
            if nominal:
                Kc[1] = Kc[2] = 18 - 3 * m
            fs.append(f0.copy(K=Kc, m=(0, m, m), w=(0, w, w)))
        else:
            fs.append(f0)
    if cover == (1, 1):
        t = md.sym_eq(fs[0], M0)
        al = [dict(x=t[2], s=t[3], theta=t[0])] * 2
    else:
        al = md.nash(fs, M0)
    return fs, al


specs = [("both_strong", (20, False, (1, 1))), ("firm1_only_strong", (20, False, (1, 0))),
         ("both_weak", (1, False, (1, 1))), ("weak_nominal", (1, True, (1, 1)))]
floors = np.linspace(0, 2.2, 111)
rows = [[m] + [W(*reg(m, *sp)) - W0 for _, sp in specs] for m in floors]
write("fig7a_regimes.csv", ["floor"] + [k for k, _ in specs], rows)
pk = lambda cover: minimize_scalar(lambda m: -(W(*reg(m, 20, False, cover)) - W0), bounds=(0.95, 2.2),
                                   method="bounded", options=dict(xatol=1e-9))
p2, p1 = pk((1, 1)), pk((1, 0))
check("both covered, strong: peak", -p2.fun, 10.96, 5e-3); check("  at floor", p2.x, 1.62, 5e-3)
check("firm 1 only, strong: peak", -p1.fun, 5.75, 5e-3); check("  at floor", p1.x, 1.68, 5e-3)
check("both covered, weak: plateau", W(*reg(2.0, 1)) - W0, 3.27, 5e-3)
check("both covered, weak: s_T on plateau", reg(2.0, 1)[1][0]["s"][1], 1.030)
check("weak + nominal at floor 2.2", W(*reg(2.2, 1, True)) - W0, -8.84, 5e-3)
check("both covered, strong at floor 2.2", W(*reg(2.2, 20)) - W0, 4.55, 5e-3)
K0, K2w = np.array([30.0, 18.0, 18.0]), np.array([30.0, 2.0, 2.0])
fl = np.linspace(0, 3.9, 79)
res = [ex.nash(K0, K2w, 60.0, m1=(0, m, 0), w1=(0, 200.0, 0)) for m in fl]
HT = np.array([r["H"][1] for r in res]); sh = np.array([r["share1"] for r in res])
write("fig7b_leakage.csv", ["floor_firm1_T", "industry_T_incidents", "firm1_share"],
      [[m, h, s] for m, h, s in zip(fl, HT, sh)])
tableC4 = {0.0: (1.531, 40.8), 1.0: (1.491, 40.3), 1.5: (1.407, 38.2), 2.0: (1.382, 35.7),
           2.5: (1.395, 33.0), 3.0: (1.433, 29.8), 3.5: (1.490, 26.3), 3.9: (1.547, 23.1)}
for m, (h, s) in tableC4.items():
    k = int(np.argmin(np.abs(fl - m)))
    check(f"floor {m}: H_T", HT[k], h); check(f"floor {m}: firm 1 share %", 100 * sh[k], s, 0.05)
k = int(np.argmin(HT))
check("minimum H_T", HT[k], 1.382); say(f"  minimum at floor {fl[k]:.2f} (paper: near 2.05)")
say(f"  reference line in panel (b): H_T without a floor = {HT[0]:.6f}")

# ---------------------------------------------------------------- Figure C1 (Appendix C.2, Table C1)
say("Figure C1 (Appendix C.2; endpoints must equal Table C1)")


def longrun(Kv, xi):
    fk = f0.copy(K=Kv)
    if xi is None:                                   # fixed short-run budget
        _, x, s = fk.Y(0.0)
        return x, s
    if xi == 0:
        mu = muC
    else:
        R = lambda mu: (lambda x, s: x + s.sum())(*fk._alloc_mu(mu, 0.0))
        mu = brentq(lambda m: R(m) - 6 - (m - muC) / xi, muC - 1e-9, 60)
    return fk._alloc_mu(mu, 0.0)


kts = np.linspace(18, 36, 73)
regimes = [("fixed_budget", None), ("xi_2", 2.0), ("xi_0.5", 0.5), ("xi_0", 0.0)]
tC1 = {"fixed_budget": (1.664, 1.737, 1.044, 6.000), "xi_2": (1.781, 1.756, 1.063, 6.174),
       "xi_0.5": (1.931, 1.780, 1.087, 6.396), "xi_0": (2.128, 1.813, 1.120, 6.693)}
rows = []
for kt in kts:
    row = [kt]
    for name, xi in regimes:
        x, s = longrun(np.array([30.0, kt, 18.0]), xi)
        row += [x, s[1], s[2], x + s.sum()]
    rows.append(row)
for name, xi in regimes:
    x, s = longrun(np.array([30.0, 36.0, 18.0]), xi)
    for lab, got, want in zip(("x", "s_T", "s_S", "B"), (x, s[1], s[2], x + s.sum()), tC1[name]):
        check(f"K_T=36 {name} {lab}", got, want)
hdr = ["K_T"] + [f"{n}_{v}" for n, _ in regimes for v in ("x", "s_T", "s_S", "B")]
write("figC1_resource_regimes.csv", hdr, rows)
say(f"  baseline at K_T=18: x = {xC:.6f}, s_S = {sC[2]:.6f} (panels show changes from these)")

# ---------------------------------------------------------------- Figure C2 (Appendix C.4, Table C2 panel A)
say("Figure C2 (Appendix C.4; endpoints must equal Table C2, panel A)")


def KTf(firm, k):
    Kv = firm.K.copy(); Kv[1] = k
    return firm.copy(K=Kv)


ks = np.linspace(18, 36, 37)
rows = []
for k in ks:
    one = md.nash([KTf(f0, k), f0], M0)
    both = md.sym_eq(KTf(f0, k), M0)
    ev_one = float(sum(np.exp(-a["s"][1]) for a in one)); ev_both = 2 * float(np.exp(-both[3][1]))
    rows.append([k, ev_one, ev_both, one[0]["share"], 0.5, one[1]["s"][1], both[3][1]])
write("figC2_unilateral.csv", ["K_T", "incidents_only_firm1", "incidents_both", "share1_only_firm1", "share1_both",
                               "firm2_sT_only_firm1", "firm2_sT_both"], rows)
last = rows[-1]
check("only firm 1: industry T incidents", last[1], 0.614); check("both: industry T incidents", last[2], 0.436)
check("only firm 1: firm 1 share %", 100 * last[3], 46.0, 0.05)
check("only firm 1: firm 2 s_T", last[5], 0.927); check("both: firm 2 s_T", last[6], 1.522)
check("K_T=18 incidents", rows[0][1], 0.792)

# ---------------------------------------------------------------- Figure J2 (Appendix J.5, Table J4)
say("Figure J2 (Appendix J.5; copied from Table J4)")
ratios = ["2.0", "4.0", "6.0", "7.6", "8.0", "10.0"]
j4 = {"0.25": [8, 8, 6, 6, 6, 6], "0.50": [8, 8, 8, 8, 6, 6], "1.00": [8, 8, 8, 8, 8, 8]}
write("figJ2_two_country.csv", ["startup_to_conglomerate", "country_A_to_B_resource_ratio", "firms_with_positive_sT"],
      [[r_, ratios[i], v] for r_, vals in j4.items() for i, v in enumerate(vals)])

# ---------------------------------------------------------------- Figure J1 (Appendix J.2, Table J2A)
say("Figure J1 (Appendix J.2; copied from Table J2A, accounting A)")
# (ceiling, policy, W_-) breakpoints. kappa = 1/3 holds for a = 1.0, 1.5, 2.0; kappa = 2/3 and 1 coincide for every a.
harm = {"kappa_1/3": [(4.736, "UC-H0", -14.813), (5.148, "UC-M0", -14.278), (5.637, "UC-L0", -13.872),
                      (9.044, "UC-L1", -5.135), (10.201, "UC-L2", -4.884)],
        "kappa_2/3_or_1": [(4.736, "UC-H0", -14.813), (5.148, "UC-M0", -14.278), (5.637, "UC-L0", -13.872),
                           (7.735, "UC-H1", -8.173), (8.347, "UC-M1", -6.586), (9.044, "UC-L1", -5.135),
                           (10.201, "UC-L2", -4.884)]}
unpaid = {"kappa_1/3": [(2.332, "UC-H0", -14.813), (3.183, "UC-M0", -14.278), (4.277, "UC-L0", -13.872),
                        (5.775, "OT-H0", -11.381), (6.889, "UC-L1", -5.135), (7.749, "UC-L2", -4.884)],
          "kappa_2/3_or_1": [(2.332, "UC-H0", -14.813), (3.183, "UC-M0", -14.278), (3.838, "UC-H1", -8.173),
                             (5.192, "UC-M1", -6.586), (6.889, "UC-L1", -5.135), (7.749, "UC-L2", -4.884)]}
rows = []
for measure, dct in (("physical_harm", harm), ("unpaid_loss", unpaid)):
    for case, pts in dct.items():
        for c, pol, w in pts:
            rows.append([measure, case, c, pol, w])
write("figJ1_frontier.csv", ["ceiling_measure", "case", "ceiling", "policy", "worst_equilibrium_welfare"], rows)
say("  each row is a breakpoint: for any ceiling at or above it (up to the next breakpoint) the listed policy is optimal")

with open(os.path.join(OUT, "check_values.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG) + "\nALL CHECKS PASSED\n")
print("ALL CHECKS PASSED")

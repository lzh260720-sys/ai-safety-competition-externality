# How Competition Crowds Out AI Safety for Non-Customers and Society

Replication code, figure data, numerical checks, and the online appendix for the working paper

> Zihong Liu, *How Competition Crowds Out AI Safety for Non-Customers and Society*, School of Economics, Nanjing University of Posts and Telecommunications, working paper, December 2026.

**Main text (PDF):** [`paper/paper3_v4.pdf`](paper/paper3_v4.pdf)

**Preprint (SSRN):** <https://ssrn.com/abstract=7786599>

**All numerical values in the paper and in this repository are illustrative.** The parameters are chosen to show the mechanisms of the model; they are not estimates of any real firm, product, or market.

Table, figure, and section labels in this repository follow the December 2026 version of the paper (main text: Tables 1, 2, C1 to C4 and D1, Figures 1 to 7, C1 and C2; online appendix: Tables F1, F2, G1 to G9, J1 to J4, Figures J1 and J2).

## Contents

| Path | What it is |
|---|---|
| `paper/paper3_v4.pdf` | Main text of the paper, December 2026 version (44 pages; Appendices A to E) |
| `online_appendix/paper3_online_appendix_v4.pdf` | Online appendix (Appendices F to J): full model specification and solution, additional full-model results (Tables G1 to G9), solution methods and verification checks, replication scope, further extensions (Tables J1 to J4, Figures J1 and J2) |
| `online_appendix/paper3_online_appendix_v4.tex`, `online_appendix/figures/` | LaTeX source of the online appendix and the two figures it includes |
| `fig_data.py` | Recomputes every model-based number in Figures 2 to 7, C1, C2, J1 and J2, writes the CSV files in `data/`, and checks each value against the number printed in the paper |
| `code/model.py` | Base model: symmetric equilibrium, Nash best responses, social optimum |
| `code/exposure.py` | Exposure-based extension used for the share-leakage result (Figure 7b, Table C4) |
| `code/checks/check_v4.py` | Checks the numbers added or restated in the December 2026 version: the two-term decomposition in eq. (7) (Section 3.1), Remark 1 (uniform liability multiplier), the equal cut across classes (Section 3.2), condition (11) for Figure 7a, and the Appendix D.3 convex-cost example (section 5 of the script) |
| `code/checks/base.py` | Pure-Python base model used by `check_v4.py` |
| `code/checks/check_v4_output.txt` | Output of `check_v4.py` (30 checks, all OK) |
| `code/checks/Codex_第三篇竞赛对照_1204.py` | 2 x 2 decomposition of the +0.388 full-burden speed-control gain (Table G5, Section 3.5): switches the share race and a charge for unpaid third-party loss on and off. Needs the full-model solver, which is not in this repository (see Scope) |
| `data/*.csv` | Data behind each figure (file names follow the paper's figure numbers) |
| `data/check_values.txt` | Each computed value next to the value printed in the paper |

## How to reproduce

Requirements: Python 3 with `numpy` and `scipy` (`check_v4.py` needs only the standard library). On Windows use `python`, not `python3`.

```
pip install numpy scipy
python fig_data.py
```

It takes about one minute. The last line of output must read `ALL CHECKS PASSED`. The script overwrites the files in `data/`, so after a successful run `git diff` should show no changes to the CSV files.

```
cd code/checks
python check_v4.py
```

Every line must read `[OK ]` and the last line must read `ALL OK`. Run it from `code/checks` (or with that folder on the path) so that `from base import *` resolves.

The decomposition script `Codex_第三篇竞赛对照_1204.py` runs only against the author's local full-model bundle: `python -B -X utf8 Codex_第三篇竞赛对照_1204.py --root <project folder>`. It is included so the procedure behind the four-case result reported in Appendix G.5 can be read; it cannot be run from this repository alone.

## Scope

* Figures 2, 3, 4, 7, C1 and C2 are computed from `code/`.
* Figures 5 and 6 and the online-appendix Figures J1 and J2 come from the full model described in the online appendix (two firms, nine extensions). The full-model solver is not included here; those figure files copy the values from the online-appendix tables (Tables G1, G2, G3, G5, G6, J2A and J4). Appendix I of the online appendix describes the replication scope.
* Figure 1 is a diagram and has no data file.

## Notation in the code

The code in `code/` predates the paper's notation.

| Code | Paper |
|---|---|
| `theta` | Λ (marginal share return; Λ* in equilibrium) |
| `eta` | ψ (buyer reward weight on a safety class) |
| `m` | floor s̲ |
| `w` | expected shortfall penalty w |
| `a`, `b` | α₀, α₁ |
| `n` (inside `Firm`) | ν (baseline exposure) |
| `K`, `D`, `B`, `M` | unchanged |

Rounding notes: in Figure 2(b) the two layers are 0.5446 and 0.1945 (printed as 0.545 and 0.194, total 0.739); in the full-model welfare decomposition (Table G6) the components sum to 3.716 because of rounding, while the printed net change is +3.715.

## How to cite

Please cite the SSRN preprint:

> Liu, Zihong. 2026. "How Competition Crowds Out AI Safety for Non-Customers and Society." Working paper, SSRN. https://ssrn.com/abstract=7786599

```bibtex
@techreport{liu2026competition,
  author      = {Liu, Zihong},
  title       = {How Competition Crowds Out AI Safety for Non-Customers and Society},
  institution = {School of Economics, Nanjing University of Posts and Telecommunications},
  type        = {Working Paper},
  year        = {2026},
  month       = dec,
  note        = {SSRN preprint},
  url         = {https://ssrn.com/abstract=7786599}
}
```

## Use of AI tools

The author used AI assistants (Claude, GPT, Gemini and Codex) for coding, numerical cross-checks, drafting and editing. The model, results, and all claims in the paper are the author's responsibility, and every number in the figures is checked by `fig_data.py` against the paper.

## 中文说明

本仓库是论文《How Competition Crowds Out AI Safety for Non-Customers and Society》（刘籽宏，2026 年 12 月）的复现代码、作图数据、数值核对脚本和在线附录。文中所有数值都是示意性的，不是对真实企业或市场的估计。

* 预印本（SSRN）：<https://ssrn.com/abstract=7786599>，引用请用上面 How to cite 里的格式。
* `paper/paper3_v4.pdf`：论文主文 PDF（12 月版，44 页）。
* `online_appendix/`：在线附录（附录 F 到 J）的 PDF 和 LaTeX 源文件。
* `fig_data.py`：重算图 2 到 7、C1、C2、J1、J2 的数据。运行 `python fig_data.py`（需要 numpy、scipy），最后一行显示 `ALL CHECKS PASSED` 即复现成功。
* `code/checks/check_v4.py`：核对 12 月版新写进去的数（式 (7)、Remark 1、附录 D.3 凸成本例子等）。在 `code/checks` 目录下运行 `python check_v4.py`，最后一行显示 `ALL OK`。
* `code/checks/Codex_第三篇竞赛对照_1204.py`：0.388 的拆分实验，需要不在本仓库的全模型求解器，只供阅读。
* Windows 上请用 `python`，不要用 `python3`。表格、图和章节编号已按 12 月版论文更新。

## Contact

Zihong Liu, School of Economics, Nanjing University of Posts and Telecommunications.

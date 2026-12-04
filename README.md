# How Competition Crowds Out AI Safety for Non-Customers and Society

Replication code, figure data, and online appendix for the working paper

> Zihong Liu, *How Competition Crowds Out AI Safety for Non-Customers and Society*, School of Economics, Nanjing University of Posts and Telecommunications, working paper, December 2026.

## Contents

| Path | What it is |
|---|---|
| `appendix/online_appendix.pdf` | Online appendix (Appendices F to J): full model, full-model results, solution methods and verification checks, replication scope, further extensions |
| `fig_data.py` | Recomputes every model-based number in Figures 2 to 7 and C1 to F1, writes the CSV files in `data/`, and checks each value against the number printed in the paper |
| `code/model.py` | Base model: symmetric equilibrium, Nash best responses, social optimum |
| `code/exposure.py` | Exposure-based extension used for the leakage result (Figure 7b) |
| `data/*.csv` | Data behind each figure (file names follow the paper's figure numbers) |
| `data/check_values.txt` | Each computed value next to the value printed in the paper |

## How to reproduce

Requirements: Python 3 with `numpy` and `scipy`.

```
pip install numpy scipy
python fig_data.py
```

It takes about one minute. The last line of output must read `ALL CHECKS PASSED`. The script overwrites the files in `data/`, so after a successful run `git diff` should show no changes to the CSV files.

## Scope

* Figures 2, 3, 4, 7, C1 and C2 are computed from `code/`.
* Figures 5, 6 and F1 (and Figure C3) come from the full model described in the online appendix (two firms, nine extensions). The full-model solver is not included here; those figure files copy the values from the paper's full-model tables.
* Table and figure labels inside `fig_data.py` and `data/check_values.txt` follow an earlier draft's numbering and may differ from the posted version. Appendix I of the online appendix describes the replication scope.
* Figure 1 is a diagram and has no data file.

## Notation in the code

The code predates the paper's notation.

| Code | Paper |
|---|---|
| `theta` | Λ (marginal share return; Λ* in equilibrium) |
| `eta` | ψ (buyer reward weight on a safety class) |
| `m` | floor s̲ |
| `w` | expected shortfall penalty w |
| `a`, `b` | α₀, α₁ |
| `n` (inside `Firm`) | ν (baseline exposure) |
| `K`, `D`, `B`, `M` | unchanged |

Rounding notes: in Figure 2(b) the two layers are 0.5446 and 0.1945 (printed as 0.545 and 0.194, total 0.739); in the full-model welfare decomposition the components sum to 3.716 because of rounding, while the printed net change is +3.715.

## Use of AI tools

The author used AI assistants (Claude, GPT, Gemini and Codex) for coding, numerical cross-checks, drafting and editing. The model, results, and all claims in the paper are the author's responsibility, and every number in the figures is checked by `fig_data.py` against the paper.

## 中文说明

本仓库是论文《How Competition Crowds Out AI Safety for Non-Customers and Society》的复现代码、作图数据和在线附录。运行 `python fig_data.py`（需要 numpy、scipy），最后一行显示 `ALL CHECKS PASSED` 即复现成功。完整模型（图 5、6、F1）的求解器不在本仓库，相应数值取自论文表格。

## Contact

Zihong Liu, School of Economics, Nanjing University of Posts and Telecommunications.

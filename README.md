# DiffPass-Next: Learning to Compare LLM Reliability from Partially Observed Evaluation Logs under Hard Budgets

Official code, verified results, real rollout comparisons, and **28-page full manuscript** (`paper/main.pdf`) for **DiffPass-Next**.

## Overview & Model Architecture

Evaluating multi-trial LLM reliability ($\mathrm{pass}^k$: passing $k$ consecutive attempts on the same task) under **first-failure early stopping** and a hard per-window read budget $C = \lfloor MNkb \rfloor$ creates coupled stochastic costs and partial evaluation logs. **DiffPass-Next** introduces three zero-extra-call statistical mechanisms built on seven strictly isolated modules:

1. **Pillar 1 — Exact Rao-Blackwellized Threshold Integration (`src/diffpass_next/integrate.py`)**:
   * Conditional on the unordered completed block set $S$ and first incomplete boundary block $q$, the stopping threshold $\tau$ has a strictly log-concave density $g_q(t \mid S, q)$.
   * Scale-invariant, mode-centered Gauss–Legendre quadrature across exact saturation breakpoints $1/w_j$ computes $a_j = \mathbb{E}_g[1/F_j(t)]$ in $<0.5\text{ ms}$ (even at $N=3,600$), guaranteeing strictly non-increasing MSE on every linear contrast and an observable per-path variance drop $G_u(\mathcal{A}) \ge 0$ (plus optional `RB-merge` infeasible-tail coalescing).
2. **Pillar 2 — Observable Risk-Matrix Center Learning (`src/diffpass_next/risk_train.py`)**:
   * Constructs an unbiased $6\times 6$ quadratic risk matrix $K_e(\mathcal{A})$ **purely from partially observed paid logs (zero ground-truth labels)** over six interpretable W1 history bases $[h, 0, \mathbf{1}_{\text{seen}}h, (1-d)h, \sqrt{h}, \bar{h}]$.
   * Solves a spectrally stabilized simplex QP with leave-one-dataset-out CV on development logs (`A0`), matching a full-label oracle within $0.01\%$ without ground-truth labels.
3. **Pillar 3 — Correlated-Block Multi-Model Selection & Anytime-Valid Hypergeometric Audits (`src/diffpass_next/planner.py`)**:
   * Groups all $M$ candidates per task with tempered variance-to-cost priority weights $w_i = (\operatorname{tr}(W\Sigma_i)/\sum_a c_{ia})^{\alpha/2}$ ($\alpha=0.5$) to preserve full same-task covariance cancellation across all $M(M-1)/2$ edges.
   * Audits winner certification via exact Beta(1,1)/hypergeometric e-value confidence sequences $E_n(K) < 1/\alpha_g$ intersected with deterministic resolved-arm bounds.

### Repository Layout

```text
diffpass-next-release/
├── paper/
│   ├── main.pdf                      # Full 28-page compiled manuscript (TeX Live 2025)
│   ├── main.tex                      # Complete LaTeX source (9 sections + Appendices A-E)
│   ├── refs.bib                      # 12 verified Google Scholar BibTeX citations
│   └── figures/fig{1..8}_*.{pdf,png} # All 8 publication vector figures
├── src/diffpass_next/
│   ├── legacy.py                     # 12-point grid marginal + joint EM history encoder
│   ├── threshold.py                  # Strict-prefix PaidReader, PaidLog, cold-start W1
│   ├── integrate.py                  # Pillar 1: Exact log-concave RB integrator & RB-merge
│   ├── risk_train.py                 # Pillar 2: Observable 6x6 risk matrix K_e & simplex QP
│   ├── planner.py                    # Pillar 3: Correlated-Block, Subset-DP, Hypergeom CS
│   ├── data_ingest.py                # Scorio Trace & Scorio Lite ingestion + SHA-256 manifest
│   ├── run_smoke_and_dev.py          # A0 development training & LOCK.json generation
│   ├── train_cb_v2.py                # Correlated-Block A0 training & LOCK_v2.json generation
│   ├── evaluate.py                   # Pairwise/multi-model evaluation & Pillar 2 ablation
│   └── build_full_paper.py           # Rebuilds all 8 figures & 28-page LaTeX manuscript
├── tests/test_core.py                # 6 exact mathematical & non-interference unit tests
├── results/                          # Frozen LOCK*.json & all verified confirmation CSVs
├── samples/                          # 30 verified real rollout comparisons (ours vs. Mix/SRS)
├── RESULTS_SUMMARY.txt               # Concise publication-ready results summary
├── TECH_REPORT.txt                   # Full technical report
├── requirements.txt
└── pyproject.toml
```

---

## Headline Independent Confirmation Results (>1.5M Real Rollouts, 4 Domains)

| Method | B1 (BrUMO25 + HMMT25) | B2 (SuperGPQA 3.6k) | B3 (CMIMC + SMT + HMMT26) | **Macro B1–B3 ($\text{MSE}\times 10^6 \downarrow$)** |
|---|---:|---:|---:|---:|
| **`DiffPass-CB+RB+Learn` (Ours)** | **15,840.57** | 107.93 | **15,026.99** | **10,325.16 (#1 Overall)** |
| **`DiffPass-Next` (Ours)** | 16,657.70 | **103.64 (#1 Overall)** | 16,195.90 | 10,985.75 |
| Legacy `Mix` / `Mix-R` | 19,485.82 | 104.06 | 18,948.30 | 12,846.06 |
| 2026 SOTA `BetaMix-corr` | 16,961.23 | 112.91 | 15,739.36 | 10,937.83 |
| `PairStrata` | 17,260.18 | 106.33 | 16,524.37 | 11,296.96 |
| `SRS` (uniform paired) | 16,971.10 | 122.45 | 15,856.49 | 10,983.35 |

* **Multi-Window Accumulation (`W2 → W3 → W4`)**: `DiffPass-CB+RB+Learn` ranks **#1 in every window** (`13,409 → 12,071 → 12,051`), beating `HistJoint` by −5.7% and `SRS` by −18.0% at W4.
* **SuperGPQA 4-Config Selection (3,600 tasks)**: `DiffPass-CB-Multi` achieves **#1 Edge MSE (74.6)**, **100.0% Top-1 Accuracy**, **0.000 pp Regret**, and **100.0% Anytime-Valid Certified Winner Rate with 0.0% Error (13.6 pp CI width)**.
* **Cross-Domain CodeContests ($k=10, 15\%$, Llama-3.3 8B vs 70B)**: `DiffPass-Next` achieves **17.43** MSE (−90.8% vs `SRS`, −85.3% vs `BetaMix-corr`, −62.9% vs `PairStrata`).
* See `samples/rollout_comparisons.md` and `samples/rollout_comparisons.json` for **30 verified real path-level rollout comparisons** across Math, SuperGPQA, and CodeContests.

---

## Datasets & Where to Obtain Them

All datasets are publicly available on Hugging Face (zero paid API calls required):

1. **Scorio Trace** (`A0` Dev: AIME 2024/2025; `B1` Confirm: BrUMO 2025, HMMT Feb 2025; 192,000 traces, MIT license):
   * https://huggingface.co/datasets/harimo/scorio-trace (`meta` config)
2. **Scorio Lite** (`B2` Confirm: SuperGPQA 3,600 tasks across 72 fields; `B3` Confirm: CMIMC 2025, SMT 2025, HMMT Feb 2026; `I1` Rep: AIME 2026, HMMT Nov 2025; 1,211,520 traces, MIT license):
   * https://huggingface.co/datasets/harimo/scorio-lite (`meta-math` and `meta-gpqa` configs)
3. **Cross-Domain Real Pools** (CodeContests 140 tasks Llama-3.3 8B vs 70B; Olympiad Physics 236 tasks; IMO-AnswerBench 400 tasks):
   * CodeContests: `hazyresearch/CodeContests_with_Llama_3.3_{8B,70B}_Instruct_SCORED_RESULTS`
   * Olympiad Physics & IMO: `violetxi/{olympiad_physics,imo-answerbench}_stage1_qwen8b_{grpo,opsd}`

---

## Quick Start & Reproducing Paper Results

```bash
# 1. Install dependencies (Python 3.11+)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run all 6 exact mathematical & non-interference unit tests
PYTHONPATH=src pytest -v tests/test_core.py

# 3. Run offline end-to-end smoke check (Pillar 1 RB + Pillar 2 K_e ablation + Pillar 3 multi-model)
PYTHONPATH=src python -m diffpass_next.evaluate

# 4. Ingest full Scorio Trace & Lite datasets and train frozen A0 locks (LOCK.json, LOCK_v2.json)
PYTHONPATH=src python -m diffpass_next.data_ingest runs/data_cache
PYTHONPATH=src python -m diffpass_next.run_smoke_and_dev runs
PYTHONPATH=src python -m diffpass_next.train_cb_v2 runs

# 5. Rebuild all 8 figures and compile the 28-page LaTeX paper from verified results/
PYTHONPATH=src python -m diffpass_next.build_full_paper results paper .
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

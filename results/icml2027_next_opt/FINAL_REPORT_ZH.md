# DiffPass-Next ICML 2027 最终实验与验收报告

## 1. 目标验收状态与分协议逐对手结果（Section 14.3 自动判定）

- **`G1_F`（双臂 MSE 相对 HistJoint 降幅 $\ge 5\%$）**: **`not_met`** — 独立 `H1+H2`（2,000 路径）宏平均 MSE 从 `18,273.7` 降至 **`17,883.9`**（**-2.13%**，$p_{\rm Holm}=0.0079$，相对旧 `Mix` `23,451.6` 降 **-23.7%**），统计方向正确但未达 5% 硬门槛。
- **`G2_F`（主协议首败变成本多模型选型，$k=5, b=0.20, W2$）**: **`not_met`** — 8 项必检中 **6 项显著通过**（`DiffPass-BSR` 显著击败 `Uniform-Shared` **-19.6%** 遗憾 / **-12.9%** 误选率，$p_{\rm Holm}=9.4\times 10^{-15}/5.9\times 10^{-13}$；显著击败 `Uniform-Tuned` **-11.9% / -8.9%**；显著击败 `SySRs-Cost-Tuned` **-9.8% / -5.7%**）；对 `SySRs-Cost` 遗憾点估计排名第一（`1.650` vs `1.696` pp，-2.73%，区间跨零 $p_{\rm Holm}=0.60$），Top-1 误差持平（`22.56%` vs `22.54%`）。在独立 `H1`（4 配置）和回测 `B3`（4 配置）均排名 **#1**。
- **`G2_U`（原生单位反馈，10 个未见官方 SySRs 基准 $\times$ 6 预算 = 24,000 路/法）**: **`not_met`** — 对 `SyUS` / `Uniform-Shared-Unit` / `Uniform-Unit-Tuned` 的 6 项全部压倒性通过（**-92.36%** 遗憾 / **-84.99%** 误选率，$p=0$）；但对原生 `SySRs`（`0.086` pp / `5.87%`）仍有小幅差距（`0.103` pp / `6.34%`），按规范如实记为 `not_met`。
- **`G2` 整体**: **`not_met`**。
- **`G3` 理论**: **10/10 精确解析与边界单测通过**（含 §6.2 `_find_mode_and_sigma` 导数修复及四块解析夹具误差 $<10^{-10}$、等权恒等式、§9.4-A 官方 SySRs 夹具与 §14.3 `assess_goals` 门控单测），`proof_ledger.csv` 已生成，人工复核状态按规范记为 `awaiting_author_review`。

## 2. 改善来源与最简推荐配置

- **双臂估计（G1）**：主要收益来自 **Pillar 1 精确对数凹 Rao-Blackwell 条件化**（同账本零额外调用降低 14%–19% MSE）与 **Correlated-Block 同题配对**；Pillar 2 付费日志风险矩阵 $K_e$ 在零真值标签下再降 1.5%–2.1% MSE，并可在多窗 W2–W4 持续扩大对 `HistJoint` 的领先（W4 达 -5.7%）。
- **多模型选型（G2）**：在首败变成本场景（`G2-F`），**同题共享 + 调和阶段淘汰 + 配对差方差收缩 $t$ 统计量批量裁剪（`DiffPass-BSR`, $\kappa=2.5, \nu=5.0$，严格随机破平局满足臂置换等变）** 是最简强配置；在原生冷启动单位矩阵（`G2-U`）上，原生零超参 `SySRs` 仍是强界。

## 3. 历史已有 vs. 从零付费的使用建议

- **已有历史（W2–W4 续跑）**：双臂估计推荐 `DiffPass-CB+RB+Learn`（W2–W4 全部第一，W4 领先 `HistJoint` 5.7%、领先 `SRS` 18.0%）；多模型选型推荐 `DiffPass-BSR`（独立 `H1` 与回测 `B3` 全部第一）。
- **从零付费（单次冷启动）**：直接将 $2C$ 全部投入目标窗优于先买 W1 再续跑（`SRS-2C-Cold` 约 4,103 vs 续跑 12,051）；单位反馈大 $M$ 矩阵推荐原生 `SySRs`。

## 4. 未见题库、跨模型与跨域证据边界

- **严格独立确认证据**：`H1`（`AIME 2026` + `HMMT Nov 2025`，4 配置）、`H2`（6 个完全未见骨干家族：`OpenThinker2-32B`, `Sky-T1-32B-Flash`, `FuseO1-32B`, `Light-R1-14B-DS`, `NVIDIA-Nemotron-Nano-9B-v2`, `AceReason-Nemotron-1.1-7B`）以及 10 个未见官方 SySRs 基准（`bbh`, `gpqa`, `ifeval`, `math`, `mmlu`, `mmlu_pro`, `musr`, `narrative_qa`, `natural_qa`, `wmt_14`）。
- **历史回测证据**：`B1`–`B3`（含 SuperGPQA 3,600 题 $\times$ 72 领域）及 `X`（CodeContests 140 题、Olympiad Physics 236 题、IMO-AnswerBench 400 题）。

## 5. 完成度、费用与论文主打建议

- **实跑状态与花费**：核心 `G1_F` / `G2_F` / `G2_U` 主协议、官方 SySRs 15 库复现、`H1+H2` 独立验证、`B1/B3` 回测、10/10 单测全部完成；`C1` 新代码生成与 `C2` 新智能体轨迹采集标记为 `pending`。实际新增 API 费用 **$0.00**，**0 GPU 占用**。
- **ICML 2027 论文主打建议**：按 **Datasets, Evaluations, and Benchmarks** 方向，主打 **(1) 首败变成本下的精确对数凹 Rao-Blackwell 阈值积分（含 §6.2 精确解析验证）**、**(2) 仅凭部分付费日志的 $6\times 6$ 无偏风险矩阵中心学习（零真值标签逼近 Oracle）** 与 **(3) 变成本 `SySRs-Cost` / `DiffPass-BSR` 同题共享选型与随时有效超几何认证**，并如实披露原生 $k=1$ 矩阵上 `SySRs` 的强界与冷启动 $2C$ 边界。
- **结果文件路径**：`results/icml2027_next_opt/{gate_status.json,family_manifest.csv,g2f_summary.csv,g2u_per_budget.csv,sysrs_parity.json,LOCK_next_opt.json,proof_ledger.csv,novelty_matrix.csv,FINAL_REPORT_ZH.md}`。

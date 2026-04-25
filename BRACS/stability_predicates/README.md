## BRACS stability_predicates

目标：在 BRACS ROI 上做 **稳定性验证**，端到端包含 **Cellpose → 图构建 → 模型 predicate(raw heads) → 成对一致性评估**。

### 目录与结果

- **代码**：`Code/BRACS/stability_predicates/`
- **结果**：
  - overlap: `Result/BRACS/stability_overlap_v1/`
  - multiscale: `Result/BRACS/stability_multiscale_v1/`

每个任务最终评估输出在：

- `Result/BRACS/<task>/Evaluation/`
  - `matches.parquet`
  - `per_cell_metrics.parquet`
  - `per_pair_metrics.parquet`
  - `tables/table1.csv` + `tables/table1.md`
  - `figures/fig1_overlap.png`（overlap）
  - `figures/fig2_multiscale.png`（multiscale）

### 运行（HPC 32_lulab，reconstruct 环境）

环境与路径约束见：
- `Knowledge/Basic/hpc_environment_prompt.md`
- `Knowledge/Basic/hpc_ssh_run.md`

#### 1) build_graph_windows（CPU，多 shard）

```bash
bash Code/BRACS/stability_predicates/scripts/stability_build_graph_dispatch_32.sh \
  /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/configs/build_graph_overlap_v1.yaml 8

bash Code/BRACS/stability_predicates/scripts/stability_build_graph_dispatch_32.sh \
  /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/configs/build_graph_multiscale_v1.yaml 8
```

完成后在对应 out_root 下会出现：
- `meta/build_graph_windows/<run_id>/graph_windows_index_all.parquet`（可用 `merge_indexes` 生成/更新）

#### 2) predict_windows（GPU，2 shard 固定映射到 gpu0/gpu1）

```bash
bash Code/BRACS/stability_predicates/scripts/stability_predict_dispatch_32.sh \
  /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/configs/predict_overlap_v1.yaml

bash Code/BRACS/stability_predicates/scripts/stability_predict_dispatch_32.sh \
  /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/configs/predict_multiscale_v1.yaml
```

完成后在对应 out_root 下会出现：
- `meta/model_pred_elc_irg_windows/<run_id>/pred_index_all.parquet`
- `ModelPredicates/elc_iso_radius_grow/windows/.../*_pred.npz`

#### 3) 评估（match → metrics → report）

为避免本地缺包，推荐直接在 32 上跑（CPU，多核）：

```bash
/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli match   -c Code/BRACS/stability_predicates/configs/eval_overlap_v1.yaml
/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli metrics -c Code/BRACS/stability_predicates/configs/eval_overlap_v1.yaml
/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli report  -c Code/BRACS/stability_predicates/configs/eval_overlap_v1.yaml

/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli match   -c Code/BRACS/stability_predicates/configs/eval_multiscale_v1.yaml
/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli metrics -c Code/BRACS/stability_predicates/configs/eval_multiscale_v1.yaml
/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python -m Code.BRACS.stability_predicates.stability_eval.cli report  -c Code/BRACS/stability_predicates/configs/eval_multiscale_v1.yaml
```

### 指标（极简但有说服力）

- **Matching Rate (MR)**：在重叠区域内，互为最近邻（≤5px）且面积相对差 ≤30% 的匹配对数 / max(两侧细胞数)。
- **|ΔV_cell|（对称相对差）**：\((V_A-V_B)/((V_A+V_B)/2)\) 的绝对值统计。
- **|ΔNCR|**：严格 \(N/C=V_{nuc}/V_{cyto}\) 的差值绝对值统计（退化样本丢弃）。
- **Δθ**：主轴夹角（取最长轴方向，\(\arccos(|v_A\cdot v_B|)\)）。

统计输出：median(IQR) + bootstrap 95% CI + Wilcoxon signed-rank p + Lin's CCC（V_cell/NCR）。


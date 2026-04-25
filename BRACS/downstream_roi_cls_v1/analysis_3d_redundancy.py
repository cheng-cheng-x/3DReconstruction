"""Why is the 3D uplift small? Diagnostic checks.

Computes:
  1. For each 3D aggregate column, its max |pearson| against the F2D block
     (captures information leakage / redundancy between 2D and 3D features).
  2. Univariate class-discriminability (ANOVA F) for 2D vs 3D features on
     both T3 (3-group) and T7 (7-class) labels.
  3. Incremental R^2 / variance-explained by regressing each 3D stat on the
     full F2D block (linear projection): 1 - RSS/TSS.  Closer to 1 means the
     3D stat is nearly a linear function of 2D features.
  4. Per-class means of a few key 3D features to visualise class separation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("/export/home/bs2021/haocheng/3DReconstruction")
FEAT = ROOT / "Result/BRACS/downstream_roi_cls_v1/features"

F2D_BASES = ["mask_area", "rho_cv", "knn_dist_mean", "nc_ratio"]
F3D_BASES = ["V_cell", "r1", "r1_r2", "r1_r3", "ecc_rel_3d", "knn_cell_gap_rel"]

SEVEN_TO_THREE = {
    "0_N": "BT",
    "1_PB": "BT",
    "2_UDH": "BT",
    "3_FEA": "AT",
    "4_ADH": "AT",
    "5_DCIS": "MT",
    "6_IC": "MT",
}


def _meta_split(df: pd.DataFrame) -> pd.DataFrame:
    # meta columns come from featurize.run_featurize
    if "roi_key" in df.columns:
        parts = df["roi_key"].astype(str).str.split("/", n=2, expand=True)
        df = df.copy()
        df["split"] = parts[0]
        df["label7"] = parts[1]
        df["label3"] = df["label7"].map(SEVEN_TO_THREE)
    return df


def main() -> None:
    df = pd.read_parquet(FEAT / "roi_features_all.parquet")
    df = _meta_split(df)
    print(f"shape={df.shape}  splits={df['split'].value_counts().to_dict()}")
    f2d_cols = [c for c in df.columns if any(c.startswith(b + "_") for b in F2D_BASES)]
    f3d_cols = [c for c in df.columns if any(c.startswith(b + "_") for b in F3D_BASES)]
    print(f"n_f2d={len(f2d_cols)}  n_f3d={len(f3d_cols)}")

    X = df[f2d_cols + f3d_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X_med = X.fillna(X.median(numeric_only=True))

    # -- 1) max |corr| of each 3D feature against any 2D feature ------------
    corr = X_med.corr()
    rows = []
    for f in f3d_cols:
        s = corr.loc[f, f2d_cols].abs().sort_values(ascending=False)
        rows.append((f, s.index[0], float(s.iloc[0])))
    redund = pd.DataFrame(rows, columns=["feat3d", "best2d", "abs_corr"]).sort_values("abs_corr", ascending=False)
    redund.to_csv(FEAT.parent / "metrics/redund_3d_vs_2d.csv", index=False)
    print("\n[1] 3D redundancy with best matching 2D stat (top-15):")
    print(redund.head(15).to_string(index=False))
    print("\nsummary:")
    print(f"  mean |r|={redund['abs_corr'].mean():.3f}  median={redund['abs_corr'].median():.3f}")
    print(f"  |r|>0.9 : {(redund['abs_corr']>0.9).sum()}/{len(redund)}")
    print(f"  |r|>0.8 : {(redund['abs_corr']>0.8).sum()}/{len(redund)}")
    print(f"  |r|>0.6 : {(redund['abs_corr']>0.6).sum()}/{len(redund)}")

    # -- 2) R^2 of 3D = f(F2D) (linear projection) ---------------------------
    Xs = StandardScaler().fit_transform(X_med.to_numpy(np.float64))
    Xs = pd.DataFrame(Xs, columns=X_med.columns, index=X_med.index)
    Xf2d = Xs[f2d_cols].to_numpy()
    r2_rows = []
    for f in f3d_cols:
        y = Xs[f].to_numpy()
        if y.std() < 1e-10:
            r2_rows.append((f, float("nan")))
            continue
        lin = LinearRegression().fit(Xf2d, y)
        yhat = lin.predict(Xf2d)
        ss_res = float(((y - yhat) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)
        r2_rows.append((f, r2))
    r2df = pd.DataFrame(r2_rows, columns=["feat3d", "R2_from_F2D"]).sort_values("R2_from_F2D", ascending=False)
    r2df.to_csv(FEAT.parent / "metrics/r2_3d_from_2d.csv", index=False)
    print("\n[2] Linear R^2 when predicting each 3D stat from F2D block (top-15):")
    print(r2df.head(15).to_string(index=False))
    print("\nsummary of R^2:")
    print(f"  mean={r2df['R2_from_F2D'].mean():.3f}  median={r2df['R2_from_F2D'].median():.3f}")
    print(f"  R^2 > 0.8 : {(r2df['R2_from_F2D']>0.8).sum()}/{len(r2df)}")
    print(f"  R^2 > 0.5 : {(r2df['R2_from_F2D']>0.5).sum()}/{len(r2df)}")

    # -- 3) univariate class discriminability (ANOVA F on train split) -------
    tr = df[df["split"] == "train"].copy()
    for task_col, label_map in [("label3", None), ("label7", None)]:
        y = tr[task_col].astype(str).to_numpy()
        Xtr = tr[f2d_cols + f3d_cols].apply(pd.to_numeric, errors="coerce")
        Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
        Xtr = Xtr.fillna(Xtr.median(numeric_only=True)).to_numpy(np.float64)
        F, _ = f_classif(Xtr, y)
        f2d_F = F[: len(f2d_cols)]
        f3d_F = F[len(f2d_cols):]
        print(f"\n[3] ANOVA-F on {task_col} (train only):")
        print(
            f"  F2D F-stat   mean={f2d_F.mean():.2f}  median={np.median(f2d_F):.2f}  max={f2d_F.max():.2f}"
        )
        print(
            f"  F3D F-stat   mean={f3d_F.mean():.2f}  median={np.median(f3d_F):.2f}  max={f3d_F.max():.2f}"
        )
        top3d = pd.DataFrame({"feat": f3d_cols, "F": f3d_F}).sort_values("F", ascending=False).head(8)
        top2d = pd.DataFrame({"feat": f2d_cols, "F": f2d_F}).sort_values("F", ascending=False).head(8)
        print("  Top-8 F3D:")
        print(top3d.to_string(index=False))
        print("  Top-8 F2D:")
        print(top2d.to_string(index=False))

    # -- 4) dispersion (std) of 3D aggregated columns ------------------------
    spread = X_med[f3d_cols].describe().T[["mean", "std", "min", "max"]]
    spread["cv_global"] = spread["std"] / (spread["mean"].abs() + 1e-9)
    spread = spread.sort_values("cv_global")
    print("\n[4] Global dispersion of 3D aggregates (ascending CV, first 10):")
    print(spread.head(10).to_string())


if __name__ == "__main__":
    main()

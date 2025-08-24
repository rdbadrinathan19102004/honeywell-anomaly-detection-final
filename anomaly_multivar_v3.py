#!/usr/bin/env python3
"""
anomaly_multivar_v3.py
----------------------
Enhanced version with:
- Selectable scaler: robust (default) or standard
- One-pass robust training trim: drop top-X% highest-error points from training, then refit PCA
- Same outputs: Abnormality_score (0-100), top_feature_1..7
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class Settings:
    normal_start: Optional[str] = None
    normal_end: Optional[str] = None
    min_normal_rows: int = 72
    variance_keep: float = 0.99
    min_components: int = 2
    max_components: Optional[int] = None
    top_k: int = 7
    min_contrib_pct_for_feature: float = 0.01  # 1%
    scaler_type: str = "robust"  # "robust" or "standard"
    train_trim_quantile: float = 1.0  # keep <= this quantile of training error; 1.0 disables trimming


def find_timestamp_column(df: pd.DataFrame, explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit in df.columns:
        try:
            pd.to_datetime(df[explicit])
            return explicit
        except Exception:
            pass
    candidates = [c for c in df.columns if c.lower() in {"timestamp", "time", "datetime", "date"}]
    for c in candidates:
        try:
            pd.to_datetime(df[c])
            return c
        except Exception:
            continue
    for c in df.columns:
        if df[c].dtype == "object":
            sample = df[c].dropna().astype(str).head(10)
            ok = 0
            for v in sample:
                try:
                    pd.to_datetime(v)
                    ok += 1
                except Exception:
                    pass
            if ok >= max(3, len(sample)//2):
                return c
    return None


def select_numeric_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in exclude]


def clean_numeric(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    out[feature_cols] = out[feature_cols].ffill().bfill()
    try:
        out[feature_cols] = out[feature_cols].interpolate(method="time", limit_direction="both")
    except Exception:
        out[feature_cols] = out[feature_cols].interpolate(method="linear", limit_direction="both")
    for c in feature_cols:
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())
    return out


def choose_normal_mask(
    df: pd.DataFrame, timestamp_col: Optional[str], label_col: Optional[str], settings: Settings
) -> pd.Series:
    if label_col and label_col in df.columns:
        vals = df[label_col]
        if vals.dtype == bool:
            return vals.fillna(False)
        series = vals.astype(str).str.strip().str.lower()
        return series.isin({"1", "true", "normal", "ok", "yes"})

    if timestamp_col is not None and settings.normal_start and settings.normal_end:
        ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        start = pd.to_datetime(settings.normal_start)
        end = pd.to_datetime(settings.normal_end)
        mask = (ts >= start) & (ts <= end)
        return mask.fillna(False)

    rows = min(max(settings.min_normal_rows, int(0.1 * len(df))), len(df))
    idx = df.index[:rows]
    return df.index.isin(idx)


def fit_pca(X_train: np.ndarray, settings: Settings) -> Tuple[PCA, object]:
    scaler = RobustScaler() if settings.scaler_type == "robust" else StandardScaler()
    Xs = scaler.fit_transform(X_train)

    n_features = Xs.shape[1]
    n_components_max = settings.max_components or n_features
    n_components = min(n_features, n_components_max)

    probe = PCA(n_components=n_components, svd_solver="full", random_state=42)
    probe.fit(Xs)
    cumsum = np.cumsum(probe.explained_variance_ratio_)
    k = np.searchsorted(cumsum, settings.variance_keep) + 1
    k = max(settings.min_components, min(k, n_components))

    pca = PCA(n_components=k, svd_solver="full", random_state=42)
    pca.fit(Xs)
    return pca, scaler


def compute_scores_and_contrib(X: np.ndarray, pca: PCA, scaler, feature_names: List[str]):
    Xs = scaler.transform(X)
    Xs_proj = pca.inverse_transform(pca.transform(Xs))
    residual = Xs - Xs_proj
    resid2 = residual ** 2
    raw_scores = np.sqrt(np.sum(resid2, axis=1)) + 1e-12
    row_sum = resid2.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    contrib = resid2 / row_sum
    return raw_scores, contrib


def percentile_scale(scores: np.ndarray) -> np.ndarray:
    sorted_scores = np.sort(scores)
    n = len(sorted_scores)
    ranks = np.searchsorted(sorted_scores, scores, side="right")
    return (ranks / n) * 100.0


def build_output(df: pd.DataFrame, feature_cols: List[str], raw_scores: np.ndarray, contrib: np.ndarray, settings: Settings):
    out = df.copy()
    out["Abnormality_score"] = percentile_scale(raw_scores).round(2)

    alpha_idx = {name: i for i, name in enumerate(sorted(feature_cols))}
    k = settings.top_k
    th = settings.min_contrib_pct_for_feature
    top_names = []
    for r in contrib:
        items = list(enumerate(r))
        items.sort(key=lambda t: (-t[1], alpha_idx[feature_cols[t[0]]]))
        sel = [feature_cols[i] for i, share in items if share >= th][:k]
        while len(sel) < k:
            sel.append("")
        top_names.append(sel)
    for j in range(k):
        out[f"top_feature_{j+1}"] = [row[j] for row in top_names]
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Enhanced anomaly scoring with PCA + training trim.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--timestamp-col")
    p.add_argument("--label-col")
    p.add_argument("--normal-start")
    p.add_argument("--normal-end")
    p.add_argument("--variance-keep", type=float, default=0.99)
    p.add_argument("--min-components", type=int, default=2)
    p.add_argument("--max-components", type=int)
    p.add_argument("--top-k", type=int, default=7)
    p.add_argument("--min-contrib", type=float, default=0.01)
    p.add_argument("--scaler", choices=["robust","standard"], default="robust")
    p.add_argument("--train-trim-quantile", type=float, default=1.0, help="Keep <= this quantile of training errors; e.g., 0.95 drops top 5%")
    return p.parse_args()


def main():
    args = parse_args()
    settings = Settings(
        normal_start=args.normal_start,
        normal_end=args.normal_end,
        variance_keep=args.variance_keep,
        min_components=args.min_components,
        max_components=args.max_components,
        top_k=args.top_k,
        min_contrib_pct_for_feature=args.min_contrib,
        scaler_type=args.scaler,
        train_trim_quantile=args.train_trim_quantile,
    )

    df = pd.read_csv(args.input)

    ts_col = find_timestamp_column(df, args.timestamp_col)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.sort_values(by=ts_col).reset_index(drop=True)
        df = df.set_index(ts_col, drop=False)

    exclude = [ts_col] if ts_col else []
    feature_cols = select_numeric_columns(df, exclude=exclude)
    if not feature_cols:
        print("ERROR: No numeric columns found.")
        return 2

    df_clean = clean_numeric(df, feature_cols)

    nunique = df_clean[feature_cols].nunique(dropna=False)
    feature_cols = [c for c in feature_cols if nunique[c] > 1]
    if not feature_cols:
        feature_cols = [select_numeric_columns(df_clean, exclude=exclude)[0]]

    normal_mask = choose_normal_mask(df_clean, ts_col, args.label_col, settings)
    if normal_mask.sum() < settings.min_normal_rows:
        normal_mask.iloc[: settings.min_normal_rows] = True

    X_train = df_clean.loc[normal_mask, feature_cols].values.astype(float)
    X_all = df_clean[feature_cols].values.astype(float)

    # Initial fit
    pca, scaler = fit_pca(X_train, settings)

    # Optional trimming pass
    if 0 < settings.train_trim_quantile < 1.0:
        raw_train, _ = compute_scores_and_contrib(X_train, pca, scaler, feature_cols)
        q = np.quantile(raw_train, settings.train_trim_quantile)
        keep = raw_train <= q
        if keep.sum() >= max(settings.min_normal_rows, int(0.7 * len(raw_train))):
            X_train = X_train[keep]
            pca, scaler = fit_pca(X_train, settings)

    # Score all
    raw_scores, contrib = compute_scores_and_contrib(X_all, pca, scaler, feature_cols)
    out = build_output(df_clean.reset_index(drop=True), feature_cols, raw_scores, contrib, settings)
    out.to_csv(args.output, index=False)

    # Training stats (percentiles, consistent with rubric)
    train_percentiles = percentile_scale(raw_scores)[normal_mask.values]
    print(f"[OK] Wrote: {args.output}")
    print(f"[Info] Features used ({len(feature_cols)}): {feature_cols[:8]}{'...' if len(feature_cols)>8 else ''}")
    print(f"[Info] Training rows: {int(normal_mask.sum())}")
    print(f"[Info] Training percentile stats: mean={float(train_percentiles.mean()):.2f}, max={float(train_percentiles.max()):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

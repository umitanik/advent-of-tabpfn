"""Build tables and plots from saved runs."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import FIGURES, PROCESSED, REPORTS, read_jsonl
from .experiment import PRIMARY, TAXI_BUCKETS, rescore, runs_file

SERIES = {"tabpfn-v4": "#257de0", "tabpfn-v3.5": "#f47230"}
LABEL = {"tabpfn-v4": "TabPFN-4", "tabpfn-v3.5": "TabPFN-3.5"}
BUCKET_COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRIC_LABEL = {
    "pr_auc": "PR-AUC (higher is better)",
    "rmse": "RMSE, minutes (lower is better)",
    "recall_at_0_1pct_fpr": "Recall at 0.1% false-positive rate",
}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#999999", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def fmt_n(n: float) -> str:
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1e6:.3g}M"
    if n >= 1_000:
        return f"{n / 1e3:.3g}k"
    return str(n)


def frame(dataset: str) -> pd.DataFrame:
    rows = [r for r in read_jsonl(runs_file(dataset)) if r.get("status") == "ok"]
    if not rows:
        return pd.DataFrame()
    rows = rescore(dataset, rows)
    df = pd.json_normalize(rows)
    df.columns = [c.replace("metrics.", "m.") for c in df.columns]
    if "n_estimators" not in df:
        df["n_estimators"] = np.nan
    parts = []
    for _, g in df.groupby("model"):
        if g.n_estimators.notna().any():
            g = g[g.n_estimators == g.n_estimators.value_counts().idxmax()]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _label(s: pd.DataFrame, model: str) -> str:
    est = s.loc[s.model == model, "n_estimators"].dropna()
    return LABEL.get(model, model) + (f" ({int(est.iloc[0])} est.)" if len(est) else "")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds for every metric and timing, per (model, n_train)."""
    timing = ["fit_s", "predict_s", "total_s"]
    num = [c for c in df.columns if c.startswith("m.") or c.startswith("info.server_")] + timing
    if "resumed_from" in df:
        df = df.copy()
        df.loc[df.resumed_from.notna(), timing] = np.nan
    g = df.groupby(["model", "n_train"])
    out = g[num].mean()
    out = out.join(g[num].std().add_suffix("_std"))
    out["seeds"] = g.size()
    out["where"] = g["where"].first()
    out["n_estimators"] = g["n_estimators"].first()
    if "n_train_positives" in df:
        out["positives"] = g["n_train_positives"].mean()
    return out.reset_index()


def _axes_rows(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlabel("training rows (log scale)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_n(v)))
    ax.grid(axis="x", visible=False)


def _limit_lines(ax, at_bottom: bool) -> None:
    lo, hi = ax.get_ylim()
    y, va = (lo + 0.02 * (hi - lo), "bottom") if at_bottom else (hi, "top")
    for x, text in [(1_000_000, "TabPFN-3.5 max (1M)"), (10_000_000, "TabPFN-4 max (10M)")]:
        ax.axvline(x, color="#bbbbbb", lw=1, ls=(0, (4, 3)), zorder=0)
        ax.text(x, y, " " + text, color=INK2, fontsize=9, va=va, ha="left")


def plot_curve(title: str, s: pd.DataFrame, metric: str, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    d = s
    for model in [m for m in SERIES if m in set(d.model)]:
        r = d[d.model == model].sort_values("n_train")
        r = r[r[f"m.{metric}"].notna()]
        if r.empty:
            continue
        y, e = r[f"m.{metric}"], r[f"m.{metric}_std"].fillna(0)
        ax.errorbar(r.n_train, y, yerr=e, fmt="none", ecolor=SERIES[model], elinewidth=1, capsize=0, zorder=2)
        ax.plot(r.n_train, y, color=SERIES[model], lw=2, marker="o", ms=7, mec="white", mew=1.5,
                label=_label(s, model), zorder=3)
        ax.annotate(f"{y.iloc[-1]:.3f}", (r.n_train.iloc[-1], y.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    _axes_rows(ax)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    _limit_lines(ax, at_bottom=metric not in ("rmse", "mae"))
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)


def plot_runtime(s: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    d = s
    for model in [m for m in SERIES if m in set(d.model)]:
        r = d[d.model == model].sort_values("n_train")
        ax.plot(r.n_train, r.total_s, color=SERIES[model], lw=2, marker="o", ms=7, mec="white",
                mew=1.5, label=_label(s, model))
        ax.annotate(f"{r.total_s.iloc[-1]:,.0f}s", (r.n_train.iloc[-1], r.total_s.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    _axes_rows(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("fit + predict, seconds (log scale)")
    ax.set_title("Wall-clock time per run (API runs include upload and queueing)", loc="left", color=INK, fontsize=12)
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_segments(s: pd.DataFrame, model: str, path) -> None:
    d = s[s.model == model].sort_values("n_train")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for color, (_, _, label) in zip(BUCKET_COLOR, TAXI_BUCKETS):
        col = f"m.rmse_pairs_{label}"
        if col not in d:
            continue
        ax.plot(d.n_train, d[col], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5,
                label=f"pair seen {label} times in pool")
        ax.annotate(f"{d[col].iloc[-1]:.2f}", (d.n_train.iloc[-1], d[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    _axes_rows(ax)
    ax.set_ylabel("RMSE, minutes (lower is better)")
    ax.set_title(f"{_label(s, model)}: test error by how common the pickup→drop-off zone pair is",
                 loc="left", color=INK, fontsize=12)
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def table(s: pd.DataFrame, task: str) -> str:
    if task == "classification":
        cols = [("pr_auc", "PR-AUC"), ("recall_at_0_1pct_fpr", "Recall@0.1%FPR")]
    else:
        cols = [("rmse", "RMSE (min)"), ("mae", "MAE (min)")]
    head = ["Model", "Train rows"] + (["Frauds in train"] if task == "classification" else []) \
        + ["Seeds"] + [c[1] for c in cols] + ["Fit (s)", "Predict (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    order = {m: i for i, m in enumerate(SERIES)}
    s = s.assign(_o=s.model.map(order)).sort_values(["_o", "n_train"])
    for _, r in s.iterrows():
        cells = [_label(s, r.model), f"{int(r.n_train):,}"]
        if task == "classification":
            cells.append(f"{r.positives:,.0f}")
        cells.append(str(int(r.seeds)))
        for key, _ in cols:
            m, sd = r.get(f"m.{key}", np.nan), r.get(f"m.{key}_std", np.nan)
            if pd.isna(m):
                cells.append("–")
                continue
            cells.append(f"{m:.4f}" + (f" ± {sd:.4f}" if r.seeds > 1 and not pd.isna(sd) else ""))
        cells += [f"{r.fit_s:,.1f}", f"{r.predict_s:,.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def headline(s: pd.DataFrame, task: str) -> list[str]:
    """Compare small samples with the full pool and both model limits."""
    metric = PRIMARY[task]
    name = {"pr_auc": "PR-AUC", "rmse": "RMSE"}[metric]

    def change(a: float, b: float) -> str:
        if task == "classification":
            return f"{b - a:+.3f}"
        return f"{abs(a - b) / a * 100:.1f}% {'lower' if b < a else 'higher'}"

    def at(model: str, n: int):
        r = s[(s.model == model) & (s.n_train == n)]
        return r[f"m.{metric}"].iloc[0] if len(r) else None

    out = []
    r = s[s.model == "tabpfn-v4"].set_index("n_train").sort_index()
    if len(r):
        b, n = r[f"m.{metric}"].iloc[-1], r.index[-1]
        for start in (10_000, 100_000):
            if start in r.index and n > start:
                a = r.loc[start, f"m.{metric}"]
                out.append(f"- **TabPFN-4, {fmt_n(start)} → {fmt_n(n)}**: {name} {a:.4f} → {b:.4f} ({change(a, b)}).")
        best = r[f"m.{metric}"].idxmax() if task == "classification" else r[f"m.{metric}"].idxmin()
        if best != n:
            out.append(f"- TabPFN-4's best observed {name} is {r.loc[best, f'm.{metric}']:.4f} at {fmt_n(best)} rows.")
    v35, v4_1m = at("tabpfn-v3.5", 1_000_000), at("tabpfn-v4", 1_000_000)
    v4 = s[s.model == "tabpfn-v4"].sort_values("n_train")
    if v35 is not None and len(v4) and v4.n_train.iloc[-1] > 1_000_000:
        b, n = v4[f"m.{metric}"].iloc[-1], v4.n_train.iloc[-1]
        line = f"- **Each at its limit**: TabPFN-3.5 with 1M rows {v35:.4f} vs TabPFN-4 with {fmt_n(n)} {b:.4f} ({change(v35, b)})"
        if v4_1m is not None:
            line += f"; at the same 1M rows TabPFN-4 scores {v4_1m:.4f}"
        out.append(line + ".")
    return out


def build(datasets: list[str]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    md = ["# Results", "",
          "Generated from `reports/runs/*.jsonl` and saved predictions. Values are means ± sample standard deviations across seeds.", "",
          "Smaller training sets are nested random samples of the same 10M-row pool. Each dataset has a fixed, later test period.", "",
          "Wall-clock times include upload and queueing. Resumed waits are excluded from wall-clock averages. "
          "All metrics and server timings remain in the run records. PR-AUC is computed as average precision.", ""]
    for d in datasets:
        df = frame(d)
        meta_path = PROCESSED / f"{d}_meta.json"
        if df.empty or not meta_path.exists():
            md += [f"## {d}", "", "_no finished runs yet_", ""]
            continue
        meta = json.loads(meta_path.read_text())
        s = summarise(df)
        metric = PRIMARY[meta["task"]]
        md += [f"## {meta['title']}", "", meta["notes"] + ".", f"Source: {meta['source']}", ""]
        md += ["Execution: " + "; ".join(df["where"].unique()) + ".", ""]
        md += headline(s, meta["task"]) + [""]
        plot_curve(f"{meta['title']}: test score vs training rows", s, metric, FIGURES / f"{d}_curve.png")
        md += [f"![learning curve](figures/{d}_curve.png)", ""]
        if meta["task"] == "classification":
            if s.get("m.recall_at_0_1pct_fpr", pd.Series(dtype=float)).notna().any():
                plot_curve(f"{meta['title']}: frauds caught at a 0.1% false-alarm rate", s,
                           "recall_at_0_1pct_fpr", FIGURES / f"{d}_recall.png")
                md += [f"![recall at 0.1% FPR](figures/{d}_recall.png)", ""]
            else:
                (FIGURES / f"{d}_recall.png").unlink(missing_ok=True)
        if meta.get("segment_col"):
            model = next((m for m in SERIES if m in set(s.model)), None)
            plot_segments(s, model, FIGURES / f"{d}_segments.png")
            md += [f"![error by zone-pair rarity](figures/{d}_segments.png)", ""]
        plot_runtime(s, FIGURES / f"{d}_runtime.png")
        md += [f"![runtime](figures/{d}_runtime.png)", ""]
        md += [table(s, meta["task"]), ""]
        errors = [r for r in read_jsonl(runs_file(d)) if r.get("status") == "error"]
        if errors:
            md += [f"Failed attempts: {len(errors)}. Last: `{errors[-1]['error'][:200]}`", ""]
    (REPORTS / "results.md").write_text("\n".join(md))
    print("Wrote reports/results.md")

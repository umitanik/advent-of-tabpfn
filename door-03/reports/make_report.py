"""Rebuild the summary tables and figures of the Thinking study from saved predictions. No API calls.

Run from anywhere with the environment the notebooks used (Python 3.12, scikit-learn 1.9, matplotlib):
    python door-03/reports/make_report.py

Reads results/<dataset>/{runs,locked}.jsonl and preds/, the saved splits (checked against their hashes),
data/train.csv (Name that LLM labels) and data/polish/3year.arff (Polish ratios, for the free models).
Writes reports/results.md and reports/figures/{pareto,thinking_gain,other_choices}.png.

Every paired difference uses the notebooks' bootstrap: numpy default_rng(0), 2,000 draws of whole groups
(prompts, recordings, or rows), so the intervals match the notebooks.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
RESULTS, SPLITS, DATA = ROOT / "results", ROOT / "splits", ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEEDS = ["fold_s0", "fold_s1", "fold_s2"]
N_BOOT = 2000


def module(path, name):
    """Import a split script by path (two of them are called make_split.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runs(path):
    rows = pd.read_json(path, lines=True)
    return rows[rows["status"] == "ok"]


# ---------- metrics; w counts how often each row is drawn (all ones without the bootstrap) ----------

def balanced_accuracy(key):
    def metric(p, y, w=None):
        w = np.ones(len(y)) if w is None else w
        k = p["proba"].shape[1]
        hits = np.bincount(y, weights=w * (p[key] == y), minlength=k)
        total = np.bincount(y, weights=w, minlength=k)
        return float(np.mean(hits[total > 0] / total[total > 0]))
    return metric


def class_log_loss(p, y, w=None):
    """As in the Name that LLM and CTG notebooks (probabilities clipped at 1e-15)."""
    w = np.ones(len(y)) if w is None else w
    return float(-np.sum(w * np.log(np.clip(p["proba"][np.arange(len(y)), y], 1e-15, None))) / w.sum())


def ranking(p1):
    order = np.argsort(-p1, kind="mergesort")
    return {"p1": p1, "order": order, "ends": np.r_[np.flatnonzero(np.diff(p1[order])), len(p1) - 1]}


def average_precision(p, y, w=None):
    w = np.ones(len(y)) if w is None else w.astype(float)
    tp = np.cumsum((w * y)[p["order"]])[p["ends"]]
    fp = np.cumsum((w * (1 - y))[p["order"]])[p["ends"]]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    return float(np.sum(np.diff(tp, prepend=0) * precision) / tp[-1])


def roc_auc(p, y, w=None):
    w = np.ones(len(y)) if w is None else w.astype(float)
    tp = np.cumsum((w * y)[p["order"]])[p["ends"]]
    fp = np.cumsum((w * (1 - y))[p["order"]])[p["ends"]]
    tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def binary_log_loss(p, y, w=None):
    """As in the Polish notebook (probabilities clipped at machine epsilon)."""
    w = np.ones(len(y)) if w is None else w.astype(float)
    q = np.where(y == 1, p["p1"], 1 - p["p1"])
    return float(-np.sum(w * np.log(np.clip(q, np.finfo(float).eps, None))) / w.sum())


def mean_score(sets, y, metric):
    return float(np.mean([metric(p, y) for p in sets]))


def paired(sets_a, sets_b, y, groups, metric_a, metric_b=None):
    """b minus a, averaged over prediction sets (seeds), with a 95% interval from a bootstrap over whole groups."""
    metric_b = metric_b or metric_a
    codes, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)

    def diff(w=None):
        return np.mean([metric_b(pb, y, w) - metric_a(pa, y, w) for pa, pb in zip(sets_a, sets_b)])

    boot = [diff(np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[index])
            for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"difference": diff(), "ci_low": lo, "ci_high": hi}


def cost(log, mode, rep=None):
    """Mean tokens and seconds per run for fit + predict_proba (Thinking's extra predict() call left out)."""
    rows = log[log["mode"] == mode] if rep is None else log[(log["mode"] == mode) & (log["rep"] == rep)]
    return {"tokens": float((rows["fit_tokens"] + rows["proba_tokens"]).mean()),
            "seconds": float((rows["fit_s"] + rows["proba_s"]).mean())}


# ---------- Name that LLM ----------

def name_that_llm():
    meta = json.loads((SPLITS / "splits_meta.json").read_text())
    splits = pd.read_csv(SPLITS / "splits.csv")
    assert module(SPLITS / "make_splits.py", "ntl_split").split_hash(splits) == meta["split_sha256"]
    both = pd.read_csv(DATA / "train.csv").merge(splits, on=["id", "prompt_id"])
    dev = both.query("part == 'dev'").reset_index(drop=True)
    locked = both.query("part == 'locked'").reset_index(drop=True)
    classes = np.sort(dev["model"].unique())
    out, preds = RESULTS / "name_that_llm", RESULTS / "name_that_llm" / "preds"

    def load(name):
        proba = np.load(preds / f"{name}__proba.npy")
        cls = np.load(preds / f"{name}__classes.npy", allow_pickle=True).astype(str)
        assert sorted(cls) == list(classes), name
        return proba[:, np.argsort(cls)]

    def oof(rep, mode, seed):
        proba = np.full((len(dev), len(classes)), np.nan)
        for k in range(5):
            proba[np.where(dev[seed].to_numpy() == k)[0]] = load(f"{rep}__{mode}__{seed}_f{k}")
        return {"proba": proba, "argmax": proba.argmax(axis=1)}

    def single(rep, mode):
        proba = load(f"locked__{rep}__{mode}")
        return [{"proba": proba, "argmax": proba.argmax(axis=1)}]

    arms = [(rep, mode) for rep in ("char_svd", "text") for mode in ("standard", "thinking_micro")]
    return {
        "name": "Name that LLM", "metric": "balanced accuracy", "group": "prompt",
        "y_dev": np.searchsorted(classes, dev["model"].to_numpy()), "g_dev": dev["prompt_id"].to_numpy(),
        "y_locked": np.searchsorted(classes, locked["model"].to_numpy()), "g_locked": locked["prompt_id"].to_numpy(),
        "dev": {arm: [oof(*arm, seed) for seed in SEEDS] for arm in arms},
        "locked": {arm: single(*arm) for arm in arms},
        "runs": runs(out / "runs.jsonl"), "locked_runs": runs(out / "locked.jsonl"),
        "primary": balanced_accuracy("argmax"), "log_loss": class_log_loss,
    }


# ---------- CTG ----------

def ctg():
    folder = SPLITS / "ctg"
    meta = json.loads((folder / "meta.json").read_text())
    splits = pd.read_csv(folder / "splits.csv")
    assert module(folder / "make_split.py", "ctg_split").split_hash(splits) == meta["split_sha256"]
    dev = splits.query("part == 'dev'").reset_index(drop=True)
    locked = splits.query("part == 'locked'").reset_index(drop=True)
    classes = np.array([1, 2, 3])
    out, preds = RESULTS / "ctg", RESULTS / "ctg" / "preds"

    def load(name):
        proba = np.load(preds / f"{name}__proba.npy")
        cls = np.load(preds / f"{name}__classes.npy").astype(int)
        return proba[:, np.argsort(cls)]

    def decide(proba, train_nsp):
        share = np.array([(train_nsp == c).mean() for c in classes])
        return {"proba": proba, "argmax": proba.argmax(axis=1), "balanced rule": (proba / share).argmax(axis=1)}

    def oof(mode, seed):
        sets = {}
        for k in range(5):
            va = dev[seed].to_numpy() == k
            d = decide(load(f"{mode}__{seed}_f{k}"), dev.loc[~va, "nsp"].to_numpy())
            for key, value in d.items():
                sets.setdefault(key, np.empty((len(dev),) + value.shape[1:], dtype=value.dtype))[va] = value
        return sets

    modes = ["standard", "thinking_micro"]
    return {
        "name": "CTG", "metric": "balanced accuracy", "group": "recording",
        "y_dev": np.searchsorted(classes, dev["nsp"].to_numpy()), "g_dev": dev["recording"].to_numpy(),
        "y_locked": np.searchsorted(classes, locked["nsp"].to_numpy()), "g_locked": locked["recording"].to_numpy(),
        "dev": {("", m): [oof(m, seed) for seed in SEEDS] for m in modes},
        "locked": {("", m): [decide(load(f"locked__{m}"), dev["nsp"].to_numpy())] for m in modes},
        "runs": runs(out / "runs.jsonl"), "locked_runs": runs(out / "locked.jsonl"),
        "primary": balanced_accuracy("argmax"), "log_loss": class_log_loss,
    }


# ---------- Polish Bankruptcy ----------

def polish():
    folder = SPLITS / "polish3y"
    split = module(folder / "make_split.py", "polish_split")
    meta = json.loads((folder / "meta.json").read_text())
    splits = pd.read_csv(folder / "splits.csv")
    assert split.split_hash(splits) == meta["split_sha256"]
    assert split.file_sha256(split.ARFF) == meta["arff_sha256"]
    raw = split.load()
    features = [c for c in raw.columns if c != "class"]
    data = pd.concat([splits[["row", "part", *split.FOLD_COLS]], raw], axis=1)
    dev = data.query("part == 'dev'").reset_index(drop=True)
    locked = data.query("part == 'locked'").reset_index(drop=True)
    out, preds = RESULTS / "polish3y", RESULTS / "polish3y" / "preds"

    def load(name):
        proba = np.load(preds / f"{name}__proba.npy")
        cls = list(np.load(preds / f"{name}__classes.npy").astype(int))
        return proba[:, cls.index(1)]

    def oof(mode, seed):
        p1 = np.empty(len(dev))
        for k in range(5):
            p1[(dev[seed] == k).to_numpy()] = load(f"{mode}__{seed}_f{k}")
        return ranking(p1)

    # The free models of the notebook's last section: gradient boosting on the ratios, and with equality flags.
    def equal(a, b):
        return ~np.isnan(a) & ~np.isnan(b) & np.isclose(a, b, rtol=1e-6, atol=1e-9)

    x = dev[features].to_numpy()
    pairs = [(features[i], features[j]) for i in range(len(features)) for j in range(i + 1, len(features))
             if equal(x[:, i], x[:, j]).sum() >= 20]

    def inputs(rows, flags):
        if not flags:
            return rows[features]
        eq = pd.DataFrame({f"{a}={b}": equal(rows[a].to_numpy(), rows[b].to_numpy()).astype(float) for a, b in pairs},
                          index=rows.index)
        return pd.concat([rows[features], eq], axis=1)

    def free_oof(flags, seed):
        p1 = np.empty(len(dev))
        for k in range(5):
            tr, va = dev[dev[seed] != k], dev[dev[seed] == k]
            model = HistGradientBoostingClassifier(random_state=0).fit(inputs(tr, flags), tr["class"])
            p1[va.index] = model.predict_proba(inputs(va, flags))[:, 1]
        return ranking(p1)

    def free_locked(flags):
        model = HistGradientBoostingClassifier(random_state=0).fit(inputs(dev, flags), dev["class"])
        return [ranking(model.predict_proba(inputs(locked, flags))[:, 1])]

    modes = ["standard", "thinking_micro"]
    dev_sets = {("", m): [oof(m, seed) for seed in SEEDS] for m in modes}
    locked_sets = {("", m): [ranking(load(f"locked__{m}"))] for m in modes}
    for name, flags in [("gradient boosting", False), ("gradient boosting + flags", True)]:
        dev_sets[("free", name)] = [free_oof(flags, seed) for seed in SEEDS]
        locked_sets[("free", name)] = free_locked(flags)
    return {
        "name": "Polish Bankruptcy", "metric": "average precision", "group": "row",
        "y_dev": dev["class"].to_numpy(), "g_dev": np.arange(len(dev)),
        "y_locked": locked["class"].to_numpy(), "g_locked": np.arange(len(locked)),
        "dev": dev_sets, "locked": locked_sets,
        "runs": runs(out / "runs.jsonl"), "locked_runs": runs(out / "locked.jsonl"),
        "primary": average_precision, "log_loss": binary_log_loss, "auc": roc_auc,
    }


# ---------- tables ----------

def compare(ds, a, b, metric_a, metric_b=None):
    return {part: paired(ds[part][a], ds[part][b], ds[f"y_{part}"], ds[f"g_{part}"], metric_a, metric_b)
            for part in ("dev", "locked")}


def summarise(sets):
    ntl, ctg_, pol = sets
    arms = []
    for ds in sets:
        for (rep, mode), dev_sets in ds["dev"].items():
            row = {"dataset": ds["name"], "input": rep, "model": mode, "metric": ds["metric"],
                   "dev": mean_score(dev_sets, ds["y_dev"], ds["primary"]),
                   "locked": mean_score(ds["locked"][(rep, mode)], ds["y_locked"], ds["primary"]),
                   "dev log loss": mean_score(dev_sets, ds["y_dev"], ds["log_loss"]),
                   "locked log loss": mean_score(ds["locked"][(rep, mode)], ds["y_locked"], ds["log_loss"])}
            if rep != "free":
                c = cost(ds["runs"], mode, rep or None)
                row.update(tokens=c["tokens"], seconds=c["seconds"])
            arms.append(row)
    arms = pd.DataFrame(arms)

    t, s = "thinking_micro", "standard"
    thinking = [
        ("Name that LLM, char_svd", "balanced accuracy", compare(ntl, ("char_svd", s), ("char_svd", t), ntl["primary"])),
        ("Name that LLM, char_svd", "log loss", compare(ntl, ("char_svd", s), ("char_svd", t), class_log_loss)),
        ("Name that LLM, raw text", "balanced accuracy", compare(ntl, ("text", s), ("text", t), ntl["primary"])),
        ("Name that LLM, raw text", "log loss", compare(ntl, ("text", s), ("text", t), class_log_loss)),
        ("CTG", "balanced accuracy", compare(ctg_, ("", s), ("", t), ctg_["primary"])),
        ("CTG", "balanced accuracy, balanced rule",
         compare(ctg_, ("", s), ("", t), balanced_accuracy("balanced rule"))),
        ("CTG", "log loss", compare(ctg_, ("", s), ("", t), class_log_loss)),
        ("Polish Bankruptcy", "average precision", compare(pol, ("", s), ("", t), average_precision)),
        ("Polish Bankruptcy", "ROC AUC", compare(pol, ("", s), ("", t), roc_auc)),
        ("Polish Bankruptcy", "log loss", compare(pol, ("", s), ("", t), binary_log_loss)),
    ]
    others = [
        ("Name that LLM", "char_svd input instead of raw text (standard)", "balanced accuracy",
         compare(ntl, ("text", s), ("char_svd", s), ntl["primary"])),
        ("CTG", "balanced decision rule instead of argmax (standard)", "balanced accuracy",
         compare(ctg_, ("", s), ("", s), ctg_["primary"], balanced_accuracy("balanced rule"))),
        ("Polish Bankruptcy", "TabPFN standard instead of gradient boosting", "average precision",
         compare(pol, ("free", "gradient boosting"), ("", s), average_precision)),
        ("Polish Bankruptcy", "equality flags added to gradient boosting", "average precision",
         compare(pol, ("free", "gradient boosting"), ("free", "gradient boosting + flags"), average_precision)),
    ]
    spent = {ds["name"]: int(ds["runs"]["tokens_total"].sum() + ds["locked_runs"]["tokens_total"].sum()) for ds in sets}
    return arms, thinking, others, spent


def interval(d):
    return f"{d['difference']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" + (
        " ✓" if d["ci_low"] > 0 or d["ci_high"] < 0 else "")


def write_markdown(arms, thinking, others, spent):
    lines = ["# Results", "",
             "Written by `reports/make_report.py` from the saved predictions; no API calls. Scores on the dev folds "
             "are each seed's pooled out-of-fold predictions, averaged over 3 seeds. Tokens and seconds are the mean "
             "per dev run for fit + `predict_proba`. Intervals are 95% bootstrap intervals over whole prompts (Name "
             "that LLM), recordings (CTG) or rows (Polish); ✓ marks an interval that excludes 0.", "",
             "## Scores and cost per arm", "",
             "| Dataset | Input | Model | Metric | Dev | Locked | Dev log loss | Locked log loss | Tokens per run | Seconds per run |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in arms.iterrows():
        tokens = f"{r['tokens']:,.0f}" if pd.notna(r.get("tokens")) else "0 (local)"
        seconds = f"{r['seconds']:.1f}" if pd.notna(r.get("seconds")) else "–"
        lines.append(f"| {r['dataset']} | {r['input'] if r['input'] not in ('', 'free') else '–'} | {r['model']} | "
                     f"{r['metric']} | {r['dev']:.3f} | {r['locked']:.3f} | {r['dev log loss']:.3f} | "
                     f"{r['locked log loss']:.3f} | {tokens} | {seconds} |")
    lines += ["", "## Thinking minus standard", "", "| Dataset | Metric | Dev | Locked test |", "|---|---|---|---|"]
    for name, metric, d in thinking:
        lines.append(f"| {name} | {metric} | {interval(d['dev'])} | {interval(d['locked'])} |")
    lines += ["", "## Other choices, on the main metric", "", "| Dataset | Change | Metric | Dev | Locked test |",
              "|---|---|---|---|---|"]
    for name, change, metric, d in others:
        lines.append(f"| {name} | {change} | {metric} | {interval(d['dev'])} | {interval(d['locked'])} |")
    lines += ["", "## Tokens spent", "",
              "All API calls of the study, Thinking's `predict()` calls included.", "",
              "| Dataset | Tokens |", "|---|---:|"]
    lines += [f"| {k} | {v:,} |" for k, v in spent.items()] + [f"| **Total** | **{sum(spent.values()):,}** |", ""]
    (REPORTS / "results.md").write_text("\n".join(lines))


# ---------- figures (static PNG, light surface) ----------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3: standard, Thinking, other choices
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9.5,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def pareto(arms):
    panels = [("Name that LLM", "Balanced accuracy"), ("CTG", "Balanced accuracy"), ("Polish Bankruptcy", "Average precision")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (name, ylabel) in zip(axes, panels):
        rows = arms[(arms["dataset"] == name) & (arms["input"] != "free")]
        for rep, group in rows.groupby("input", sort=False):
            std, thk = group.set_index("model").loc["standard"], group.set_index("model").loc["thinking_micro"]
            ax.plot([std["tokens"], thk["tokens"]], [std["dev"], thk["dev"]], color=AXIS, lw=1, zorder=1)
            for r, color in [(std, BLUE), (thk, ORANGE)]:
                ax.plot(r["tokens"], r["dev"], "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
            label = f"{thk['dev'] - std['dev']:+.3f} for {thk['tokens'] / std['tokens']:.0f}× tokens"
            if rep:
                label = f"{'raw text' if rep == 'text' else rep}: {label}"
            ax.annotate(label, ((std["tokens"] * thk["tokens"]) ** 0.5, (std["dev"] + thk["dev"]) / 2),
                        xytext=(0, 12), textcoords="offset points", ha="center", color=INK_2, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlim(7_000, 400_000)
        ticks = [10_000, 20_000, 50_000, 100_000, 200_000]
        ax.set_xticks(ticks, [f"{t // 1000}k" for t in ticks])
        ax.minorticks_off()
        # The same span of 0.25 in every panel, so equal gains look equal.
        mid = (rows["dev"].min() + rows["dev"].max()) / 2
        top = min(mid + 0.125, 1.0)
        ax.set_ylim(top - 0.25, top)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.set_title(name)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("API tokens per run (log scale)")
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=BLUE, mec="white", label="Standard TabPFN-4"),
               Line2D([], [], marker="o", ls="", ms=8, color=ORANGE, mec="white", label="Thinking (micro)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=2, frameon=False)
    fig.text(1.0, 1.05, "Dev folds: 15 per model. Tokens: fit + predict_proba. Every y axis spans 0.25.",
             ha="right", color=INK_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "pareto.png")
    plt.close(fig)


def thinking_gain(thinking):
    rows = [("Name that LLM, char_svd", "balanced accuracy"), ("Name that LLM, raw text", "balanced accuracy"),
            ("CTG", "balanced accuracy"), ("Polish Bankruptcy", "average precision")]
    found = {(name, metric): d for name, metric, d in thinking}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    panels = [(axes[0], lambda name, metric: (name, metric), "Main metric (higher is better)"),
              (axes[1], lambda name, metric: (name, "log loss"), "Log loss (lower is better)")]
    for ax, key, title in panels:
        for i, (name, metric) in enumerate(rows):
            y0 = len(rows) - 1 - i
            d = found[key(name, metric)]
            for part, dy, face, marker in [("dev", 0.14, ORANGE, "o"), ("locked", -0.14, "white", "D")]:
                v = d[part]
                ax.plot([v["ci_low"], v["ci_high"]], [y0 + dy] * 2, color=ORANGE, lw=2, solid_capstyle="round")
                ax.plot(v["difference"], y0 + dy, marker, ms=7, mfc=face, mec=ORANGE, mew=1.8, zorder=3)
        ax.axvline(0, color="white", lw=4, zorder=1.8)  # covers the gridline under the reference line
        ax.axvline(0, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=1.9)
        ax.set_title(title)
        ax.set_xlabel("Thinking minus standard")
        ax.grid(axis="y", visible=False)
        lim = max(abs(np.array(ax.get_xlim()))) * 1.05
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(range(len(rows)), [f"{n}\n{m}" for n, m in rows][::-1])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    axes[1].text(0, len(rows) - 0.45, " no effect", color=INK_2, fontsize=8.5, va="bottom")
    handles = [Line2D([], [], marker="o", color=ORANGE, mfc=ORANGE, mew=1.8, ms=7, lw=2, label="Dev folds (15)"),
               Line2D([], [], marker="D", color=ORANGE, mfc="white", mew=1.8, ms=7, lw=2, label="Locked test")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.08), ncol=2, frameon=False)
    fig.text(1.0, 1.05, "Point and 95% bootstrap interval.", ha="right", color=INK_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "thinking_gain.png")
    plt.close(fig)


def other_choices(thinking, others):
    found = {(name, metric): d for name, metric, d in thinking}
    rows = [
        ("Name that LLM", "char_svd input instead of raw text", AQUA, others[0][3]),
        ("Name that LLM", "Thinking (char_svd input)", ORANGE, found[("Name that LLM, char_svd", "balanced accuracy")]),
        ("CTG", "Balanced decision rule instead of argmax", AQUA, others[1][3]),
        ("CTG", "Thinking (argmax)", ORANGE, found[("CTG", "balanced accuracy")]),
        ("Polish Bankruptcy", "TabPFN instead of gradient boosting", AQUA, others[2][3]),
        ("Polish Bankruptcy", "Equality flags added to gradient boosting", AQUA, others[3][3]),
        ("Polish Bankruptcy", "Thinking", ORANGE, found[("Polish Bankruptcy", "average precision")]),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y, ticks, labels, last = 0.0, [], [], None
    for dataset, label, color, d in rows:
        if dataset != last:
            y -= 0.7 if last else 0
            ax.text(-0.005, y + 0.05, dataset, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontweight="bold", color=INK, fontsize=9.5)
            y -= 0.55
            last = dataset
        v = d["locked"]
        ax.barh(y, v["difference"], height=0.5, color=color, zorder=2)
        ax.plot([v["ci_low"], v["ci_high"]], [y, y], color=INK_2, lw=1, zorder=3)
        end = max(v["difference"], v["ci_high"])
        ax.text(end + 0.006, y, f"{v['difference']:+.3f}", va="center", color=INK, fontsize=9)
        ticks.append(y)
        labels.append(label)
        y -= 0.62
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.2, 0.75)
    ax.set_xlim(-0.05, 0.45)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Gain in the main metric on the locked test (balanced accuracy or average precision)")
    handles = [Patch(color=AQUA, label="Another choice (free, or standard TabPFN)"), Patch(color=ORANGE, label="Thinking")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    fig.text(1.0, 1.015, "Thin line: 95% bootstrap interval.", ha="right", color=INK_2, fontsize=8.5)
    fig.savefig(FIGURES / "other_choices.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    datasets = [name_that_llm(), ctg(), polish()]
    arms, thinking, others, spent = summarise(datasets)
    write_markdown(arms, thinking, others, spent)
    pareto(arms)
    thinking_gain(thinking)
    other_choices(thinking, others)
    print(f"wrote {REPORTS / 'results.md'} and 3 figures in {FIGURES}")

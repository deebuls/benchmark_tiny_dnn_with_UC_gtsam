"""
Protocol figures and tables from the output of run_experiments.py.

    python plot_results.py --results results.parquet --comparisons analysis_comparisons.csv \
        --out figures --task localization --backbone resnet9 --margin 0.05

Figures (PNG + PDF):
  fig1_pareto            ATE vs FLOPs / params / end-to-end latency, one line per head (mse_fixed dashed)
  fig2_head_vs_backbone  ATE per backbone x method: is the head effect larger than the size effect?
  fig3_heterogeneity     paired gain of each NLL head over mse_fixed vs odometry noise and condition
  fig4_baselines         learned heads vs classical baselines (fixed-R kernels, hand-crafted, oracle, fiducial)
  fig5_calibration       measurement-level z RMS and 68/95% coverage, calibration off vs on
  fig6_consistency       ANEES and fraction of NEES inside chi2 bounds
  fig7_association       association A (oracle) vs B (gated): ATE and failure rate
  fig8_noninferiority    forest plot of relative ATE difference with the +/- margin band (from TOST csv)
  table_main.csv/.tex    main table
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAIR_KEYS = ["seed", "task", "association", "odometry_level", "condition"]


# --------------------------------------------------------------------------- helpers
def load(path: str) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    df = df[df["status"] == "ok"].copy()
    for c in ("calibration", "mode", "association", "task", "condition", "backbone", "method"):
        df[c] = df[c].astype(str)
    df["calibration"] = df["calibration"].replace({"False": "off", "True": "on"})  # unquoted YAML off/on
    return df


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], x[0], x[0]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    return float(x.mean()), *np.percentile(means, [2.5, 97.5])


def bb_order(df):
    d = df[df["backbone"] != "none"]
    return list(d.groupby("backbone")["params"].median().sort_values().index) if d["params"].notna().any() \
        else sorted(d["backbone"].unique())


def palette(methods):
    cmap = plt.get_cmap("tab20")
    pal = {m: cmap(i % 20) for i, m in enumerate(sorted(methods))}
    pal["mse_fixed"] = "black"
    return pal


def sel(df, args, association=True, calibration="off"):
    d = df[(df["task"] == args.task) & (df["mode"] == args.mode)]
    if calibration:
        d = d[d["calibration"] == calibration]
    if association and args.association:
        d = d[d["association"] == args.association]
    if getattr(args, "odometry", None) is not None:
        d = d[np.isclose(d["odometry_level"].astype(float), args.odometry)]
    if getattr(args, "condition", None):
        d = d[d["condition"] == args.condition]
    return d


def save(fig, out: Path, name: str):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  wrote {name}")


def err(mu, lo, hi):
    return [[max(mu - lo, 0)], [max(hi - mu, 0)]]


# --------------------------------------------------------------------------- figures
def fig1_pareto(df, args, out):
    d = sel(df, args)
    d = d[(d["backbone"] != "none") & (d["family"] == "learned")]
    cols = [(c, l) for c, l in [("flops", "FLOPs per frame"), ("params", "Parameters"),
                                ("e2e_ms_per_frame", "End-to-end ms per frame")] if d[c].notna().any()]
    if d.empty or not cols:
        return print("  fig1: no data")
    pal = palette(d["method"].unique())
    fig, axs = plt.subplots(1, len(cols), figsize=(4.8 * len(cols), 4.2), squeeze=False)
    for ax, (xc, xl) in zip(axs[0], cols):
        for m, g in d.groupby("method"):
            pts = []
            for bb, gb in g.groupby("backbone"):
                mu, lo, hi = boot_ci(gb["ate_rmse"])
                x = gb[xc].median()
                if np.isfinite(x) and np.isfinite(mu):
                    pts.append((x, mu, lo, hi, bb))
            pts.sort()
            if not pts:
                continue
            xs, mus = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, mus, "--" if m == "mse_fixed" else "-", color=pal[m], alpha=.8)
            ax.errorbar(xs, mus, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                        fmt="o", color=pal[m], capsize=2, label=m)
            if m == "mse_fixed":
                for x, mu, _, _, bb in pts:
                    ax.annotate(bb, (x, mu), textcoords="offset points", xytext=(4, 6), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("ATE RMSE [m]")
        ax.grid(alpha=.3)
    axs[0][0].legend(fontsize=7, title="head (dashed = point + fixed R)")
    save(fig, out, "fig1_pareto")


def fig2_head_vs_backbone(df, args, out):
    d = sel(df, args)
    d = d[(d["backbone"] != "none") & (d["family"] == "learned")]
    if d.empty:
        return print("  fig2: no data")
    bbs, methods = bb_order(d), sorted(d["method"].unique())
    pal = palette(methods)
    fig, ax = plt.subplots(figsize=(1.6 * len(bbs) + 3, 4))
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        for i, bb in enumerate(bbs):
            g = d[(d["method"] == m) & (d["backbone"] == bb)]["ate_rmse"]
            if g.empty:
                continue
            mu, lo, hi = boot_ci(g)
            ax.bar(i + j * w, mu, w, yerr=err(mu, lo, hi), color=pal[m], capsize=2, label=m if i == 0 else None)
    ax.set_xticks(np.arange(len(bbs)) + 0.4 - w / 2)
    ax.set_xticklabels(bbs)
    ax.set_ylabel("ATE RMSE [m]")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Head effect (colour) vs backbone size (x)")
    save(fig, out, "fig2_head_vs_backbone")


def _gains(df, args):
    d = sel(df, args, association=True)
    d = d[d["backbone"] == args.backbone]
    base = d[d["method"] == "mse_fixed"][PAIR_KEYS + ["ate_rmse"]]
    rows = []
    for m, g in d[(d["family"] == "learned") & (d["method"] != "mse_fixed")].groupby("method"):
        mg = g.merge(base, on=PAIR_KEYS, suffixes=("", "_mse"))
        mg["gain_pct"] = 100 * (mg["ate_rmse_mse"] - mg["ate_rmse"]) / mg["ate_rmse_mse"]
        rows.append(mg.assign(head=m))
    return pd.concat(rows) if rows else pd.DataFrame()


def fig3_heterogeneity(df, args, out):
    g = _gains(df, args)
    if g.empty:
        return print("  fig3: no paired data")
    heads = sorted(g["head"].unique())
    pal = palette(heads)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for h in heads:
        s = g[g["head"] == h].groupby("odometry_level")["gain_pct"].apply(list)
        xs = sorted(s.index)
        stats = [boot_ci(s[x]) for x in xs]
        axs[0].errorbar(xs, [t[0] for t in stats], yerr=[[t[0] - t[1] for t in stats], [t[2] - t[0] for t in stats]],
                        marker="o", capsize=2, color=pal[h], label=h)
    axs[0].axhline(0, color="gray", lw=.8)
    axs[0].set_xlabel("odometry noise level")
    axs[0].set_ylabel(f"ATE gain over mse_fixed [%] ({args.backbone})")
    axs[0].legend(fontsize=7)
    axs[0].grid(alpha=.3)
    conds = sorted(g["condition"].unique())
    w = 0.8 / len(heads)
    for j, h in enumerate(heads):
        for i, c in enumerate(conds):
            mu, lo, hi = boot_ci(g[(g["head"] == h) & (g["condition"] == c)]["gain_pct"])
            if np.isfinite(mu):
                axs[1].bar(i + j * w, mu, w, yerr=err(mu, lo, hi), color=pal[h], capsize=2)
    axs[1].axhline(0, color="gray", lw=.8)
    axs[1].set_xticks(np.arange(len(conds)) + 0.4 - w / 2)
    axs[1].set_xticklabels(conds, rotation=20)
    axs[1].set_xlabel("condition (harder -> larger gain expected)")
    save(fig, out, "fig3_heterogeneity")


def fig4_baselines(df, args, out):
    d = sel(df, args)
    d = d[(d["backbone"] == args.backbone) | (d["backbone"] == "none")]
    if d.empty:
        return print("  fig4: no data")
    rows = []
    for m, g in d.groupby("method"):
        mu, lo, hi = boot_ci(g["ate_rmse"])
        rows.append((m, g["family"].iloc[0], mu, lo, hi))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(rows) + 1.5))
    for i, (m, fam, mu, lo, hi) in enumerate(rows):
        ax.barh(i, mu, xerr=err(mu, lo, hi), color="tab:blue" if fam == "learned" else "tab:orange", capsize=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    orc = [r for r in rows if r[0] == "oracleR"]
    if orc:
        ax.axvline(orc[0][2], color="k", ls=":", label="oracle R (upper bound)")
        ax.legend(fontsize=8)
    ax.set_xlabel(f"ATE RMSE [m]  (backbone {args.backbone}; blue = learned, orange = baseline)")
    save(fig, out, "fig4_baselines")


def fig5_calibration(df, args, out):
    d = sel(df, args, calibration=None)
    d = d[(d["backbone"] == args.backbone) & d["meas_z_rms"].notna()]
    if d.empty:
        return print("  fig5: no measurement-level metrics (needs effective_sigma import)")
    methods = sorted(d["method"].unique())
    cals = sorted(d["calibration"].unique())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.8 / len(cals)
    for k, c in enumerate(cals):
        for i, m in enumerate(methods):
            g = d[(d["method"] == m) & (d["calibration"] == c)]
            if g.empty:
                continue
            mu, lo, hi = boot_ci(g["meas_z_rms"])
            axs[0].bar(i + k * w, mu, w, yerr=err(mu, lo, hi), capsize=2, color=f"C{k}", label=f"calibration {c}" if i == 0 else None)
            axs[1].plot(i + k * w, g["meas_cov68"].mean(), "o", color=f"C{k}")
            axs[1].plot(i + k * w, g["meas_cov95"].mean(), "s", color=f"C{k}")
    axs[0].axhline(1.0, color="k", ls="--", lw=.8)
    axs[0].set_ylabel("z-score RMS (1 = calibrated)")
    axs[1].axhline(0.68, color="gray", ls="--", lw=.8)
    axs[1].axhline(0.95, color="gray", ls="--", lw=.8)
    axs[1].set_ylabel("empirical coverage (o = 68%, s = 95%)")
    for ax in axs:
        ax.set_xticks(np.arange(len(methods)) + 0.4 - w / 2)
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
    axs[0].legend(fontsize=8)
    save(fig, out, "fig5_calibration")


def fig6_consistency(df, args, out):
    d = sel(df, args)
    d = d[(d["backbone"] == args.backbone) | (d["backbone"] == "none")]
    d = d[d["anees_normalized"].notna()]
    if d.empty:
        return print("  fig6: no NEES values")
    methods = sorted(d["method"].unique())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, m in enumerate(methods):
        g = d[d["method"] == m]
        mu, lo, hi = boot_ci(g["anees_normalized"])
        axs[0].bar(i, mu, yerr=err(mu, lo, hi), capsize=2, color="tab:blue")
        mu, lo, hi = boot_ci(g["nees_frac_in_bounds"])
        axs[1].bar(i, mu, yerr=err(mu, lo, hi), capsize=2, color="tab:green")
    axs[0].axhline(1.0, color="k", ls="--", lw=.8)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("normalised ANEES (1 = consistent, >1 overconfident)")
    axs[1].axhline(0.95, color="k", ls="--", lw=.8)
    axs[1].set_ylabel("fraction of NEES inside chi2 bounds")
    for ax in axs:
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
    save(fig, out, "fig6_consistency")


def fig7_association(df, args, out):
    d = sel(df, args, association=False)
    d = d[(d["backbone"] == args.backbone) | (d["backbone"] == "none")]
    if d["association"].nunique() < 2:
        return print("  fig7: needs both association settings")
    methods = sorted(d["method"].unique())
    assoc = sorted(d["association"].unique())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.8 / len(assoc)
    for k, a in enumerate(assoc):
        for i, m in enumerate(methods):
            g = d[(d["method"] == m) & (d["association"] == a)]
            if g.empty:
                continue
            mu, lo, hi = boot_ci(g["ate_rmse"])
            axs[0].bar(i + k * w, mu, w, yerr=err(mu, lo, hi), capsize=2, color=f"C{k}", label=f"{a} ({g['assoc_protocol'].iloc[0]})" if i == 0 else None)
            axs[1].bar(i + k * w, 100 * g["is_failure"].mean(), w, color=f"C{k}")
    axs[0].set_ylabel("ATE RMSE [m]")
    axs[1].set_ylabel("failure rate [%]")
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.set_xticks(np.arange(len(methods)) + 0.4 - w / 2)
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
    save(fig, out, "fig7_association")


def fig8_noninferiority(comp, args, out):
    c = comp[comp["comparison"] == "noninferiority_vs_ref"].copy()
    if c.empty:
        return print("  fig8: no noninferiority rows in comparisons csv")
    c["rel"], c["lo"], c["hi"] = c["mean_diff"] / c["mean_b"], c["ci_lower"] / c["mean_b"], c["ci_upper"] / c["mean_b"]
    c["label"] = c["head"] + " | " + c["backbone"] + " | mode " + c["mode"].astype(str) + " | cal " + c["calibration"].astype(str)
    c = c.sort_values("rel").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(c) + 2))
    for i, r in c.iterrows():
        prim = bool(r.get("primary", False))
        ax.errorbar(100 * r["rel"], i, xerr=[[100 * (r["rel"] - r["lo"])], [100 * (r["hi"] - r["rel"])]],
                    fmt="o", color="tab:red" if prim else "tab:blue", capsize=2)
    ax.axvspan(-100 * args.margin, 100 * args.margin, color="green", alpha=.12, label=f"+/- {args.margin:.0%} margin")
    ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels(c["label"], fontsize=7)
    ax.set_xlabel(f"relative ATE difference vs {c['reference'].iloc[0]} [%]  (negative = better; red = primary head)")
    ax.legend(fontsize=8)
    save(fig, out, "fig8_noninferiority")


def table_main(df, args, out):
    d = sel(df, args, association=False)
    rows = []
    for (m, bb), g in d.groupby(["method", "backbone"]):
        mu, lo, hi = boot_ci(g["ate_rmse"])
        rows.append(dict(method=m, backbone=bb, n=len(g), ate=f"{mu:.3f} [{lo:.3f}, {hi:.3f}]",
                         p95=g["ate_rmse"].quantile(.95), fail_pct=100 * g["is_failure"].mean(),
                         nees_in_bounds=g["nees_frac_in_bounds"].mean(), params=g["params"].iloc[0],
                         flops=g["flops"].iloc[0], lat_ms=g["lat_median_ms"].iloc[0],
                         e2e_ms=g["e2e_ms_per_frame"].mean()))
    t = pd.DataFrame(rows).sort_values(["backbone", "method"])
    t.to_csv(out / "table_main.csv", index=False)
    try:
        t.to_latex(out / "table_main.tex", index=False, float_format="%.3g")
    except Exception as e:  # to_latex needs jinja2 in recent pandas
        print("  (latex table skipped:", e, ")")
    print("  wrote table_main")


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.parquet")
    ap.add_argument("--comparisons", default="analysis_comparisons.csv")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--task", default=None, help="localization | slam (default: most common)")
    ap.add_argument("--mode", default="A", help="A = moment-matched, B = native heavy-tailed")
    ap.add_argument("--association", default=None, help="restrict to oracle or gated_nn (default: all)")
    ap.add_argument("--backbone", default=None, help="backbone for single-backbone figures (default: smallest)")
    ap.add_argument("--odometry", type=float, default=None, help="restrict to one odometry noise level")
    ap.add_argument("--condition", default=None, help="restrict to one condition (e.g. nominal)")
    ap.add_argument("--margin", type=float, default=0.05)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.results)
    args.task = args.task or df["task"].mode()[0]
    args.backbone = args.backbone or bb_order(df)[0]
    print(f"task={args.task} mode={args.mode} backbone={args.backbone} association={args.association or 'all'} rows={len(df)}")

    for fn in (fig1_pareto, fig2_head_vs_backbone, fig3_heterogeneity, fig4_baselines,
               fig5_calibration, fig6_consistency, fig7_association, table_main):
        try:
            fn(df, args, out)
        except Exception as e:
            print(f"  {fn.__name__} failed: {type(e).__name__}: {e}")
    cp = Path(args.comparisons)
    if cp.exists():
        try:
            fig8_noninferiority(pd.read_csv(cp), args, out)
        except Exception as e:
            print(f"  fig8_noninferiority failed: {type(e).__name__}: {e}")

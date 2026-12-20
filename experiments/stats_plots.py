from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p_vals[idx])
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def print_stats_and_latex(df: pd.DataFrame, title: str) -> None:
    print(f"\n================ {title} ================")
    order = ["rational", "rule_threshold", "fear_no_coping", "full_fear"]
    labels = {
        "rational": "Rational-BDI",
        "rule_threshold": "Rule-Threshold",
        "fear_no_coping": "Fear-EBDI (No Coping)",
        "full_fear": "Full Fear-EBDI",
    }

    print("\n--- Summary (Mean) ---")
    for v in order:
        sub = df[df["variant"] == v]
        r_m = sub["rescue_rate"].mean()
        s_m = sub["survival_rate"].mean()
        hp_m = sub["mean_hp_frac"].mean()
        f1_m = sub["composite_f1"].mean()
        ab_m = sub["abort_ticks"].mean()
        print(
            f"{labels[v]:22s} | Rescue: {r_m:5.1%} | Surv: {s_m:5.1%} | "
            f"HP: {hp_m:5.1%} | F1: {f1_m:.3f} | AbortTicks: {ab_m:6.1f}"
        )

    print("\n--- Pairwise Significance vs Full Fear-EBDI (Paired Wilcoxon + Cliff's delta) ---")
    full_df = df[df["variant"] == "full_fear"].sort_values("seed")
    for metric in ("rescue_rate", "survival_rate", "mean_hp_frac", "composite_f1", "abort_ticks"):
        p_raw, deltas, comps = [], [], []
        x = full_df[metric].to_numpy()
        for base in ("rational", "rule_threshold", "fear_no_coping"):
            y = df[df["variant"] == base].sort_values("seed")[metric].to_numpy()
            if np.allclose(x, y):
                p = 1.0
            else:
                _, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
            p_raw.append(float(p))
            deltas.append(cliffs_delta(x, y))
            comps.append(base)
        p_adj = holm_bonferroni(p_raw)
        print(f"Metric: {metric}")
        for b, pa, d in zip(comps, p_adj, deltas):
            sig = "***" if pa < 0.001 else ("**" if pa < 0.01 else ("*" if pa < 0.05 else "ns"))
            print(f"  vs {b:15s}: p_holm = {pa:.4e} ({sig:3s}), Cliff's delta = {d:+.3f}")

    print("\n--- LaTeX Table Rows ---")
    for v in order:
        sub = df[df["variant"] == v]
        cols = []
        for col, fmt in [
            ("rescue_rate", "pct"),
            ("survival_rate", "pct"),
            ("mean_hp_frac", "pct"),
            ("composite_f1", "f3"),
            ("abort_ticks", "f1"),
        ]:
            arr = sub[col].to_numpy()
            mean = arr.mean()
            sd = arr.std(ddof=1)
            if fmt == "pct":
                cols.append(f"${mean*100:.1f} \\pm {sd*100:.1f}\\%$")
            elif fmt == "f3":
                cols.append(f"${mean:.3f} \\pm {sd:.3f}$")
            else:
                cols.append(f"${mean:.1f} \\pm {sd:.1f}$")
        print(f"{labels[v]} & " + " & ".join(cols) + r" \\")


def print_exp2_summary() -> None:
    df2 = pd.read_csv("results/exp2_contagion.csv")
    print("\n================ EXPERIMENT 2: CONTAGION SWEEP (50 SEEDS/LEVEL) ================")
    grp = df2.groupby(["share_beliefs", "kappa"]).agg(
        rescue=("rescue_rate", "mean"),
        surv=("survival_rate", "mean"),
        hp=("mean_hp_frac", "mean"),
        f1=("composite_f1", "mean"),
        s_abort=("scout_abort_ticks", "mean"),
        r_abort=("responder_abort_ticks", "mean"),
        panic=("collective_panic_ticks", "mean"),
    ).reset_index()
    for _, row in grp.iterrows():
        lbl = "No-Comm" if not row["share_beliefs"] else f"kappa={row['kappa']:.2f}"
        print(
            f"{lbl:11s} | Rescue: {row['rescue']:5.1%} | Surv: {row['surv']:5.1%} | "
            f"HP: {row['hp']:5.1%} | F1: {row['f1']:.3f} | "
            f"Abort(S/R): {row['s_abort']:5.1f}/{row['r_abort']:5.1f} | PanicTicks: {row['panic']:5.1f}"
        )

    df_yd = pd.read_csv("results/exp1_yerkes_dodson.csv")
    yd_grp = (
        df_yd.groupby(["lam", "alpha"])[["rescue_rate", "survival_rate", "composite_f1"]]
        .mean()
        .reset_index()
    )
    best = yd_grp.loc[yd_grp["composite_f1"].idxmax()]
    print(
        f"\nYerkes-Dodson Peak F1: alpha={best['alpha']:.2f}, lam={best['lam']:.2f} "
        f"-> Rescue={best['rescue_rate']:.1%}, Surv={best['survival_rate']:.1%}, F1={best['composite_f1']:.3f}"
    )


def make_figures() -> None:
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: Multi-Agent 4-Baseline Ablation ---
    df1 = pd.read_csv("results/exp1_multi_ablation.csv")
    order = ["rational", "rule_threshold", "fear_no_coping", "full_fear"]
    names = ["Rational\nBDI", "Rule\nThreshold", "Fear-EBDI\n(No Coping)", "Full\nFear-EBDI"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, metric, ylabel in zip(
        axes,
        ["rescue_rate", "survival_rate", "mean_hp_frac"],
        ["Victim Rescue Rate", "Agent Survival Rate", "Mean Remaining Integrity (HP)"],
    ):
        means, cis = [], []
        for v in order:
            arr = df1[df1["variant"] == v][metric].to_numpy()
            lo, hi = bootstrap_ci(arr)
            means.append(arr.mean())
            cis.append([arr.mean() - lo, hi - arr.mean()])
        cis_arr = np.array(cis).T
        bars = ax.bar(
            names,
            means,
            yerr=cis_arr,
            capsize=4,
            color=colors,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.7,
        )
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.25)
        # Place percentage label cleanly above the top of each error bar
        for b, m, hi_err in zip(bars, means, cis_arr[1]):
            ax.text(
                b.get_x() + b.get_width() / 2,
                m + hi_err + 0.025,
                f"{m:.1%}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.suptitle("Multi-Agent SAR Ablation (N = 60 Paired Seeds, 95% Bootstrap CI)", fontsize=12)
    plt.tight_layout()
    fig.savefig("results/figures/fig1_ablation.pdf", dpi=300)
    fig.savefig("results/figures/fig1_ablation.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: Yerkes-Dodson 2D Sensitivity Heatmaps ---
    df_yd = pd.read_csv("results/exp1_yerkes_dodson.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    for ax, metric, title, cmap in zip(
        axes,
        ["rescue_rate", "survival_rate", "composite_f1"],
        ["Rescue Rate", "Agent Survival Rate", "Composite Safety-Mission F1"],
        ["viridis", "YlGn", "magma"],
    ):
        piv = df_yd.pivot_table(index="lam", columns="alpha", values=metric, aggfunc="mean")
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:.2f}" for r in piv.index])
        ax.set_xlabel(r"Trait Fear Sensitivity $\alpha$")
        ax.set_ylabel(r"Emotional Decay Rate $\lambda$")
        ax.set_title(title)

        valid_vals = piv.values[~np.isnan(piv.values)]
        vmin = float(valid_vals.min()) if len(valid_vals) > 0 else 0.0
        vmax = float(valid_vals.max()) if len(valid_vals) > 0 else 1.0
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                val = piv.values[r, c]
                if not np.isnan(val):
                    norm_v = (val - vmin) / max(1e-9, vmax - vmin)
                    txt_col = (
                        "white"
                        if (norm_v > 0.55 if cmap == "YlGn" else norm_v < 0.50)
                        else "black"
                    )
                    ax.text(
                        c,
                        r,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        color=txt_col,
                        fontsize=8,
                    )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        r"Yerkes–Dodson Adaptive Trade-off Across $(\alpha, \lambda)$ (N = 25 Seeds/Cell)",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig("results/figures/fig2_yerkes_dodson.pdf", dpi=300)
    fig.savefig("results/figures/fig2_yerkes_dodson.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: Social Contagion Phase Transition ---
    df2 = pd.read_csv("results/exp2_contagion.csv")
    df_comm = df2[df2["share_beliefs"] == True]
    grp = df_comm.groupby("kappa").agg(
        rescue=("rescue_rate", "mean"),
        surv=("survival_rate", "mean"),
        resp_aborts=("responder_abort_ticks", "mean"),
        panic=("collective_panic_ticks", "mean"),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(8.0, 4.5))
    ax1.plot(grp["kappa"], grp["rescue"], "o-", color="#4C72B0", lw=2, label="Victim Rescue Rate")
    ax1.plot(grp["kappa"], grp["surv"], "s-", color="#55A868", lw=2, label="Agent Survival Rate")
    ax1.set_xlabel(r"Social Fear Contagion Susceptibility $\kappa$")
    ax1.set_ylabel("Rate (Rescue / Survival)")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(grp["kappa"], grp["resp_aborts"], "^--", color="#C44E52", lw=2, label="Responder Abort Ticks")
    ax2.plot(grp["kappa"], grp["panic"], "d:", color="#8172B3", lw=2, label="Collective Panic Ticks")
    ax2.set_ylabel("Abort / Collective Panic Ticks")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5)
    plt.title(
        r"Multi-Agent Social Fear Contagion Dynamics (N = 50 Paired Seeds per $\kappa$)",
        fontsize=11.5,
    )
    plt.tight_layout()
    fig.savefig("results/figures/fig3_contagion.pdf", dpi=300)
    fig.savefig("results/figures/fig3_contagion.png", dpi=300)
    plt.close(fig)
    print("\nSaved all 3 figures to results/figures/")


if __name__ == "__main__":
    df_multi = pd.read_csv("results/exp1_multi_ablation.csv")
    df_single = pd.read_csv("results/exp1_single_ablation.csv")
    print_stats_and_latex(df_multi, "EXPERIMENT 1A: MULTI-AGENT ABLATION (60 SEEDS)")
    print_stats_and_latex(df_single, "EXPERIMENT 1B: SINGLE-AGENT ABLATION (60 SEEDS)")
    print_exp2_summary()
    make_figures()
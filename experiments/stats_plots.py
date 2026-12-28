"""Statistical tables and figures for all experiments.

Reads the CSV files in results/ and prints every test reported in the paper.
Figures are written to results/figures/.

Run with: python -m experiments.stats_plots
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src.agent.bdi_core import FEARLESS_VARIANTS, VARIANTS


def read_results(path: str) -> pd.DataFrame:
    """Read a results file without changing the last digit of any number.

    The default pandas parser can be off by one unit in the last place. That
    breaks ties between paired differences and shifts rank-based p-values.
    """
    return pd.read_csv(path, float_precision="round_trip")


def matched_pairs_rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation r_rb = (W+ - W-) / (W+ + W-) in [-1, 1]."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    nz = d[d != 0.0]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    return (w_pos - w_neg) / (w_pos + w_neg)


def paired_wilcoxon_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Returns (two-sided Wilcoxon p-value, matched-pairs rank-biserial r_rb)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.allclose(x_arr, y_arr):
        return 1.0, 0.0
    _, p = stats.wilcoxon(x_arr, y_arr, zero_method="wilcox", alternative="two-sided")
    return float(p), matched_pairs_rank_biserial(x_arr, y_arr)


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean."""
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p_vals[idx])
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def sig_stars(p: float) -> str:
    """Conventional significance stars, or "ns"."""
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))


def print_ablation_stats(df: pd.DataFrame, title: str) -> None:
    """Summaries, paired tests and the non-inferiority check for one ablation."""
    print(f"\n================ {title} ================")
    order = list(VARIANTS)
    labels = {
        "rational": "Rational-BDI",
        "rational_replan": "Rational-BDI + Replan",
        "rule_threshold": "Rule-Threshold",
        "adaptive_rule": "Adaptive-Rule",
        "fear_no_coping": "Fear-EBDI (No Coping)",
        "full_fear": "Full Fear-EBDI",
    }

    print("\n--- Summary (Mean +/- SD) ---")
    for v in order:
        sub = df[df["variant"] == v]
        print(
            f"{labels[v]:22s} | R: {sub['rescue_rate'].mean():5.1%} | "
            f"S: {sub['survival_rate'].mean():5.1%} | HP: {sub['mean_hp_frac'].mean():5.1%} | "
            f"F1: {sub['composite_f1'].mean():.3f} | AbT: {sub['abort_ticks'].mean():5.1f} | "
            f"AbSw: {sub['abort_switches'].mean():5.1f} | Short<6: {sub['short_abort_bursts'].mean():5.1f}"
        )

    full_df = df[df["variant"] == "full_fear"].sort_values("seed").reset_index(drop=True)
    baselines = VARIANTS[:-1]

    families = [
        ("PRIMARY CONFIRMATORY FAMILY (H1, m=15)", ("rescue_rate", "survival_rate", "composite_f1")),
        ("SECONDARY DIAGNOSTIC FAMILY (m=20)", ("mean_hp_frac", "abort_ticks", "abort_switches", "short_abort_bursts")),
    ]

    for fam_name, metrics in families:
        print(f"\n--- {fam_name} (Paired Wilcoxon + Holm within metric [5 comps] & family-wide + r_rb) ---")
        # Collect family-wide p-values too for strict reporting
        fam_records = []
        for metric in metrics:
            x = full_df[metric].to_numpy()
            p_raw, rrbs = [], []
            for base in baselines:
                y = df[df["variant"] == base].sort_values("seed").reset_index(drop=True)[metric].to_numpy()
                p, r_rb = paired_wilcoxon_stats(x, y)
                p_raw.append(p)
                rrbs.append(r_rb)
            p_metric_holm = holm_bonferroni(p_raw)
            for base, pr, pmh, r_rb in zip(baselines, p_raw, p_metric_holm, rrbs, strict=True):
                fam_records.append((metric, base, pr, pmh, r_rb))

        p_fam_holm = holm_bonferroni([rec[2] for rec in fam_records])
        cur_m = None
        for (metric, base, _, pmh, r_rb), pfh in zip(fam_records, p_fam_holm, strict=True):
            if metric != cur_m:
                print(f"Metric: {metric}")
                cur_m = metric
            print(
                f"  vs {base:15s}: p_holm(5)={pmh:.3e} ({sig_stars(pmh):3s}) | "
                f"p_holm(fam)={pfh:.3e} ({sig_stars(pfh):3s}) | r_rb={r_rb:+.3f}"
            )

    # Non-inferiority of rescue_rate against both fearless baselines (margin = -5 pp)
    r_full = full_df["rescue_rate"].to_numpy()
    print("\n--- Rescue Non-Inferiority (post-hoc margin Delta_NI = -5.0 pp) ---")
    for base in FEARLESS_VARIANTS:
        r_base = df[df["variant"] == base].sort_values("seed")["rescue_rate"].to_numpy()
        diff = r_full - r_base
        lo95, hi95 = bootstrap_ci(diff, n_boot=10000, seed=0)
        _, p_ni_w = stats.wilcoxon(diff + 0.05, alternative="greater")
        print(
            f"  Full vs {labels[base]:21s}: mean diff = {diff.mean()*100:+.2f} pp "
            f"(median {np.median(diff)*100:+.2f} pp), "
            f"95% paired boot CI = [{lo95*100:+.2f}, {hi95*100:+.2f}] pp | "
            f"One-sided Wilcoxon p = {p_ni_w:.3e}"
        )


def print_coping_factorial() -> None:
    """Cell means, main effects and interaction for Experiment 1D."""
    path = "results/exp1_coping_factorial.csv"
    if not os.path.exists(path):
        print(f"\n[Skipping 2x2 factorial: {path} not found yet]")
        return

    df = read_results(path)
    print("\n================ EXPERIMENT 1D: 2x2 LAZARUS COPING FACTORIAL (60 PAIRED SEEDS) ================")
    cell_order = [
        ("A_eta0_suppOff", "A: eta=0.00, Supp=Off"),
        ("B_eta75_suppOff", "B: eta=0.75, Supp=Off"),
        ("C_eta0_suppOn", "C: eta=0.00, Supp=On "),
        ("D_eta75_suppOn", "D: eta=0.75, Supp=On "),
    ]
    dfs = {}
    for cid, lbl in cell_order:
        sub = df[df["cell"] == cid].sort_values("seed").reset_index(drop=True)
        dfs[cid] = sub
        print(
            f"{lbl} | R={sub['rescue_rate'].mean():5.1%} +/- {sub['rescue_rate'].std(ddof=1):4.1%} | "
            f"S={sub['survival_rate'].mean():5.1%} +/- {sub['survival_rate'].std(ddof=1):4.1%} | "
            f"HP={sub['mean_hp_frac'].mean():5.1%} | F1={sub['composite_f1'].mean():.3f} | "
            f"AbT={sub['abort_ticks'].mean():5.1f} +/- {sub['abort_ticks'].std(ddof=1):5.1f} | "
            f"AbSw={sub['abort_switches'].mean():4.1f} | Supp={sub['suppressions'].mean():4.1f}"
        )

    print("\n--- Paired Main Effects & Interaction (60 matched seeds, Wilcoxon + r_rb + 95% Boot CI) ---")
    A, B, C, D = (dfs[c] for c, _ in cell_order)
    for metric in ("abort_ticks", "abort_switches", "survival_rate", "mean_hp_frac", "rescue_rate", "composite_f1"):
        a, b, c, d = A[metric].to_numpy(), B[metric].to_numpy(), C[metric].to_numpy(), D[metric].to_numpy()
        effs = [
            ("Main Effect eta  [(B+D)-(A+C)]/2", 0.5 * ((b + d) - (a + c))),
            ("Main Effect Supp [(C+D)-(A+B)]/2", 0.5 * ((c + d) - (a + b))),
            ("Interaction      (D-C)-(B-A)    ", (d - c) - (b - a)),
            ("Simple: B vs A   (pure eta)     ", b - a),
            ("Simple: C vs A   (pure Supp)    ", c - a),
            ("Simple: D vs A   (combined)     ", d - a),
        ]
        print(f"Metric: {metric}")
        zeros = np.zeros_like(a)
        for name, delta in effs:
            p, r_rb = paired_wilcoxon_stats(delta, zeros)
            lo, hi = bootstrap_ci(delta, n_boot=5000, seed=0)
            scale = 100.0 if metric in ("rescue_rate", "survival_rate", "mean_hp_frac") else 1.0
            unit = "pp" if scale == 100.0 else ""
            print(
                f"  {name}: {delta.mean()*scale:+6.2f}{unit:2s} "
                f"[{lo*scale:+6.2f}, {hi*scale:+6.2f}] | p={p:.3e} ({sig_stars(p):3s}) | r_rb={r_rb:+.3f}"
            )


    # Confirmatory family H2: the four main effects reported in the paper (p_H2).
    # The order of additions matters: it decides which paired differences tie.
    h2_family = (
        ("eta", "abort_ticks"),
        ("eta", "abort_switches"),
        ("suppression", "mean_hp_frac"),
        ("suppression", "survival_rate"),
    )
    p_raw = []
    for factor, metric in h2_family:
        a, b, c, d = (cell[metric].to_numpy() for cell in (A, B, C, D))
        effect = 0.5 * ((b + d) - (a + c) if factor == "eta" else (c + d) - (a + b))
        p_raw.append(paired_wilcoxon_stats(effect, np.zeros_like(effect))[0])
    print("\n--- CONFIRMATORY FAMILY (H2, m=4): Holm-adjusted main effects ---")
    for (factor, metric), p, p_h2 in zip(
        h2_family, p_raw, holm_bonferroni(p_raw), strict=True
    ):
        print(f"  {factor:11s} on {metric:14s}: p={p:.3e} | p_H2={p_h2:.3e} ({sig_stars(p_h2)})")


def print_exp2_summary() -> None:
    """Outcomes by contagion level and the exploratory tests for Experiment 2."""
    df2 = read_results("results/exp2_contagion.csv")
    print("\n================ EXPERIMENT 2: CONTAGION & EARLY-WARNING TELEMETRY (50 SEEDS/LEVEL) ================")
    grp = df2.groupby(["share_beliefs", "kappa"]).agg(
        rescue=("rescue_rate", "mean"),
        surv=("survival_rate", "mean"),
        hp=("mean_hp_frac", "mean"),
        f1=("composite_f1", "mean"),
        s_abort=("scout_abort_ticks", "mean"),
        r_abort=("responder_abort_ticks", "mean"),
        panic=("collective_panic_ticks", "mean"),
        vig_t=("first_resp_vig_tick", "mean"),
        c_shifts=("causal_mode_shifts", "mean"),
        c_safer=("causal_safer_reroutes", "mean"),
    ).reset_index()
    for _, row in grp.iterrows():
        lbl = "No-Comm" if not row["share_beliefs"] else f"kappa={row['kappa']:.2f}"
        print(
            f"{lbl:11s} | R={row['rescue']:5.1%} | S={row['surv']:5.1%} | HP={row['hp']:5.1%} | "
            f"F1={row['f1']:.3f} | Ab(S/R)={row['s_abort']:4.1f}/{row['r_abort']:4.1f} | "
            f"Pan={row['panic']:4.1f} | 1stVig={row['vig_t']:4.1f} | CShift={row['c_shifts']:4.2f} | CSafer={row['c_safer']:4.2f}"
        )

    k0 = df2[df2["share_beliefs"] & (df2["kappa"] == 0.0)].sort_values("seed").reset_index(drop=True)
    k60 = df2[df2["share_beliefs"] & (df2["kappa"] == 0.60)].sort_values("seed").reset_index(drop=True)
    k75 = df2[df2["share_beliefs"] & (df2["kappa"] == 0.75)].sort_values("seed").reset_index(drop=True)

    print(
        "\n--- EXPLORATORY FAMILY (m=9): kappa=0.75 vs kappa=0.00 "
        "(Wilcoxon + Holm + matched-pairs r_rb) ---"
    )
    records = []
    for col in (
        "survival_rate",
        "composite_f1",
        "mean_hp_frac",
        "rescue_rate",
        "first_resp_vig_tick",
        "responder_abort_ticks",
        "collective_panic_ticks",
        "causal_mode_shifts",
        "causal_safer_reroutes",
    ):
        valid = (~k0[col].isna()) & (~k75[col].isna())
        x = k75.loc[valid, col].to_numpy()
        y = k0.loc[valid, col].to_numpy()
        records.append((col, x, y, *paired_wilcoxon_stats(x, y)))
    p_exp_values = holm_bonferroni([rec[3] for rec in records])
    for (col, x, y, p, r_rb), p_exp in zip(records, p_exp_values, strict=True):
        print(
            f"  {col:22s}: {x.mean():6.3f} vs {y.mean():6.3f} (n={len(x)}) | "
            f"p={p:.3e} | p_exp={p_exp:.3e} ({sig_stars(p_exp):3s}) | r_rb={r_rb:+.3f}"
        )

    print("\n--- Paired Tests: kappa=0.60 vs kappa=0.00 (Peak Panic/Abort check) ---")
    for col in ("responder_abort_ticks", "collective_panic_ticks"):
        x = k60[col].to_numpy()
        y = k0[col].to_numpy()
        p, r_rb = paired_wilcoxon_stats(x, y)
        print(f"  {col:22s}: {x.mean():6.2f} vs {y.mean():6.2f} | p={p:.3e} ({sig_stars(p):3s}) | r_rb={r_rb:+.3f}")

    ev_path = "results/exp2_early_warning_events.csv"
    if os.path.exists(ev_path):
        ev = read_results(ev_path)
        ev75 = ev[ev["kappa"] == 0.75]
        print("\n--- Event-Level Stage Lags at kappa=0.75 ---")
        for et in ("alarm_to_signal", "signal_to_shift"):
            sub = ev75[ev75["event_type"] == et]["lag_ticks"]
            if len(sub) > 0:
                q25, med, q75 = np.percentile(sub, [25, 50, 75])
                print(
                    f"  {et:18s}: n={len(sub):4d} | median={med:.1f} ticks (IQR [{q25:.1f}, {q75:.1f}]) | mean={sub.mean():.2f}"
                )


def make_figures() -> None:
    """Draw all three figures, as PDF and PNG."""
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    plot_ablation()
    plot_sensitivity_sweep()
    plot_contagion()
    print("\nSaved all 3 figures to results/figures/")


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save `fig` in both formats and close it."""
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"results/figures/{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_ablation() -> None:
    """Figure 1: outcomes of the six variants with 95% bootstrap intervals."""
    df1 = read_results("results/exp1_multi_ablation.csv")
    order = list(VARIANTS)
    names = [
        "Rational\nBDI",
        "Rational\n+ Replan",
        "Rule\nThreshold",
        "Adaptive\nRule",
        "Fear-EBDI\n(No Coping)",
        "Full\nFear-EBDI",
    ]
    colors = ["#4C72B0", "#8FAAD0", "#DD8452", "#937860", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    for ax, metric, ylabel in zip(
        axes,
        ["rescue_rate", "survival_rate", "mean_hp_frac"],
        ["Victim Rescue Rate", "Agent Survival Rate", "Mean Remaining Integrity (HP)"],
        strict=True,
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
        ax.tick_params(axis="x", labelsize=7.5)
        for b, m, hi_err in zip(bars, means, cis_arr[1], strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                m + hi_err + 0.025,
                f"{m:.1%}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    save_figure(fig, "fig1_ablation")


def plot_sensitivity_sweep() -> None:
    """Figure 2: outcomes over trait sensitivity alpha and decay lambda."""
    df_yd = read_results("results/exp1_yerkes_dodson.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, metric, title, cmap in zip(
        axes,
        ["rescue_rate", "survival_rate", "composite_f1"],
        ["Rescue Rate", "Agent Survival Rate", "Composite Safety-Mission F1"],
        ["viridis", "YlGn", "magma"],
        strict=True,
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
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, "fig2_yerkes_dodson")


def plot_contagion() -> None:
    """Figure 3: outcomes and alarm levels over contagion susceptibility kappa."""
    df2 = read_results("results/exp2_contagion.csv")
    df_comm = df2[df2["share_beliefs"]]
    grp = df_comm.groupby("kappa").agg(
        rescue=("rescue_rate", "mean"),
        surv=("survival_rate", "mean"),
        resp_aborts=("responder_abort_ticks", "mean"),
        panic=("collective_panic_ticks", "mean"),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(8.0, 4.3))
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
    save_figure(fig, "fig3_contagion")


def main() -> None:
    """Print all tables, then draw all figures."""
    df_multi = read_results("results/exp1_multi_ablation.csv")
    df_single = read_results("results/exp1_single_ablation.csv")
    print_ablation_stats(df_multi, "EXPERIMENT 1A: MULTI-AGENT ABLATION (60 SEEDS)")
    print_ablation_stats(df_single, "EXPERIMENT 1B: SINGLE-AGENT ABLATION (60 SEEDS)")
    print_coping_factorial()
    print_exp2_summary()
    make_figures()


if __name__ == "__main__":
    main()

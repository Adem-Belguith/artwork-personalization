"""Charts for the README and notebook. Each policy keeps one colour everywhere."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"random": "#9a9a9a", "best_image": "#f47230", "personalised": "#257de0", "oracle": INK}
LABEL = {"random": "Random image", "best_image": "One best image per film",
         "personalised": "Personalised image", "oracle": "Ceiling (knows the truth)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _title(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def learning(curves: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    m = curves.groupby(["policy", "batch"]).play_rate.mean().unstack(0)
    x = (m.index + 1) * 10  # thousands of impressions
    for p in ["oracle", "personalised", "best_image", "random"]:
        ax.plot(x, 100 * m[p], color=COLOR[p], lw=2, ls="--" if p == "oracle" else "-")
        ax.text(x[-1] + 3, 100 * m[p].iloc[-1], LABEL[p], color=INK, va="center", fontsize=9)
    ax.set_xlim(0, x[-1] + 55)
    ax.set_xticks(np.arange(0, x[-1] + 1, 50))
    ax.set_xlabel("Impressions shown so far (thousands)")
    ax.set_ylabel("Play rate (%)")
    _title(ax, "Personalising learns a higher play rate within a few batches",
           "Simulated viewers with real MovieLens tastes, real TMDB images · mean of 3 runs · image effect: moderate")
    if path:
        fig.savefig(path)
    return fig


def dial(d: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    m = d.groupby(["strength", "policy"]).play_rate.mean().unstack()
    for p, base in [("personalised", "random"), ("best_image", "random")]:
        lift = 100 * (m[p] / m[base] - 1)
        ax.plot(m.index, lift, color=COLOR[p], lw=2, marker="o", ms=7)
        ax.text(m.index[-1] + 0.03, lift.iloc[-1], LABEL[p], color=INK, va="center", fontsize=9)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(-0.05, 1.45)
    ax.set_xticks(m.index)
    ax.set_xticklabels([f"{s:g}" + ("\n(no effect)" if s == 0 else "") for s in m.index])
    ax.set_xlabel("Assumed strength of the image's effect on each viewer")
    ax.set_ylabel("More plays than a random image (%)")
    _title(ax, "The more the image matters, the more personalising pays",
           "At zero it costs nothing; one best image per film helps by the same amount throughout")
    if path:
        fig.savefig(path)
    return fig


def bars(values: pd.DataFrame, title, sub, ylabel, path=None, order=None):
    """values: index = policy key, columns est / lo / hi (percent)."""
    order = order or list(values.index)
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for i, p in enumerate(order):
        r = values.loc[p]
        ax.bar(i, r.est, width=0.6, color=COLOR.get(p, MUTED), edgecolor="white", linewidth=2)
        if "lo" in r and pd.notna(r.lo):
            ax.errorbar(i, r.est, yerr=[[r.est - r.lo], [r.hi - r.est]], color=INK, capsize=4, lw=1.2)
        top = r.hi if "hi" in r and pd.notna(r.hi) else r.est
        ax.text(i, top + values.est.max() * 0.03, f"{r.est:.2f}%", ha="center", color=INK, fontsize=9.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LABEL.get(p, p).replace(" per ", "\nper ").replace(" (", "\n(") for p in order])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    _title(ax, title, sub)
    if path:
        fig.savefig(path)
    return fig


ZOZO_KEY = {"Random item": "random", "Top 5 for everyone": "best_image", "Top 5 per person": "personalised"}
ZOZO_LABEL = {"random": "Random item", "best_image": "Best items\nfor everyone", "personalised": "Best items\nper person"}


def zozo_policies(p: pd.DataFrame, path=None):
    """Real clicks: random vs top-5 for everyone vs top-5 per person, per campaign (SNIPS, 95% CI)."""
    camps = list(dict.fromkeys(p.campaign))
    fig, axes = plt.subplots(1, len(camps), figsize=(8.6, 4), sharey=True)
    for ax, camp in zip(np.atleast_1d(axes), camps):
        sub = p[(p.campaign == camp) & p.policy.isin(ZOZO_KEY)].set_index("policy")
        for i, (name, key) in enumerate(ZOZO_KEY.items()):
            r = sub.loc[name]
            est, lo, hi = 100 * r.SNIPS, 100 * r.SNIPS_lo, 100 * r.SNIPS_hi
            ax.bar(i, est, width=0.62, color=COLOR[key], edgecolor="white", linewidth=2)
            ax.errorbar(i, est, yerr=[[est - lo], [hi - est]], color=INK, capsize=4, lw=1.2)
            ax.text(i, hi + 0.02, f"{est:.2f}%", ha="center", color=INK, fontsize=9.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([ZOZO_LABEL[k] for k in ZOZO_KEY.values()], fontsize=9)
        ax.set_xlabel(f"{camp.capitalize()} campaign", color=INK, labelpad=8)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Click rate on held-out days (%)")
    fig.suptitle("Real clicks: knowing little about the user, per-person picks don't reliably beat the best items",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.04)
    fig.text(0.01, 0.97, "ZOZOTOWN Open Bandit Dataset · learned on 5 days, scored offline on the last 2 · "
             "each policy picks among its top 5 · 95% intervals", color=MUTED, fontsize=9.5, ha="left")
    if path:
        fig.savefig(path)
    return fig


def estimate_vs_truth(rows: pd.DataFrame, truth_col, est_cols, title, sub, path=None, group_label=None):
    """Dot-and-interval chart: each estimator's value next to the real value (black tick)."""
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(rows) * len(est_cols) + 1.6))
    y, ticks, labels = 0, [], []
    for _, r in rows.iterrows():
        for c in est_cols:
            ax.plot([r[f"{c}_lo"], r[f"{c}_hi"]], [y, y], color=COLOR["personalised"], lw=2)
            ax.plot(r[c], y, "o", color=COLOR["personalised"], ms=7, mec="white", mew=1.5)
            ticks.append(y)
            labels.append(f"{r[group_label]} · {c}" if group_label else c)
            y += 1
        ax.plot([r[truth_col]] * 2, [y - len(est_cols) - 0.4, y - 0.6], color=INK, lw=2.5)
        y += 0.7
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Click / play rate (%) — dot: offline estimate with 95% interval · black bar: real value")
    _title(ax, title, sub)
    if path:
        fig.savefig(path)
    return fig

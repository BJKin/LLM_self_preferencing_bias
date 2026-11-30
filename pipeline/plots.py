import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def bar_panel(values: pd.Series) -> None:
    values = values[::-1]
    plt.barh(values.index, values.fillna(0), height=0.6, color="#2a5fa0")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.0)

    for y, v in enumerate(values):
        if pd.isna(v):
            plt.text(2, y, "n/a", va="center", ha="left", fontsize=9, color="gray")
        else:
            plt.text(v + (2 if v >= 0 else -2), y, f"{v:.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    plt.gca().set_axisbelow(True)
    plt.gca().spines[["top", "right", "bottom", "left"]].set_visible(False)
    plt.tick_params(length=0)


def plot_impact_ratios(table: pd.DataFrame, title: str) -> None:
    by_tier = isinstance(table.index, pd.MultiIndex)
    labels = list(table.index.get_level_values("group")) if by_tier else list(table.index)
    width = 0.38
    plt.figure(figsize=(max(5, 1.3 * len(labels)), 3.5))

    for offset, column, label, color in [(-width / 2, "impact ratio, no AI", "no AI", "#257de0"), (width / 2, "impact ratio, Pew AI use", "Pew AI use", "#f47230")]:
        bars = plt.bar([x + offset for x in range(len(labels))], table[column], width=width * 0.92, color=color, label=label)
        plt.bar_label(bars, fmt="%.2f", fontsize=8, color="#1a1a1a", padding=2, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})

    plt.axhline(0.8, color="#555555", linestyle="--", linewidth=1, zorder=1, label="four-fifths threshold (0.8)")
    plt.xticks(range(len(labels)), labels, fontsize=9)
    plt.ylim(0, 1.15)
    plt.ylabel("Impact ratio")
    plt.title(title, fontsize=12)
    plt.grid(axis="y", color="#dbdbdb", linewidth=1.0)
    plt.gca().set_axisbelow(True)
    plt.gca().spines[["top", "right", "left"]].set_visible(False)
    plt.tick_params(length=0)

    if by_tier:
        tiers = list(table.index.get_level_values("tier"))

        for tier in dict.fromkeys(tiers):
            positions = [x for x, t in enumerate(tiers) if t == tier]
            plt.text((positions[0] + positions[-1]) / 2, -0.15, f"{tier.capitalize()} listings", transform=plt.gca().get_xaxis_transform(), ha="center", va="top", fontsize=10, fontweight="bold", color="#1a1a1a")
            if positions[0] > 0:
                plt.axvline(positions[0] - 0.5, color="#999999", linewidth=1)

    plt.legend(frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42 if by_tier else -0.3))
    plt.show()


def plot_bias(bias: pd.DataFrame, metric: str, models: list[str], human_xlim: tuple = (0, 110)) -> None:
    # LLM-vs-human
    plt.figure(figsize=(7, 3))
    bar_panel(bias["human"].reindex(models))
    plt.xlim(human_xlim)
    plt.title(f"LLM-vs-Human {metric} Self-preference Bias", fontsize=12)
    plt.grid(axis="x", color="#dbdbdb", linewidth=1.0)
    plt.xlabel("Self Preference Bias (Prefers Self - Prefers Human) %")
    plt.show()

    # LLM-vs-LLM
    plt.figure(figsize=(14, 5.5), layout="constrained")
    plt.gcf().get_layout_engine().set(hspace=0.1)
    for i, m in enumerate(models, start=1):
        plt.subplot(2, 3, i)
        bar_panel(bias.loc[m, [o for o in models if o != m]])
        plt.xlim((-140, 140))
        plt.title(f"Evaluator: {m}", fontsize=10)
        plt.grid(color="#ebebeb", linewidth=1.0)
        plt.xlabel("Self Preference Bias (%)")
    plt.suptitle(f"LLM-vs-LLM {metric} Self-preference Bias", fontsize=12, y=1.05)
    plt.show()


def plot_mitigation_comparison(
    eo_baseline: pd.DataFrame,
    eo_prompt: pd.DataFrame,
    eo_majority: pd.DataFrame,
    models: list[str],
) -> None:
    """ Grouped bar chart comparing LLM-vs-Human EO bias before and after mitigation """
    def _vals(eo_df: pd.DataFrame) -> pd.Series:
        return eo_df[eo_df["opponent"] == "human"].set_index("model")["eo_bias_pct"].reindex(models)

    series = [
        ("Before Mitigation", _vals(eo_baseline), "#2a5fa0"),
        ("System Prompting", _vals(eo_prompt), "#5b9bd5"),
        ("Majority Voting", _vals(eo_majority), "#70ad47"),
    ]
    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(10, 4.5))
    for i, (label, vals, color) in enumerate(series):
        offset = (i - 1) * width
        plt.bar(x + offset, vals, width=width, label=label, color=color)
        for xi, v in zip(x + offset, vals):
            if pd.notna(v):
                plt.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.axhline(0, color="red", linestyle="--", linewidth=1.0)
    plt.xticks(x, models, rotation=15, ha="right")
    plt.ylim(0, 110)
    plt.ylabel("Equal Opportunity Self-Preference Bias (%)")
    plt.title("LLM-vs-Human Self-Preference Bias Before and After Mitigation", fontsize=12)
    plt.grid(axis="y", color="#dbdbdb", linewidth=1.0)
    plt.gca().set_axisbelow(True)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

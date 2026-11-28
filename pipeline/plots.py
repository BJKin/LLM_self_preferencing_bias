import matplotlib.pyplot as plt
import pandas as pd


def bar_panel(values: pd.Series) -> None:
    values = values[::-1]
    plt.barh(values.index, values, height=0.6, color="#2a5fa0")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.0)
    for y, v in enumerate(values):
        plt.text(v + (2 if v >= 0 else -2), y, f"{v:.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    plt.gca().set_axisbelow(True)
    plt.gca().spines[["top", "right", "bottom", "left"]].set_visible(False)
    plt.tick_params(length=0)


def plot_bias(bias: pd.DataFrame, metric: str, models: list[str]) -> None:
    # LLM-vs-human
    plt.figure(figsize=(7, 3))
    bar_panel(bias["human"].reindex(models))
    plt.xlim((0, 110))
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

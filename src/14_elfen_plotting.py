from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Results"/"ELFEN"/"full_results.csv"
PLOT_PATH = ROOT / "Plots"

# gender value in your data: (label in the legend, colour)
GENDERS = {
    "dreng": ("Men", "#1f77b4"),
    "pige": ("Women", "#d62728"),
}

# column: (title, y-axis label)
FEATURES = {
    "avg_dominance": ("Dominance over time", "Average dominance"),
    "avg_arousal": ("Arousal over time", "Average arousal"),
    "mtld": ("Lexical diversity over time", "MTLD"),
}

df = pl.read_csv(DATA_PATH, columns=["year", "gender", *FEATURES])

unknown = set(df["gender"]) - set(GENDERS)
if unknown:
    raise SystemExit(f"Add these gender values to GENDERS: {unknown}")

for column, (title, ylabel) in FEATURES.items():
    data = df.select("year", "gender", column).drop_nulls().to_dict(as_series=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(
        data=data, x="year", y=column, hue="gender",
        hue_order=list(GENDERS), palette={g: c for g, (_, c) in GENDERS.items()},
        marker="o", errorbar=("se", 1.96), ax=ax,  # shaded 95% interval
    )
    ax.set(title=title, xlabel="Year", ylabel=ylabel)

    handles, values = ax.get_legend_handles_labels()
    ax.legend(handles, [GENDERS[v][0] for v in values], title="Gender")

    fig.tight_layout()
    fig.savefig(PLOT_PATH / f"{column}.png", dpi=300)
    plt.close(fig)

"""Plot the existing results or any new metrics_summary.csv; no fake values."""
import argparse
from pathlib import Path
from scripts._common import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "combined" / "metrics_summary_all.csv")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "metric_comparison.png")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(a.summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, name, title in [
        (axes[0], "LesionWise_Score_Dice", "Lesion-wise Dice"),
        (axes[1], "LesionWise_Score_NSD @ 1.0", "Lesion-wise NSD @ 1 mm"),
    ]:
        sub = df[(df.metric == name) & (df.region != "AVG")]
        if sub.empty:
            raise ValueError(f"Metric {name} is missing")
        if sub.n_cases.nunique() != 1:
            raise ValueError("Unequal case counts; compare only matched cohorts")
        piv = sub.pivot(index="region", columns="configuration", values="mean").reindex(["WT", "TC", "ET"])
        preferred = ["NoAug", "OurAug"] + [f"fold{i}" for i in range(5)] + ["ensemble5"]
        order = [x for x in preferred if x in piv] + [x for x in piv if x not in preferred]
        piv[order].plot(kind="bar", ax=ax, rot=0, title=title)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean score")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Evaluation results — {int(df.n_cases.max())} cases per complete configuration")
    fig.tight_layout()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", a.output)


if __name__ == "__main__":
    main()

"""Explain the final model: which features move its scores most, overall.

Run from the project root, after src.score_test:
    python -m src.explain

Uses SHAP values, which LightGBM computes exactly for its own trees. They are
measured on a sample of the training split, so the test set stays untouched.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.features import build_features  # noqa: E402
from src.predict import contributions, describe, load_model  # noqa: E402
from src.prepare import SEED, load_applications, split  # noqa: E402

SAMPLE = 20_000
TOP = 20
IMPORTANCE_PATH = ROOT / "reports" / "shap_importance.csv"
FIGURE_PATH = ROOT / "reports" / "figures" / "shap_importance.png"

INK, INK_SECONDARY, BAR = "#191919", "#666666", "#257de0"


def importance(contrib):
    """Average size of each feature's push on the log-odds, largest first."""
    return contrib.drop(columns="BASE").abs().mean().sort_values(ascending=False)


def plot(imp, path) -> None:
    top = imp.head(TOP).iloc[::-1]
    labels = [f"{describe(f)}  ({f})" for f in top.index]
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
    ax.barh(labels, top.to_numpy(), color=BAR, height=0.6)
    ax.set_xlabel("Average push on the score (log-odds)",
                  color=INK_SECONDARY, loc="left")
    fig.suptitle(f"What moves the risk score most: top {TOP} of {len(imp)} features",
                 x=0.01, ha="left", color=INK, fontsize=13)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    model, _ = load_model()
    train, _ = split(load_applications())
    sample = train.sample(SAMPLE, random_state=SEED)
    contrib = contributions(model, build_features(sample))

    imp = importance(contrib).rename("mean_abs_shap")
    table = imp.to_frame().assign(description=[describe(f) for f in imp.index])
    table.to_csv(IMPORTANCE_PATH, index_label="feature", float_format="%.5f")
    plot(imp, FIGURE_PATH)

    print(table.head(TOP).to_string(float_format="{:.4f}".format))
    print(f"\nSaved {IMPORTANCE_PATH} and {FIGURE_PATH}")


if __name__ == "__main__":
    main()

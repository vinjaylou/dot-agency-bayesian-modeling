"""Regenerate the four figures referenced by the CogSci LaTeX paper.

This module is additive: it reads existing source trajectories, model code and
real participant CSVs, and writes only figures/figure*.pdf. It does not edit
existing analysis outputs, the survey, documentation, or participant data.

From the project root:
    python -m motion_project.paper_figures --human-dir data/human
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import aggregate_ratings, load_ratings, model_table
from .models import GOALS, Parameters, posterior_agency
from .stimuli import load_trajectories


FIGURE_NAMES = (
    "figure1_motion_examples.pdf",
    "figure2_model_human.pdf",
    "figure3_prior_sensitivity.pdf",
    "figure4_family_means.pdf",
)


# Three distinct labels are used for plots, but never shown in the survey.
FAMILY_LABELS = {
    "physical": "Physical",
    "agent": "Goal-directed",
    "ambiguous": "Model-balanced",
}
FAMILY_COLORS = {
    "physical": "#4472A4",
    "agent": "#D28735",
    "ambiguous": "#438A72",
}


def study_table(root: Path, human_dir: Path):
    """Recompute model predictions and aggregate actual participant ratings."""
    predictions = model_table(root)
    ratings = load_ratings(human_dir)  # rejects simulated data by default
    human = aggregate_ratings(ratings)
    expected = set(predictions["stimulus_id"])
    observed = set(human["stimulus_id"])
    if expected != observed:
        raise ValueError(
            "Human ratings must cover every modeled stimulus; "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    return predictions.merge(human, on="stimulus_id", validate="one_to_one").sort_values("stimulus_id")


def save_pdf(fig, output: Path):
    fig.savefig(output, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def figure1_motion_examples(root: Path, output: Path):
    """Three representative trajectory panels for the paper's wide figure."""
    trajectories = load_trajectories(root)
    selections = [
        ("S02", "Physical-generated"),
        ("S06", "Goal-directed-generated"),
        ("S10", "Model-balanced"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.75), sharex=True, sharey=True)
    for ax, (stimulus_id, family) in zip(axes, selections):
        positions = trajectories[stimulus_id]
        ax.plot(positions[:, 0], positions[:, 1], color="#2F6296", lw=1.8, zorder=2)
        ax.scatter(positions[0, 0], positions[0, 1], s=42, marker="s",
                   color="#2B2B2B", label="Start", zorder=4)
        ax.scatter(positions[-1, 0], positions[-1, 1], s=52, marker="x",
                   color="#B0403A", linewidth=1.6, label="End", zorder=4)
        ax.scatter(GOALS[:, 0], GOALS[:, 1], s=100, marker="o",
                   facecolor="#E6BB51", edgecolor="#86692B", lw=1.1,
                   label="Targets", zorder=3)
        ax.set(title=f"{stimulus_id} ({family})", xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.89, bottom=0.20, wspace=0.15)
    save_pdf(fig, output)


def figure2_model_human(joined, output: Path):
    """Model posterior versus observed human stimulus means, with SEM."""
    fig, ax = plt.subplots(figsize=(3.6, 3.25))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.55", lw=1.0,
            zorder=0, label="Equality")
    label_offsets = {
        "S01": (7, -6), "S02": (7, 7), "S03": (7, -7), "S04": (7, 14),
        "S05": (-28, -14), "S06": (-28, 12), "S07": (-28, -3), "S08": (-28, 7),
        "S09": (-28, -5), "S10": (-28, 8), "S11": (5, -9), "S12": (5, -8),
    }
    for family, family_label in FAMILY_LABELS.items():
        subset = joined[joined["source_family"] == family]
        ax.errorbar(subset["posterior_agent"], subset["human_mean"],
                    yerr=subset["human_sem"], fmt="o", markersize=5.5,
                    color=FAMILY_COLORS[family], capsize=2.5,
                    elinewidth=0.9, label=family_label, zorder=3)
        for row in subset.itertuples():
            ax.annotate(row.stimulus_id, (row.posterior_agent, row.human_mean),
                        xytext=label_offsets[row.stimulus_id],
                        textcoords="offset points", fontsize=7, zorder=4)
    ax.set(xlim=(-0.055, 1.055), ylim=(-0.05, 1.05),
           xlabel="Model posterior P(agent)",
           ylabel="Mean human agency rating")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(pad=0.5)
    save_pdf(fig, output)


def figure3_prior_sensitivity(joined, output: Path):
    """Four representative clips under three agent-prior settings."""
    selected = ["S02", "S06", "S10", "S12"]
    description = {
        "S02": "S02 (physical)", "S06": "S06 (agent)",
        "S10": "S10 (balanced)", "S12": "S12 (balanced)",
    }
    colors = ["#4472A4", "#D28735", "#438A72", "#8C669A"]
    priors = np.array([0.2, 0.5, 0.8])
    fig, ax = plt.subplots(figsize=(3.6, 3.15))
    ax.plot([0.15, 0.85], [0.15, 0.85], linestyle="--", color="0.6", lw=1,
            label="No evidence preference", zorder=0)
    for stimulus_id, color in zip(selected, colors):
        row = joined.loc[joined["stimulus_id"] == stimulus_id].iloc[0]
        posterior = [posterior_agency(float(row["logp_agent"]),
                                       float(row["logp_physical"]), float(prior))
                     for prior in priors]
        ax.plot(priors, posterior, marker="o", lw=1.5, ms=4.7,
                color=color, label=description[stimulus_id])
    ax.set(xlim=(0.17, 0.83), ylim=(-0.04, 1.04), xticks=priors,
           xlabel="Prior P(agent)", ylabel="Posterior P(agent)")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=6.7, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), columnspacing=1.1)
    fig.tight_layout(pad=0.5)
    save_pdf(fig, output)


def figure4_family_means(joined, output: Path):
    """Mean model versus mean human rating within each stimulus family."""
    families = ["physical", "agent", "ambiguous"]
    model_means = [joined.loc[joined["source_family"] == family,
                               "posterior_agent"].mean() for family in families]
    human_means = [joined.loc[joined["source_family"] == family,
                               "human_mean"].mean() for family in families]
    x = np.arange(len(families))
    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    width = 0.34
    left = ax.bar(x - width / 2, model_means, width,
                  color="#4472A4", label="Bayesian model")
    right = ax.bar(x + width / 2, human_means, width,
                   color="#D28735", label="Human mean")
    for bars in (left, right):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax.set(xticks=x, xticklabels=[FAMILY_LABELS[f] for f in families],
           ylim=(0, 1.06), ylabel="Agency probability / mean rating")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(pad=0.5)
    save_pdf(fig, output)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Recreate only the four PDFs used by the CogSci LaTeX manuscript")
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Repository root, defaults to current directory")
    parser.add_argument("--human-dir", type=Path, default=Path("data/human"),
                        help="Actual participant CSV folder (relative to --root by default)")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"),
                        help="Destination PDF folder (relative to --root by default)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    human_dir = args.human_dir if args.human_dir.is_absolute() else root / args.human_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir

    # Validate the underlying data before creating any figure.
    joined = study_table(root, human_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure1_motion_examples(root, output_dir / FIGURE_NAMES[0])
    figure2_model_human(joined, output_dir / FIGURE_NAMES[1])
    figure3_prior_sensitivity(joined, output_dir / FIGURE_NAMES[2])
    figure4_family_means(joined, output_dir / FIGURE_NAMES[3])
    for name in FIGURE_NAMES:
        print(output_dir / name)


if __name__ == "__main__":
    main()

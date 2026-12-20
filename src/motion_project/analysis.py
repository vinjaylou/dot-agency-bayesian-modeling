"""Model prediction, participant CSV validation, comparisons, and reproducible figures."""
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from .models import GOALS, Parameters, predict, sensitivity
from .stimuli import SPECS, load_trajectories

REQUIRED = {"participant_id", "stimulus_id", "agent_probability", "data_origin"}


def load_ratings(folder: Path, *, allow_simulated: bool = False) -> pd.DataFrame:
    folder = Path(folder)
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No participant CSV files in {folder}. Do not create human observations.")
    frames = [pd.read_csv(file, dtype={"participant_id": str, "stimulus_id": str})
              for file in files]
    df = pd.concat(frames, ignore_index=True)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Rating data missing columns: {sorted(missing)}")
    expected = "SIMULATED_DO_NOT_REPORT_AS_HUMAN" if allow_simulated else "human"
    if df["data_origin"].isna().any() or set(df["data_origin"].unique()) != {expected}:
        raise ValueError(f"Wrong data_origin; expected ONLY {expected}. Never mix synthetic and human observations.")
    if df["participant_id"].isna().any() or df["stimulus_id"].isna().any():
        raise ValueError("participant_id and stimulus_id are required")
    df["agent_probability"] = pd.to_numeric(df["agent_probability"], errors="raise")
    if not np.isfinite(df["agent_probability"]).all():
        raise ValueError("Nonfinite ratings")
    if not df["agent_probability"].between(0, 100).all():
        raise ValueError("Ratings must be in [0,100]")
    if df.duplicated(["participant_id", "stimulus_id"]).any():
        raise ValueError("Duplicate participant–stimulus pair (possible repeated upload)")
    known = {s.stimulus_id for s in SPECS}
    if not set(df["stimulus_id"]).issubset(known):
        raise ValueError("Unexpected stimulus_id")
    return df


def model_table(root: Path, cfg: Parameters = Parameters()) -> pd.DataFrame:
    ts = load_trajectories(root)
    labels = {s.stimulus_id: s.source_family for s in SPECS}
    rows = []
    for stim_id, x in ts.items():
        rows.append({"stimulus_id": stim_id, "source_family": labels[stim_id],
                     **predict(x, cfg)})
    return pd.DataFrame(rows).sort_values("stimulus_id").reset_index(drop=True)


def sensitivity_table(root: Path, cfg: Parameters = Parameters()) -> pd.DataFrame:
    ts = load_trajectories(root)
    records = []
    for stim_id, x in ts.items():
        for row in sensitivity(x, cfg):
            records.append({"stimulus_id": stim_id, **row})
    return pd.DataFrame(records)


def _save(fig, outfile: Path) -> None:
    fig.savefig(outfile, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(root: Path, output: Path) -> None:
    ts = load_trajectories(root)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), sharex=True, sharey=True)
    for ax, spec in zip(axes.flat, SPECS):
        x = ts[spec.stimulus_id]
        ax.plot(x[:,0], x[:,1], linewidth=1.7)
        ax.scatter([x[0,0]], [x[0,1]], marker="s", s=55, label="start")
        ax.scatter([x[-1,0]], [x[-1,1]], marker="x", s=55, label="end")
        ax.scatter(GOALS[:,0], GOALS[:,1], marker="o", s=85, facecolors="none",
                   edgecolors="black", label="possible goals")
        ax.set(xlim=(0,1), ylim=(0,1), title=f"{spec.stimulus_id} ({spec.source_family})")
        ax.set_aspect("equal", adjustable="box")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.suptitle("All 12 trajectories (family labels NOT shown to participants)")
    fig.tight_layout(rect=(0,.04,1,.96))
    _save(fig, output / "01_stimulus_trajectories.png")


def plot_evidence(m: pd.DataFrame, output: Path) -> None:
    m = m.sort_values("log_bayes_factor")
    fig, ax = plt.subplots(figsize=(9,5))
    ax.barh(m["stimulus_id"], m["log_bayes_factor"])
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("log Bayes factor = log p(trajectory|agent) − log p(trajectory|physics)")
    ax.set_title("Evidence for agent versus physical explanations")
    fig.tight_layout()
    _save(fig, output / "02_log_bayes_factors.png")


def plot_priors(m: pd.DataFrame, output: Path) -> None:
    from scipy.special import expit
    fig, ax = plt.subplots(figsize=(9,5))
    priors = np.array([.2, .5, .8])
    for _, row in m.iterrows():
        probs = expit(row["log_bayes_factor"] + np.log(priors/(1-priors)))
        ax.plot(priors, probs, marker="o", linewidth=1, alpha=.65)
        ax.text(.806, probs[-1], row["stimulus_id"], fontsize=7, va="center")
    ax.set(xlim=(.15, .94), ylim=(-.02, 1.02), xticks=priors,
           xlabel="Prior probability of agent", ylabel="Posterior probability of agent",
           title="How prior beliefs change the exact same motion's interpretation")
    ax.grid(alpha=.25)
    fig.tight_layout()
    _save(fig, output / "03_prior_sensitivity.png")


def plot_assumptions(s: pd.DataFrame, output: Path) -> None:
    s = s[s["agent_prior"] == .5]
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    force_ref = .00065
    noise_ref = .0025
    for stim in sorted(s["stimulus_id"].unique()):
        a = s[(s["stimulus_id"] == stim) &
              np.isclose(s["force_prior_sd"],force_ref)].sort_values("agent_noise")
        axes[0].plot(a["agent_noise"], a["posterior_agent"], marker="o", alpha=.6)
        b = s[(s["stimulus_id"] == stim) &
              np.isclose(s["agent_noise"],noise_ref)].sort_values("force_prior_sd")
        axes[1].plot(b["force_prior_sd"], b["posterior_agent"], marker="o",alpha=.6)
    axes[0].set(xlabel="Agent action-noise SD (larger = less precise)",
                ylabel="Posterior P(agent)", title="Agent rationality / precision")
    axes[1].set(xlabel="Physical force-prior SD (larger = stronger wind allowed)",
                title="Alternative physical assumptions")
    axes[0].set_ylim(-.02,1.02)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle("Sensitivity to model assumptions (fixed agency prior = 0.5)")
    fig.tight_layout()
    _save(fig, output / "04_assumption_sensitivity.png")


def aggregate_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    d = ratings.assign(p=ratings["agent_probability"] / 100)
    result = d.groupby("stimulus_id", as_index=False).agg(
        human_mean=("p", "mean"), human_sd=("p", "std"),
        human_n=("p", "size"), human_agent_votes=("p", lambda s: int((s>.5).sum())),
        human_object_votes=("p", lambda s: int((s<.5).sum())))
    result["human_sem"] = result["human_sd"] / np.sqrt(result["human_n"])
    result["human_sem"] = result["human_sem"].fillna(0)
    result["human_confidence"] = 2*np.abs(result["human_mean"]-.5)
    return result


def _safe_correlations(a: np.ndarray,b: np.ndarray) -> dict:
    if len(a) < 3 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return {"pearson_r": None, "spearman_r": None}
    return {"pearson_r": float(pearsonr(a,b).statistic),
            "spearman_r": float(spearmanr(a,b).statistic)}


def compare_humans(m: pd.DataFrame, ratings: pd.DataFrame, output: Path,
                   *, simulated: bool = False) -> dict:
    agg = aggregate_ratings(ratings)
    joined = m.merge(agg, on="stimulus_id", how="left", validate="one_to_one")
    joined["model_confidence"] = 2*np.abs(joined["posterior_agent"]-.5)
    joined["absolute_error"] = np.abs(joined["posterior_agent"]-joined["human_mean"])
    joined["model_judgment"] = np.where(joined["posterior_agent"] > .5, "agent", "object")
    joined["human_majority_judgment"] = np.where(
        joined["human_mean"] > .5, "agent",
        np.where(joined["human_mean"] < .5, "object", "undecided"))
    joined["decision_agreement"] = np.where(
        joined["human_majority_judgment"] == "undecided", np.nan,
        (joined["human_majority_judgment"] == joined["model_judgment"]).astype(float))
    joined.to_csv(output/"model_human_comparison.csv",index=False)
    valid = joined.dropna(subset=["human_mean"])
    if valid.empty:
        raise ValueError("No matching human stimuli")
    a = valid["posterior_agent"].to_numpy()
    b = valid["human_mean"].to_numpy()
    metrics = {"data_kind": "SIMULATED DEMO - NOT HUMAN DATA" if simulated else "REAL HUMAN RESPONSES",
               "n_participants": int(ratings["participant_id"].nunique()),
               "n_responses": int(len(ratings)),
               "n_stimuli_with_ratings": int(len(valid)),
               "mae_ratings": float(np.mean(np.abs(a-b))),
               "rmse_ratings": float(np.sqrt(np.mean((a-b)**2))),
               "decision_agreement_rate": (
                   float(valid["decision_agreement"].dropna().mean())
                   if valid["decision_agreement"].notna().any() else None),
               "mean_absolute_confidence_difference": float(np.mean(
                   np.abs(valid["model_confidence"] - valid["human_confidence"]))),
               **_safe_correlations(a,b)}
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2),encoding="utf-8")
    title_prefix="SIMULATED DATA DEMO: " if simulated else ""
    fig, ax = plt.subplots(figsize=(7,6))
    ax.errorbar(a,b,yerr=valid["human_sem"], fmt="o", capsize=3)
    ax.plot([0,1],[0,1],color="gray",linestyle="--",label="perfect agreement")
    for _,r in valid.iterrows():
        ax.annotate(r["stimulus_id"],(r["posterior_agent"],r["human_mean"]),
                    xytext=(5,5),textcoords="offset points",fontsize=8)
    ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel="Bayesian P(agent | trajectory)",
           ylabel="Mean participant P(agent) ± SEM",
           title=title_prefix+"Predicted versus human agency judgments")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig,output/"05_model_vs_ratings.png")

    fig,ax = plt.subplots(figsize=(10,4.8))
    positions=np.arange(len(valid))
    ax.bar(positions-.2,valid["posterior_agent"],width=.4,label="Bayesian model")
    ax.bar(positions+.2,valid["human_mean"],width=.4,label="Participant mean")
    ax.set(ylim=(0,1),xticks=positions,xticklabels=valid["stimulus_id"],
           ylabel="P(agent)",title=title_prefix+"Per-stimulus predicted and observed ratings")
    ax.legend()
    fig.tight_layout()
    _save(fig,output/"06_per_stimulus_comparison.png")
    return metrics


def create_synthetic_demo(root: Path, n: int = 12, seed: int = 24680) -> Path:
    """Explicitly simulated data to debug processing — never human evidence."""
    rng = np.random.default_rng(seed)
    m = model_table(root)
    rows = []
    for subject in range(n):
        id_ = f"SIMULATED_{subject+1:03d}"
        baseline = rng.normal(0, .07)
        order = rng.permutation(len(m))
        for k,idx in enumerate(order):
            r=m.iloc[idx]
            # Artificial only: a mixture of model prediction and independent noise.
            p=float(np.clip(.15+.7*r["posterior_agent"]+baseline+rng.normal(0,.16),0,1))
            rows.append({"participant_id":id_,"stimulus_id":r["stimulus_id"],
                         "agent_probability":round(100*p),"trial_order":k+1,
                         "response_time_ms":int(rng.integers(1700,9000)),
                         "comment":"", "data_origin":"SIMULATED_DO_NOT_REPORT_AS_HUMAN"})
    dest=Path(root)/"data"/"synthetic"/"SIMULATED_DEMO.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest,index=False)
    return dest


def analyze(root: Path, *, human_dir: Path | None = None,
            allow_simulated: bool = False, output_dir: Path | None = None) -> dict | None:
    root=Path(root)
    output=Path(output_dir) if output_dir else root/"outputs"/("demo_simulated" if allow_simulated else "real_study")
    output.mkdir(parents=True,exist_ok=True)
    m=model_table(root)
    s=sensitivity_table(root)
    m.to_csv(output/"model_predictions.csv",index=False)
    s.to_csv(output/"sensitivity_grid.csv",index=False)
    plot_trajectories(root,output)
    plot_evidence(m,output)
    plot_priors(m,output)
    plot_assumptions(s,output)
    if human_dir is None:
        return None
    ratings=load_ratings(human_dir,allow_simulated=allow_simulated)
    return compare_humans(m,ratings,output,simulated=allow_simulated)

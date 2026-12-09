"""Three explicit models: physical, intentional agent, and Bayesian model selection.

Position coordinates are unit-square locations; time is one animation frame.
The likelihood is *conditional on the first observed displacement* so that
both models explain precisely the same later observations.  No hyperparameter
is fitted on the stimulus trajectories for the default, preregisterable model.
"""

from dataclasses import dataclass, replace
import math
from typing import Dict

import numpy as np
from scipy.special import expit, logsumexp

GOALS = np.array([[0.20, 0.78], [0.80, 0.78]], dtype=float)


@dataclass(frozen=True)
class Parameters:
    drag: float = 0.94
    physical_noise: float = 0.0025
    force_prior_sd: float = 0.00065
    agent_noise: float = 0.0025
    goal_acceleration: float = 0.0015
    goal_softening: float = 0.08
    belief_sd: float = 0.055
    agent_prior: float = 0.5

    def validated(self) -> "Parameters":
        if not (0 < self.drag <= 1):
            raise ValueError("drag must lie in (0,1]")
        for key in ("physical_noise", "agent_noise", "force_prior_sd",
                    "goal_acceleration", "goal_softening", "belief_sd"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not (0 < self.agent_prior < 1):
            raise ValueError("agent_prior must lie in (0,1)")
        return self


def _motion_arrays(x: np.ndarray, drag: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < 4:
        raise ValueError("trajectory must have shape (>=4,2)")
    if not np.isfinite(x).all():
        raise ValueError("trajectory contains nonfinite coordinates")
    v = np.diff(x, axis=0)
    acceleration_residual = v[1:] - drag * v[:-1]
    # When calculating v[t+1], the dot was located at x[t+1].
    positions_at_decision = x[1:-1]
    return acceleration_residual, positions_at_decision


def log_physical_likelihood(x: np.ndarray, cfg: Parameters = Parameters()) -> float:
    """log p(x[2:] | x[:2], physics), marginalizing a CONSTANT latent force.

    F ~ N(0, force_prior_sd**2 I_2)
    v_(t+1) = drag * v_t + F + eps_t ; eps_t ~ N(0, physical_noise**2 I_2)

    Integrating F exactly yields correlated acceleration residuals, using the
    determinant lemma and Sherman-Morrison identity (no numerical integration).
    """
    cfg.validated()
    residuals, _ = _motion_arrays(x, cfg.drag)
    n, d = residuals.shape
    sigma2 = cfg.physical_noise ** 2
    tau2 = cfg.force_prior_sd ** 2
    denom = sigma2 + n * tau2
    logdet = (n - 1) * np.log(sigma2) + np.log(denom)
    quadratic = (np.sum(residuals ** 2) / sigma2
                 - (tau2 / (sigma2 * denom))
                 * np.sum(np.sum(residuals, axis=0) ** 2))
    return float(-0.5 * (n * d * np.log(2 * np.pi) + d * logdet + quadratic))


def _belief_support(cfg: Parameters) -> tuple[np.ndarray, np.ndarray]:
    """Discrete approximate Gaussian beliefs centered on each visible target.

    Nine belief offsets represent uncertain perceived target locations. Their
    normalized weights are shared across goal hypotheses.  This is a simple
    belief-location proxy, NOT a full partially-observable planner.
    """
    offsets = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)],
                       dtype=float) * cfg.belief_sd
    logw = -0.5 * np.sum((offsets / cfg.belief_sd) ** 2, axis=1)
    logw = logw - logsumexp(logw)
    return offsets, logw


def agent_component_loglikelihoods(
        x: np.ndarray, cfg: Parameters = Parameters(),
        goals: np.ndarray = GOALS) -> tuple[np.ndarray, np.ndarray]:
    """p(trajectory | goal, private target belief) for each discrete pair.

    A desired goal g is selected from two visible targets, with a noisy belief
    b = g + offset. Agent's policy is a soft goal-directed force toward b:
        v_(t+1) = drag*v_t + alpha*(b-x_t)/sqrt(||b-x_t||^2+s^2)+eps_t
    This is a bounded, noisy action policy; increasing agent_noise is a simple
    decrease in action precision/rationality.
    """
    cfg.validated()
    residuals, positions = _motion_arrays(x, cfg.drag)
    offsets, logw = _belief_support(cfg)
    log_likes = []
    log_prior_weights = []
    for goal in np.asarray(goals, dtype=float):
        for offset, offset_logw in zip(offsets, logw):
            believed_goal = goal + offset
            displacement = believed_goal - positions
            denominator = np.sqrt(np.sum(displacement ** 2, axis=1, keepdims=True)
                                  + cfg.goal_softening ** 2)
            means = cfg.goal_acceleration * displacement / denominator
            errors = residuals - means
            n = residuals.size
            log_likes.append(-0.5 * (n * np.log(2 * np.pi * cfg.agent_noise ** 2)
                                     + np.sum(errors ** 2) / cfg.agent_noise ** 2))
            log_prior_weights.append(offset_logw - np.log(len(goals)))
    return np.asarray(log_likes), np.asarray(log_prior_weights)


def log_agent_likelihood(x: np.ndarray, cfg: Parameters = Parameters()) -> float:
    """log p(trajectory | agent), marginalizing goal AND subjective goal belief."""
    likes, prior = agent_component_loglikelihoods(x, cfg)
    return float(logsumexp(likes + prior))


def posterior_agency(logp_agent: float, logp_physics: float,
                     prior_agent: float = 0.5) -> float:
    """Bayesian mixture: P(A | trajectory) from marginal evidences and prior."""
    if not (0 < prior_agent < 1):
        raise ValueError("prior must lie in (0,1)")
    log_bayes_factor = logp_agent - logp_physics
    log_prior_odds = math.log(prior_agent) - math.log1p(-prior_agent)
    return float(expit(log_bayes_factor + log_prior_odds))


def predict(x: np.ndarray, cfg: Parameters = Parameters()) -> Dict[str, float]:
    """Return separate log evidences, Bayes factor and posterior agent probability."""
    lp = log_physical_likelihood(x, cfg)
    la = log_agent_likelihood(x, cfg)
    bf = la - lp
    return {"logp_physical": lp, "logp_agent": la,
            "log_bayes_factor": bf,
            "posterior_agent": posterior_agency(la, lp, cfg.agent_prior)}


def sensitivity(x: np.ndarray, cfg: Parameters = Parameters()) -> list[dict]:
    """Pre-specified prior/assumption variation (NOT fitted to participant data)."""
    rows = []
    for prior in (0.2, 0.5, 0.8):
        for agent_noise in (0.0018, 0.0025, 0.0038):
            for force_sd in (0.0003, 0.00065, 0.0012):
                alt = replace(cfg, agent_prior=prior,
                              agent_noise=agent_noise,
                              force_prior_sd=force_sd)
                rows.append({"agent_prior": prior, "agent_noise": agent_noise,
                             "force_prior_sd": force_sd, **predict(x, alt)})
    return rows

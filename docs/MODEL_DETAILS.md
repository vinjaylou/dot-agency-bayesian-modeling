# Explicit mathematical model specification

All trajectories contain 45 2D positions in a unit square. Two yellow stationary markers at g_1=(0.2,0.78), g_2=(0.8,0.78) are shown in **every** video. Let x_t be the blue dot position, v_t = x_t - x_(t-1) (displacement per video frame). We model *conditional* probabilities of v_2,...,v_(T-1) given x_0, x_1, so both models score identical evidence.

The baseline retains 94% of velocity per frame. Both noise standard deviations are 0.0025, and the force prior standard deviation is 0.00065. The agent uses a goal acceleration of 0.0015, softening of 0.08 and belief standard deviation of 0.055. The identity matrix I_k has k rows and columns.

## Model 1: physical object

Latent constant external force: F ~ Normal(0, tau² I_2). Its state transition is

    v_(t+1) = lambda * v_t + F + eps_t, eps_t ~ Normal(0, sigma_P² I_2)
    x_(t+1) = x_t + v_(t+1)

`lambda` is the fraction of velocity retained each frame. F is a simple steady wind. Because F is unknown, we integrate it out rather than optimizing it. For Y_t = v_(t+1) - lambda*v_t and n timesteps, its covariance per dimension is Sigma = sigma_P² I_n + tau² 1_n 1_nᵀ. The log marginal likelihood is computed analytically (matrix determinant lemma + Sherman-Morrison), tested numerically against SciPy's multivariate Gaussian. This appropriately penalizes complex physical forces rather than letting the physical model fit each trajectory for free.

## Model 2: intentional agent

Latent desired goal: G ~ Categorical(0.5,0.5) over two visible target markers. A latent subjective belief about the goal's location is B=G+delta. We approximate delta ~ Normal(0,belief_sd² I) by a normalized 3-by-3 weighted grid of nine offsets, centered on each goal, and **sum over all 18 possibilities**. The policy is:

    u_t = alpha * (B-x_t) / sqrt(||B-x_t||² + softening²)
    v_(t+1) = lambda * v_t + u_t + eps_t, eps_t ~ Normal(0,sigma_A² I)

`alpha` controls goal pursuit strength. Smaller values of `sigma_A` make the acceleration more predictable. The agent steers toward one perceived location throughout the clip. The model does not plan multiple steps ahead.

At each candidate (G,B), the Gaussian likelihood of the trajectory is computed; weighted logsumexp yields p(D|agent). The marginalization includes a discrete prior over goals and over possible noisy beliefs. For mathematical tractability, the continuous belief prior is approximated by a nine-point support; expanding this support is an optional extension.

## Model 3: Bayesian model comparison / mixture

    P(agent | D) = [P(D|agent) * pi] /
                   [P(D|agent)*pi + P(D|physical)*(1-pi)]

Log Bayes factor = log p(D|agent) - log p(D|physical). This is the evidence for **intentional motion rather than physical motion**. Positive values favor the agent model. `pi` is the explicit prior probability that the moving dot is an agent. With pi=0.5, the posterior is logistic(log Bayes factor); for other pi use logistic(log Bayes factor + logit(pi)).

## Prior and model sensitivity, pre-specified

- Agency prior: 0.2, 0.5, 0.8 (explicit prior beliefs).
- Agent noise: 0.0018, 0.0025, 0.0038 (policy precision / rationality proxy).
- Physical force SD: 0.0003, 0.00065, 0.0012 (how varied nonintentional forces are assumed to be).

Sensitivity analyses change *assumptions*, not observed animations. No hyperparameter fitting on human ratings occurs in the default analysis. The grid contains 27 parameter combinations per trajectory.

## Stimuli and controls

The 12 clips use the same landmarks and dot appearance. The renderer requests 12 frames per second for 45 positions per clip. The [stimulus selection criteria](RESEARCH_QUESTION.md#stimulus-selection) separate the generating process from the evidence assigned by the baseline model.

## Limits

A time-varying force or a spring could mimic goal pursuit. Ignoring temporal correlations in motion noise could also make posterior probabilities too extreme. The pilot measured subjective ratings from ten observers. It cannot identify each observer's prior beliefs.

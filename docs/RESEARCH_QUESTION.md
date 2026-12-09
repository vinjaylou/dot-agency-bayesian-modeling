# Research question and operational hypotheses

**Research question (specific):** How accurately does the posterior support for an intentional goal-directed motion model versus a stochastic physical-force model predict how likely observers are to perceive a moving dot as an agent? How do changes in the prior probability of agency, agent action precision, and assumed physical-force variability affect that inference, particularly for ambiguous trajectories?

**Study outcome:** for each of 12 short videos, human observer rates `P(agent)` as a 0–100 slider. The Bayesian model outputs numerical `P(agent | trajectory)` for those *identical observed positions*. Model decision = posterior > 0.5; human decision = mean rating > 50; subjective confidence proxy = distance from 50.

**H1, comparative evidence:** Animations with larger positive agent-versus-physics log Bayes factors receive larger human agency ratings than animations with negative factors. This is a testable quantitative model–human relationship, not merely "context matters".

**H2, priors:** For a fixed trajectory, raising `P(agent)` from .2 to .8 raises its posterior agency probability. The effect on the posterior probability scale is greatest for trajectories near the decision boundary; strong likelihood ratios may override even large prior shifts. This is a property of the model, *not a demonstrated human prior effect* unless individual priors are elicited or manipulated in human participants.

**H3, modeling assumptions:** Greater stochasticity in the agent's actions (lower policy precision) or greater flexibility of physical force hypotheses changes the log Bayes factor. The direction for a particular stimulus is an empirical computational result; no general monotonic performance improvement is assumed.

**Planned experimental contrasts:** 4 physical-object-generated clips, 4 intentional-agent-generated clips, and 4 additional clips **selected because the model explanations are close** (their baseline log Bayes factors are near zero). The final four are *computationally borderline*, not proven ambiguous for humans. The family is concealed from raters.

**Preanalysis commitment:** report raw number of participants; all 12 mean ratings, standard errors, per-stimulus Bayesian probabilities, decision agreement, correlation, and MAE. Inspect failures rather than optimizing the model to the test judgments. Treat N≈10–15 as an exploratory pilot. Clearly distinguish model simulations from genuine human observations.

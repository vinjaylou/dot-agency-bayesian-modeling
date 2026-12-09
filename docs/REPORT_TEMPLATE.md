# Five-page minimum writeup plan (fill in with ACTUAL results)

**Working title:** Is It Alive? Priors and Competing Bayesian Explanations of Simple Motion

> Important: This file is a report-writing scaffold, NOT a completed empirical report. Do not replace placeholders with imagined human results. Model-only and synthetic demo results must be clearly labeled as such.

## Abstract (150–200 words)

State the question, two competing generative models, 12 stimuli, the true participant count [N], the primary comparison [fill in observed values], and one key limitation. Claim no model superiority until real results exist.

## 1. Introduction and research question (~0.75 page)

People spontaneously attribute agency to minimal motion displays. How does the balance between simple physical explanations and rational-goal-directed explanations predict human agency judgments? We test whether Bayesian relative evidence for agent vs object explains reported agency, and explore whether changing priors and assumed policy precision changes those judgments. Explain how this operationalizes the research question.

## 2. Related work (~0.75 page)

Summarize Shu et al. (2021) physical-social space (physical potential forces vs goal-dependent value) and Ying et al. (2026) physics-grounded Bayesian inverse planning. Distinguish our limited one-dot two-goal experiment from their rich multi-agent scenes. Cite both and discuss use of Bayesian cognition from the course.

## 3. Computational model (~1.25 pages)

Define physical model with drag, latent constant wind F, Gaussian motion noise. State analytic integration over F. Define agent model with latent goal and subjective target belief, noisy bounded steering. Explain integrating over 2 x 9 latent goals/beliefs. Present posterior P(agent|D) and Bayes factor equation. State values of baseline parameters and explain three tested priors and two alternative model assumptions. Point to `docs/MODEL_DETAILS.md` for exact definitions.

## 4. Stimuli and human methods (~0.75 page)

Explain fixed-seed generation of 12 identically rendered short videos; 4 physical, 4 intentional, 4 intentionally ambiguous. All have same two visible goal markers. Explain recruitment [ACTUAL N], consent procedures, ages if approved/known, 0–100 rating and optional explanation, randomized order, anonymity, missing or excluded records. Explain why generating family is not identical to perceived agency label.

## 5. Results (~1+ pages)

Insert `01_stimulus_trajectories.png` and `02_log_bayes_factors.png` (model-only). Report model recovery by generation family using actual model predictions, including ambiguous trajectories. Insert `03_prior_sensitivity.png` / `04_assumption_sensitivity.png`. If actual human data: insert `05_model_vs_ratings.png` and table/figure `06_per_stimulus_comparison.png`; report actual N, correlations, MAE, disagreements. Never substitute `outputs/demo_simulated` as human observations.

## 6. Discussion and limitations (~1 page)

Interpret whether relative Bayesian support explains human visual judgments and where it fails. Discuss effect of the agent prior, policy precision, physical force assumptions; whether results support an inferential or simpler motion-cue account. Note that a physical spring/attractor could yield agent-like paths; the model assumption shapes interpretation. Discuss sample size, evidence calibration, participant individual differences, simplified beliefs, unsystematic trial effects. Describe one natural next experiment (e.g., informative baseline-prior elicitation or a physical spring alternative).

## Conclusion (~0.25 page)

Return to the research question and strongest **observed** result; avoid overstating generalization from a small exploratory pilot.

## References

Shu, T., Peng, Y., Zhu, S.-C., & Lu, H. (2021). A unified psychological space for human perception of physical and social events. *Cognitive Psychology, 128*, 101398. https://doi.org/10.1016/j.cogpsych.2021.101398

Ying, L., Huang, A. Y., Netanyahu, A., Barbu, A., Katz, B., Tenenbaum, J. B., & Shu, T. (2026). Grounding social perception in intuitive physics. *arXiv:2603.27410*. https://arxiv.org/abs/2603.27410

## Supporting material

Submit PDF report and small ZIP of critical code, analysis, figures, and data as directed by the class. Never include private identifiers and acknowledge AI use as required.

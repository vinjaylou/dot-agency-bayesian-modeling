# When Does a Moving Dot Seem Intentional?
### Bayesian Competition Between Physical and Goal-Directed Explanations

Final project for MIT 9.66 / 6.4120 — Computational Cognitive Science

[Read the full research paper (PDF)](paper/Bayesian_Agency_Perception.pdf)

This project investigates how humans distinguish intentional agency from physical motion using Bayesian model comparison, simulated trajectories, and a behavioral experiment involving 10 participants and 120 judgments.

![Model predictions vs. human judgments](figures/figure2_model_human.pdf)

## Research question

> **Do people's judgments that a moving dot is an intentional agent, rather than a physical object, track the relative Bayesian evidence of two generative motion models? And how sensitive is that inference to prior beliefs about agency and assumptions about rational goal pursuit versus external physical forces?**

This is a **course-sized simplification**, not a reproduction of the sophisticated models in Shu et al. (2021) or Ying et al. (2026). The deliverable implements three linked models, 12 controlled animations, a participant survey, real-data validation and analysis, a pre-specified sensitivity analysis, plots, and tests.

## Three models (all implemented)

1. **Physical-object generative model (`M_P`)**: inertia/drag, an unknown *constant external force* `F` (a simplified wind model), and Gaussian motion noise. We analytically marginalize over `F ~ Normal(0, tau² I)`.
2. **Intentional-agent generative model (`M_A`)**: a latent desired goal (one of two visible landmarks), a noisy subjective belief about its location, a bounded goal-directed acceleration policy, inertia, and Gaussian action noise. We marginalize over both possible goals and nine weighted possible belief offsets. Agent action-noise controls policy precision (a simplified rationality manipulation).
3. **Bayesian model-comparison model (`M_mix`)**: uses each model's **marginal trajectory likelihood** and explicit prior `P(agent)` to produce `P(agent | observed trajectory)`, directly comparable with people's 0–100 judgments. Vary prior odds `0.2,0.5,0.8`, agent action noise, and physical force prior to test sensitivity.

The four computationally borderline clips (S09–S12) were chosen to have near-zero log Bayes factors under the **fixed baseline model** before human data collection. They are not guaranteed to feel ambiguous to people; selecting them is an experimental design decision, not a validation result.

**Important:** The agent belief is a noisy private *perceived goal location*, not a full POMDP or theory-of-mind planner. The physical model includes only constant forces plus drag, not gravity, collisions, oscillators, or moving force fields. A full paper reproduction is intentionally out of scope. The first observed displacement is conditioned on and is not scored under either model.

## Quick start — Python 3.10+

```bash
# From the repository root:
python -m venv .venv
# Mac/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
pytest -q

# Generate the 12 GIFs, trajectories, survey page, prediction tables and plots
python -m motion_project.cli all

# Open survey/index.html in a browser to pilot the study.
# Each participant downloads an anonymous CSV to return to you.

# Once you have real participant CSVs, copy them into data/human/ then run:
python -m motion_project.cli analyze-human --human-dir data/human
```

Note: in PowerShell, quote `'.[test]'` normally; in bash, the same command works. Installing packages requires internet. If already in a preconfigured environment, set `PYTHONPATH=src` and run `python -m motion_project.cli ...`.

### Optional public survey hosting (GitHub Pages)

See [`docs/GITHUB_SETUP.md`](docs/GITHUB_SETUP.md). Push this repository to your own GitHub repository. Under **Settings → Pages**, choose **GitHub Actions** as the source; run the optional `Publish participant survey to GitHub Pages` workflow. It publishes **only `survey/`**, without revealing `assets/manifest.json` or the generating-condition labels. Your public participant URL will have a GitHub Pages pattern such as `https://YOURNAME.github.io/YOURREPO/`. The published survey remains **collection-free**: every participant downloads a CSV and sends it separately to you. Never assume a GitHub Pages click records a response automatically. If you have no way to collect exports, use an approved managed form instead. Check your course's research/consent guidance before distributing.

### Commands

| Command | Result |
|---|---|
| `generate` | 12 fixed-seed trajectories/GIFs plus offline anonymous survey |
| `models` | physical/agent log evidence, mixture posterior, sensitivity grid, 4 figures |
| `demo` | **synthetic data only**, to debug workflow — not participant results |
| `analyze-human --human-dir data/human` | validates genuine CSVs, creates comparisons, metrics and 6 figures |
| `all` | `generate` + `models` + `demo` (no fabricated human results) |

`outputs/models_only/` holds the model-only results; `outputs/demo_simulated/` holds example comparisons with **simulated** responses; `outputs/real_study/` is created **only if** you provide genuine human responses.

## Collecting real participants

Read [`docs/HUMAN_STUDY.md`](docs/HUMAN_STUDY.md) before recruiting. The survey is `survey/index.html`, which references GIFs in `survey/assets/`; it is fully usable offline. No data are transmitted or collected centrally. Every participant must download their result CSV and send it to the researcher through an approved channel (or complete it on the researcher's computer with a pre-agreed procedure). This avoids requiring a paid server, but does require manual collection.

- Keep participant codes anonymous; do not request names, emails, or private demographic data.
- Randomized trial order, identical display style, and visible goals in ALL animations.
- The survey records 0–100 agency rating, response time, and an optional explanation.
- Binary classification is definable as `rating > 50`: uncertain `rating = 50` is neither agent nor object.
- Don't interpret the simulation origin as the "true" psychological category: **the question is whether humans interpret it as an agent**.
- With 10–15 participants these are exploratory descriptive comparisons, not strong population claims.

## Project directory

```text
src/motion_project/
  models.py     physical model; agent model; Bayesian mixture; sensitivity
  stimuli.py    trajectory generation, rendering, survey integration
  analysis.py   validation, figures, human comparisons, simulated demonstration
  cli.py        command-line workflows
survey/
  survey_template.html    local consent + anonymized ratings + CSV exporter
  index.html              generated by `generate` (ready to open)
  assets/                 12 GIFs copied by `generate`
assets/
  manifest.json           full researcher-only metadata (NEVER show to participants)
  animations/             GIF originals
  trajectories/           sampled positions + landmarks (.npz)
data/human/               real pilot CSV files: .gitignored
 data/synthetic/           simulated demonstration CSV only
outputs/                   figures and tables (generated, .gitignored)
figures/                   figures and tables used in paper
paper/                     conference-style writeup
tests/                     numerical/marginalization/validation/end-to-end tests
docs/
  RESEARCH_QUESTION.md, HUMAN_STUDY.md, MODEL_DETAILS.md,
  REPORT_TEMPLATE.md, 24_HOUR_CHECKLIST.md, GITHUB_SETUP.md
```

## What to report

Model output is **posterior probability under a simplified model**. Human output is **self-reported agency likelihood**. Compare mean responses per stimulus to predicted posterior probabilities, Pearson/Spearman (exploratory), MAE/RMSE, response distributions, and uncertainty (SEM). Figures 1–4 show trajectories, Bayes factors, prior sensitivity, and assumption sensitivity. Figures 5–6 compare with people once genuine CSVs are supplied.

The figure `02_log_bayes_factors.png` is the cleanest evidence to quantify *which model better explains each animation and by how much*. `03_prior_sensitivity.png` directly addresses how prior beliefs influence interpretation. **Don't tune parameters or stimulus categories against participant ratings and then call the same data a held-out test.**

## Sources and novelty

- Shu, T., Peng, Y., Zhu, S.-C., & Lu, H. (2021). *A unified psychological space for human perception of physical and social events*. Cognitive Psychology, 128, 101398. https://doi.org/10.1016/j.cogpsych.2021.101398
- Ying, L., Huang, A. Y., Netanyahu, A., Barbu, A., Katz, B., Tenenbaum, J. B., & Shu, T. (2026). *Grounding social perception in intuitive physics*. arXiv:2603.27410. https://arxiv.org/abs/2603.27410

Both motivate competing explanations for sparse motion, but **the simplified equations, 12 stimuli, controlled prior comparisons, and study design here are original course-project constructions**. Consult the papers for their more sophisticated inverse planning, physical environments, and social interactions. Acknowledge AI assistance to the extent required by the course.

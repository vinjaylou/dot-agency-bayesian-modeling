# When Does a Moving Dot Seem Intentional?
### Bayesian Competition Between Physical and Goal-Directed Explanations

Final project for MIT 9.66 / 6.4120 — Computational Cognitive Science

[Research paper (PDF)](paper/Bayesian_Agency_Perception.pdf)

What makes a moving dot look like it has a goal? This Python project compares two explanations for the same motion. A dot could be pushed by a steady force, or it could be steering toward a target. In a behavioral pilot, 10 participants rated 12 animations each, yielding 120 judgments of perceived agency.

## Key findings

Across the 12 animations, the model’s probability of agency correlated moderately with the mean human rating (Pearson *r* = .439). When each was classified using a 50% threshold, they agreed on **6 of 12 clips**.

Clip S04 illustrates the gap. The model assigned a **2.5%** probability of agency, while participants gave it an average rating of **55.8%**. Motion that the model could readily explain through physical forces still looked purposeful to some observers.

<p align="center">
  <img src="figures/figure2_model_human.png"
       alt="Model predictions vs. human judgments"
       width="550">
</p>

*Figure: Each point represents one animation. Points above the diagonal indicate that participants rated the dot as more likely to be an agent than the model predicted.*

## How the models work

1. **Physical object.** Inertia, drag, a constant external force, and Gaussian noise determine motion. The model integrates over possible forces analytically.
2. **Goal-directed agent.** The agent wants to reach one of two visible landmarks and has an imperfect belief about its location. It accelerates toward that perceived location with some action noise. The model averages over both goals and nine weighted location offsets.
3. **Bayesian comparison.** The model combines the likelihood of the observed trajectory under each explanation with a prior probability of agency to estimate the posterior probability of agency. Both models condition on the first displacement.

The sensitivity analysis varied the prior probability of agency (0.2, 0.5, or 0.8), the amount of action noise, and the range of plausible physical forces. These comparisons show how assumptions change the model’s interpretation of identical motion. The study did not measure participants’ own prior beliefs.

## Study design

Participants viewed the animations in random order and rated the probability of agency from 0 to 100. The survey also recorded response time and allowed optional comments. Responses were saved locally as CSV files and returned separately.

Four clips (S09–S12) were selected before data collection because the baseline model gave nearly equal support to both explanations. Whether people also found these clips ambiguous was an empirical question. With 10 participants and 12 selected clips, the findings are exploratory.

## Quick start

Python 3.10 or later is required. The following commands run from the repository root in a virtual environment.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m motion_project.cli all
```

The `all` command generates the stimuli, model predictions, and a demonstration with simulated ratings. The [survey demo](survey/index.html) runs locally in a browser. It labels downloads `public_demo` so they cannot enter the human analysis. The synthetic demo generates 144 simulated ratings, separate from the 120 pilot judgments.

| CLI command | Result |
|---|---|
| `generate` | Generates 12 fixed-seed trajectories, GIFs, and the survey page |
| `models` | Computes model evidence, posterior probabilities, and sensitivity results in `outputs/models_only/` |
| `demo` | Runs the comparison with simulated ratings in `outputs/demo_simulated/` |
| `analyze-human --human-dir data/human` | Validates participant CSVs and writes comparisons to `outputs/real_study/` |

### Data availability

Individual participant responses are private. The public workflow reproduces model predictions and demonstrates the analysis with synthetic data. Recreating the human comparisons and paper figures requires access to the participant CSVs.

```bash
python -m motion_project.cli analyze-human --human-dir data/human
python -m motion_project.paper_figures --output-dir outputs/paper_figures
```

## Project directory

```text
src/motion_project/
  models.py              Physical and agent models, Bayesian inference, sensitivity
  stimuli.py             Trajectory generation, rendering, survey integration
  analysis.py            Data validation, human comparisons, evaluation metrics
  paper_figures.py       Publication-quality figure generation
  cli.py                 Command-line workflows

survey/
  survey_template.html   Local demo, agency ratings, and CSV export
  index.html             Generated survey demo
  assets/                12 animated stimuli

assets/
  manifest.json          Stimulus metadata and generating parameters
  animations/            Original GIF animations
  trajectories/          Sampled positions and landmarks (.npz)

data/
  synthetic/             Generated demo responses (gitignored)
  human/                 Private participant responses (gitignored)

outputs/                 Generated analysis results (gitignored)
figures/                 Publication figures and README visualization
paper/                   Final research paper
tests/                   Numerical, model, and validation tests

docs/
  GITHUB_SETUP.md        Survey deployment and regeneration
  RESEARCH_QUESTION.md   Research motivation and hypotheses
  HUMAN_STUDY.md         Experimental design and procedure
  MODEL_DETAILS.md       Mathematical formulation and assumptions
```

## References

- Shu, T., Peng, Y., Zhu, S.-C., & Lu, H. (2021). *A unified psychological space for human perception of physical and social events*. Cognitive Psychology, 128, 101398. https://doi.org/10.1016/j.cogpsych.2021.101398
- Ying, L., Huang, A. Y., Netanyahu, A., Barbu, A., Katz, B., Tenenbaum, J. B., & Shu, T. (2026). *Grounding social perception in intuitive physics*. arXiv:2603.27410. https://arxiv.org/abs/2603.27410

## Acknowledgments

ChatGPT assisted with code development, debugging, and data visualization.

# Turn this downloaded folder into your own GitHub repository

From the extracted `dot-agency-bayesian` folder:

```bash
git init
git branch -M main
git add .
git commit -m "Initial Bayesian motion model and survey"
```

Create a new empty repository on GitHub called `dot-agency-bayesian-modeling`. Then:

```bash
git remote add origin https://github.com/YOURUSERNAME/dot-agency-bayesian-modeling.git
git push -u origin main
```

To host only the participant-facing survey: in the repo's Settings → Pages choose **GitHub Actions** as the build/deployment source. Under Actions run `Publish participant survey to GitHub Pages`; it deploys `survey/` and its 12 GIFs only.

**Important:** GitHub Pages does not save submitted ratings. At the end of the survey, participants download an anonymous CSV which must be returned through your chosen, approved method. Real CSVs in `data/human/` are intentionally excluded from git, as are the generated output figures (regenerate with the CLI).

If you need centralized submission, set up an appropriate institution-approved survey backend; do not imply the provided static page already collects data remotely.

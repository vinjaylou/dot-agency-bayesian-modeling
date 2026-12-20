# Survey deployment

[The Pages workflow](../.github/workflows/pages.yml) publishes the contents of `survey/`. The deployment runs manually or after a push to `main` that changes the survey or the workflow itself. The repository's Pages source is GitHub Actions.

The demo runs in the browser. It exports a local CSV and has no remote submission endpoint. The repository is public, so visitors can also inspect the generating conditions outside the demo.

## Regeneration

`python -m motion_project.cli generate` rebuilds the animations and the static page from [the HTML template](../survey/survey_template.html). The generator injects only stimulus IDs and GIF paths. Changes to the page belong in the template because regeneration replaces `index.html`.

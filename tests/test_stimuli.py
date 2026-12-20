import json
from pathlib import Path
import numpy as np
from PIL import Image

from motion_project.stimuli import SPECS, simulate, generate, render_survey


def test_all_stimuli_in_bounds_and_reproducible():
    assert len(SPECS)==12
    assert len({s.stimulus_id for s in SPECS})==12
    for s in SPECS:
        x=simulate(s)
        assert x.shape==(45,2)
        assert x.min()>.03 and x.max()<.97
        assert np.allclose(x,simulate(s))
        assert np.linalg.norm(x[-1]-x[0])>.08


def test_end_to_end_assets(tmp_path):
    (tmp_path/'survey').mkdir()
    template=(Path(__file__).parents[1]/'survey'/'survey_template.html').read_text()
    (tmp_path/'survey'/'survey_template.html').write_text(template)
    rows=generate(tmp_path)
    render_survey(tmp_path,rows)
    assert (tmp_path/'survey'/'index.html').exists()
    html=(tmp_path/'survey'/'index.html').read_text()
    assert '"stimulus_id":"S01"' in html
    assert 'source_family' not in html # blind participants to origin
    gif=tmp_path/'survey'/'assets'/'S01.gif'
    assert gif.exists()
    with Image.open(gif) as im:
        assert im.n_frames>=40


def test_public_survey_matches_template(tmp_path):
    survey = Path(__file__).parents[1] / 'survey'
    target = tmp_path / 'survey'
    target.mkdir()
    template = survey / 'survey_template.html'
    (target / template.name).write_bytes(template.read_bytes())
    manifest = json.loads((survey.parent / 'assets' / 'manifest.json').read_text(encoding='utf-8'))
    render_survey(tmp_path, manifest)
    html = (target / 'index.html').read_text(encoding='utf-8')
    assert html == (survey / 'index.html').read_text(encoding='utf-8')
    assert "data_origin:'public_demo'" in html

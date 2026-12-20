import pandas as pd
import pytest

from motion_project.analysis import load_ratings,aggregate_ratings, _safe_correlations


def test_human_csv_validation_and_no_fabrication(tmp_path):
    p=tmp_path/'actual.csv'
    human=pd.DataFrame([
        {'participant_id':'P01','stimulus_id':'S01','agent_probability':35,'data_origin':'human'},
        {'participant_id':'P01','stimulus_id':'S02','agent_probability':80,'data_origin':'human'},
        {'participant_id':'P02','stimulus_id':'S01','agent_probability':45,'data_origin':'human'}])
    human.to_csv(p,index=False)
    ratings=load_ratings(tmp_path)
    agg=aggregate_ratings(ratings)
    assert len(ratings)==3
    assert agg.loc[agg.stimulus_id=='S01','human_mean'].iloc[0]==.4
    human.iloc[[0,0]].to_csv(p,index=False)
    with pytest.raises(ValueError,match='Duplicate'):
        load_ratings(tmp_path)
    human.iloc[[0]].assign(data_origin='SIMULATED_DO_NOT_REPORT_AS_HUMAN').to_csv(p,index=False)
    with pytest.raises(ValueError,match='Wrong data_origin'):
        load_ratings(tmp_path)


def test_missing_and_invalid_values(tmp_path):
    p=tmp_path/'a.csv'
    pd.DataFrame([{'participant_id':'P01','stimulus_id':'S01','agent_probability':102,'data_origin':'human'}]).to_csv(p,index=False)
    with pytest.raises(ValueError,match='Ratings must'):
        load_ratings(tmp_path)


def test_correlation_guard():
    assert _safe_correlations([1,1,1],[2,3,4])['pearson_r'] is None


def test_incomplete_origin_and_public_demo_are_excluded(tmp_path):
    rows = pd.DataFrame(dict(participant_id=['P01', 'P01'], stimulus_id=['S01', 'S02'],
                             agent_probability=[35, 80], data_origin=['human', None]))
    for origin in (None, 'public_demo'):
        rows.loc[1, 'data_origin'] = origin
        rows.to_csv(tmp_path / 'ratings.csv', index=False)
        with pytest.raises(ValueError, match='Wrong data_origin'):
            load_ratings(tmp_path)

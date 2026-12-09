import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp

from motion_project.models import (
    Parameters, GOALS, _motion_arrays, log_physical_likelihood,
    agent_component_loglikelihoods, log_agent_likelihood,
    posterior_agency, predict,
)


def test_physical_marginal_matches_full_covariance():
    rng=np.random.default_rng(53)
    x=np.cumsum(rng.normal(0,.015,(12,2)),axis=0)
    cfg=Parameters()
    residual,_=_motion_arrays(x,cfg.drag)
    n=len(residual)
    cov=(cfg.physical_noise**2)*np.eye(n)+(cfg.force_prior_sd**2)*np.ones((n,n))
    reference=sum(multivariate_normal(mean=np.zeros(n),cov=cov).logpdf(residual[:,j])
                  for j in range(2))
    assert np.isclose(log_physical_likelihood(x,cfg),reference,rtol=1e-10,atol=1e-9)


def test_agent_marginalization_is_normalized():
    x=np.column_stack([np.linspace(.2,.55,12),np.linspace(.25,.65,12)])
    loglik,logpriors=agent_component_loglikelihoods(x)
    assert len(loglik)==18 # 2 goals x 9 subjective belief positions
    assert np.isclose(logsumexp(logpriors),0)
    assert np.isclose(log_agent_likelihood(x),logsumexp(loglik+logpriors))


def test_model_selection_correct_prior_and_identity():
    assert np.isclose(posterior_agency(20,20,0.2),0.2)
    assert np.isclose(posterior_agency(3,2,.5),1/(1+np.exp(-1)))
    assert posterior_agency(3,2,.8)>posterior_agency(3,2,.2)


def test_robust_input_checking():
    import pytest
    with pytest.raises(ValueError):
        predict(np.zeros((2,2)))
    with pytest.raises(ValueError):
        predict(np.ones((10,2)),Parameters(agent_prior=1.0))
    with pytest.raises(ValueError):
        posterior_agency(0,0,0.0)


def test_motion_model_outputs_finite():
    x=np.column_stack([np.linspace(.2,.55,15),np.linspace(.25,.65,15)])
    m=predict(x)
    assert all(np.isfinite(v) for v in m.values())
    assert 0<=m['posterior_agent']<=1


def test_preselected_stimulus_groups_exhibit_expected_model_evidence():
    """Design-stage sanity check, NOT evidence of human perceptual classifications."""
    from motion_project.stimuli import SPECS, simulate
    by_id={s.stimulus_id: predict(simulate(s))['posterior_agent'] for s in SPECS}
    assert all(by_id[f'S{i:02d}']<.1 for i in range(1,5))
    assert all(by_id[f'S{i:02d}']>.9 for i in range(5,9))
    assert all(.4<by_id[f'S{i:02d}']<.6 for i in range(9,13))

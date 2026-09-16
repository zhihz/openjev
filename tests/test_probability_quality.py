import pytest
from scripts.summarize_probability_quality import metrics


def row(a, b, expected):
    return {'prediction':{'probabilities':{'a':a,'b':b}},'expected':expected}


def test_probability_quality_distinguishes_correctness_and_overconfidence():
    perfect = metrics([row(1,0,'a'),row(0,1,'b')])
    assert perfect['nll'] == perfect['multiclass_brier_sum'] == perfect['top_label_ece_10_equal_width_bins'] == 0
    uncertain = metrics([row(.5,.5,'a'),row(.5,.5,'b')])
    assert uncertain['nll'] == pytest.approx(.69314718056)
    assert uncertain['multiclass_brier_sum'] == pytest.approx(.5)
    assert uncertain['top_label_ece_10_equal_width_bins'] == 0
    wrong = metrics([row(1,0,'b')])
    assert wrong['multiclass_brier_sum'] == 2
    assert wrong['top_label_ece_10_equal_width_bins'] == 1
    with pytest.raises(ValueError): metrics([row(.8,.8,'b')])

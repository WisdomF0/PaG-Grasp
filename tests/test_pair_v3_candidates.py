import torch

from pag_grasp.evaluate_pair_v3_candidates import candidate_scores
from pag_grasp.evaluate_florence_box_rules import box_prior


def test_candidates_keep_baseline_and_ignore_uniform_roi_fallback():
    shape=(1,1,8,8)
    raw=torch.zeros(shape)
    roi=torch.ones(shape)
    a=torch.sigmoid(raw+.5*(roi+1e-3).log())
    q=torch.ones(shape)*.5
    score=a*q
    pred={'raw_part_logits':raw,'roi_prior':roi,'part_prob':a,'grasp_quality':q,
          'target_score':score,'sin2':torch.zeros(shape),'cos2':torch.ones(shape)}
    candidates,_=candidate_scores(pred)
    assert torch.equal(candidates['baseline'][0],score)
    for name,(value,triggered) in candidates.items():
        assert value.shape==shape and torch.isfinite(value).all()
        if name.startswith('fallback_'):
            assert not triggered and torch.equal(value,score)


def test_last_phrase_rule_keeps_all_component_boxes():
    boxes=[[10.,10.,50.,50.],[150.,150.,190.,190.],[300.,300.,340.,340.]]
    labels=['object','its handles','its handles']
    last=box_prior(boxes,labels,'last_box','cpu')
    group=box_prior(boxes,labels,'last_label_union','cpu')
    assert group.shape==(1,1,128,128)
    assert torch.all(group>=last)
    assert group[0,0,49,49]>last[0,0,49,49]

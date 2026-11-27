import torch

from d_pag_grasp.model import DPaGGrasp,AuxiliaryDepthHead
from reports.query_diagnose import candidate_data
from reports.rerank_queries import rank


def test_candidate_ranking_and_legal_fallback():
    final={'grasps':torch.tensor([[[.5,.5,.2,.1,0.],[.98,.98,.2,.1,0.]]]),
           'confidence_logits':torch.tensor([[0.,3.]])}
    source,confidence,valid,allowed,selected=candidate_data(final,(448/416,0,0))
    assert selected==0 and valid.tolist()==[True,False]
    assert source.shape==(2,5)
    record={'confidence':confidence.tolist(),'dense_score':[.2,.9],'legal':allowed.tolist()}
    assert rank(record,0)==0 and rank(record,2)==0


def test_depth_is_not_an_inference_module():
    model=DPaGGrasp()
    assert not any('depth' in name for name in model.state_dict())
    head=AuxiliaryDepthHead()
    assert any(True for _ in head.parameters())

"""Offline parity smoke; not an RTX 4090 benchmark."""
import torch
from latent_completion_energy import LatentCompletionEnergyModel

def test(seed=9):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    n,d,l,z=91,26,19,24
    h=torch.randn(n,z,requires_grad=True)
    hs=torch.randn(n,z,requires_grad=True)
    lr=torch.randn(l,z,requires_grad=True)
    x=torch.randn(n,d)
    mu=torch.randn(l,d)
    query=torch.rand(n)<0.65
    observed=torch.rand(n)<0.4
    observed=observed & ~query
    paperleaves=[([] if i%4 == 0 else [i%l,(i+3)%l]) for i in range(n)]
    colors=torch.randint(0,24,(n,))
    model=LatentCompletionEnergyModel(z,z,z,d,hidden_dim=32,gate_hidden_dim=40,reliability_hidden_dim=24,dropout=0.0,activation_checkpoint=False)
    kwargs=dict(h_ref=h,h_struct=hs,leaf_repr=lr,leaf_raw_ids=list(range(l)),mu_attr=mu,paper_x=x,query_mask=query,paper2leaves=paperleaves,use_taxonomy_candidate_mask=True,semantic_topk=8,donor_node_mask=observed,wl_colors=colors,wl_topk=4,wl_exact_color_bonus=0.2,energy_tau=0.3,chunk_size=11,max_explanations=16)
    model.eval()
    model.prefetch_candidates=False
    out0=model(**kwargs)
    loss0=out0.x_hat.square().sum()+out0.mean_entropy+out0.mean_semantic_reliability+out0.mean_wl_reliability
    grad0=torch.autograd.grad(loss0,[h,hs,lr,*model.parameters()],retain_graph=False,allow_unused=True)
    model.prefetch_candidates=True
    out1=model(**kwargs)
    loss1=out1.x_hat.square().sum()+out1.mean_entropy+out1.mean_semantic_reliability+out1.mean_wl_reliability
    grad1=torch.autograd.grad(loss1,[h,hs,lr,*model.parameters()],retain_graph=False,allow_unused=True)
    err=max((a-b).abs().max().item() for a,b in zip([out0.x_hat,out0.mean_entropy,out0.mean_semantic_reliability,out0.mean_wl_reliability],[out1.x_hat,out1.mean_entropy,out1.mean_semantic_reliability,out1.mean_wl_reliability]))
    ge=max((a-b).abs().max().item() for a,b in zip(grad0,grad1) if a is not None and b is not None)
    assert err < 2e-5 and ge < 3e-4,(err,ge)
    return {'seed':seed,'max_forward_error':err,'max_grad_error':ge}
if __name__ == '__main__':
    for seed in [1,8,23]:print(test(seed))

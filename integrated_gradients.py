import torch
from captum.attr import IntegratedGradients

def ig_attributions(model, input_tensor, target_idx=None, baseline=None):
    ig = IntegratedGradients(model)
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
    attributions, delta = ig.attribute(input_tensor, baselines=baseline, target=target_idx, return_convergence_delta=True)
    return attributions.detach().cpu().numpy(), float(delta.detach().cpu().numpy())

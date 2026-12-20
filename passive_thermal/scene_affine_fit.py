"""Fit residual column readout in a scene-conditioned affine detector model."""

import torch


def fit_scene_affine(decoded, gain, base, target, active, *, fit_gain):
    """Fit signed, bounded readout changes from soft horizontal scene constraints."""
    if decoded.size(-1) == 1:
        return decoded,gain
    count = active.sum(dim=-2,keepdim=True)
    pivot = (decoded*active).sum(dim=-2,keepdim=True)/count.clamp_min(1)
    scale = .15
    contrast = ((decoded-pivot)/scale).squeeze(1)
    feature = torch.stack((torch.ones_like(contrast),contrast if fit_gain else torch.zeros_like(contrast)),dim=-1)
    residual = (decoded.diff(dim=-1)-base.diff(dim=-1)-target).squeeze(1)
    measured = (active[...,1:] & active[...,:-1]).squeeze(1)
    robust = measured/(1+(residual*255/6).square())
    left,right = feature[:,:,:-1],feature[:,:,1:]

    def gram(first, second):
        return torch.einsum('bhwi,bhwj,bhw->bwij',first,second,robust)

    def to_columns(first, second):
        return torch.cat((first,torch.zeros_like(first[:,:1])),dim=1) + torch.cat(
            (torch.zeros_like(second[:,:1]),second),dim=1)

    off_diagonal = gram(left,right)
    diagonal = to_columns(gram(left,left),gram(right,right))
    population = robust.sum(dim=1).unsqueeze(-1)
    mass = to_columns(population,population)
    ridge = decoded.new_tensor((.32,.55))*mass + 1e-4
    inverse = torch.linalg.inv(diagonal+torch.diag_embed(ridge))
    weighted = (residual*robust).unsqueeze(-1)
    right_hand = to_columns((left*weighted).sum(dim=1),-(right*weighted).sum(dim=1))
    limits = decoded.new_tensor((4./255,.05*scale))
    estimate = torch.zeros_like(right_hand)
    for _ in range(14):
        from_next = (off_diagonal@estimate[:,1:].unsqueeze(-1)).squeeze(-1)
        from_previous = (off_diagonal.transpose(-2,-1)@estimate[:,:-1].unsqueeze(-1)).squeeze(-1)
        source = right_hand+to_columns(from_next,from_previous)
        step = (inverse@source.unsqueeze(-1)).squeeze(-1).clamp(-limits,limits)
        estimate = torch.lerp(estimate,step,.72)
    shift,stretch = (part[:,None,None,:] for part in estimate.unbind(dim=-1))
    relative_change = stretch/scale
    return decoded+(decoded-pivot)*relative_change+shift,gain/(1+relative_change)

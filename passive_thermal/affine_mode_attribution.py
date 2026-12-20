"""Development-only metric attribution within the feasible correction segment."""

import numpy as np
import torch
from torch.nn import functional as F


NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)
MODE_NAMES = ('column_offset', 'column_gain', 'orthogonal_structure')


def split_affine_modes(delta, scene, support):
    """Split a supported correction into the two affine modes and their complement."""
    count = support.sum(dim=-2,keepdim=True).clamp_min(1)
    constant = ((delta*support).sum(dim=-2,keepdim=True)/count)*support
    center = (scene*support).sum(dim=-2,keepdim=True)/count
    contrast = (scene-center)*support
    energy = contrast.square().sum(dim=-2,keepdim=True)
    measured = ((delta-constant)*contrast).sum(dim=-2,keepdim=True)
    gain = contrast*(measured/energy.clamp_min(torch.finfo(delta.dtype).eps))
    detail = delta*support-constant-gain
    return constant,gain,detail


@torch.no_grad()
def attribute_affine_segment(start, end, truth, support, kernel):
    """Integrate directional SSIM change along a convex combination of guarded images."""
    start,end,truth = (image.clamp(0,1).double() for image in (start,end,truth))
    delta = end-start
    if not torch.equal(delta[~support],torch.zeros_like(delta[~support])):
        raise ValueError('Attribution endpoints differ on fixed pixels')
    parts = torch.cat(split_affine_modes(delta,truth,support),dim=0)
    horizontal,vertical = kernel.double().sum(-2,keepdim=True),kernel.double().sum(-1,keepdim=True)

    def blur(image):
        return F.conv2d(F.conv2d(image,horizontal,padding=(0,5)),vertical,padding=(5,0))

    a,da,b,p = (blur(image) for image in (start,delta,truth,parts))
    a2,ad,d2 = (blur(image) for image in (start.square(),start*delta,delta.square()))
    ab,db,b2 = (blur(image) for image in (start*truth,delta*truth,truth.square()))
    pa,pd,pb = (blur(parts*image) for image in (start,delta,truth))
    vc = b2-b.square()

    def factors(fraction):
        mean = a+fraction*da
        variance = a2+2*fraction*ad+fraction**2*d2-mean.square()
        cov = ab+fraction*db-mean*b
        luminance_denominator = mean.square()+b.square()+.01**2
        structure_denominator = (variance+vc+.03**2).clamp_min(1e-6)
        light = (2*mean*b+.01**2)/luminance_denominator
        structure = (2*cov+.03**2)/structure_denominator
        return mean,light,structure,luminance_denominator,structure_denominator

    shares = torch.zeros(3,device=start.device,dtype=start.dtype)
    for point,weight in zip(NODES,WEIGHTS,strict=True):
        fraction = (float(point)+1)*.5
        mean,light,structure,ld,sd = factors(fraction)
        light_direction = 2*p*(b-mean*light)/ld
        cov_direction = pb-p*b
        var_direction = pa+fraction*pd-p*mean
        structure_direction = 2*(cov_direction-structure*var_direction)/sd
        shares += .5*float(weight)*(light_direction*structure+structure_direction*light).mean(dim=(1,2,3))
    initial,final = factors(0.),factors(1.)
    ssim_change = float((final[1]*final[2]-initial[1]*initial[2]).mean())
    mse_shares = ((2*truth-start-end)*parts).mean(dim=(1,2,3))*255**2
    mse_reduction = float(((truth-start).square()-(truth-end).square()).mean()*255**2)
    if abs(float(shares.sum())-ssim_change)>2e-7 or abs(float(mse_shares.sum())-mse_reduction)>1e-8:
        raise RuntimeError('Affine-mode metric attribution failed closure')
    return {'ssim_delta':ssim_change,'mse_reduction_dn2':mse_reduction,'modes':{
        name:{'ssim_delta':float(s),'mse_reduction_dn2':float(m)}
        for name,s,m in zip(MODE_NAMES,shares,mse_shares,strict=True)}}

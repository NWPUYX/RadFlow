"""Train the standalone observation inversion on audited public source images."""

from pathlib import Path

import numpy as np
import torch

from .author_training import samples
from .column_correction import digest, load_development, quantize, window
from .native_detail_study import ssim_factors
from .scene_reference import long_columns


def degrade(clean, rng, limit, case):
    count, _, _, width = clean.shape
    shape = (count,4,width)
    raw = rng.normal(size=shape)*rng.uniform(.01,limit,(count,4,1))
    values = torch.as_tensor(raw,device=clean.device,dtype=clean.dtype)
    offset,gain,second,third = (value[:,None,None] for value in values.unbind(1))
    if case == 'additive':
        gain = torch.zeros_like(gain)
    elif case == 'broad':
        gain = gain+second.square()+third.pow(3)
    return quantize(clean*(1+gain)+offset), offset, gain


def train_physical(model,development,cfg):
    device = cfg['device']
    base = load_development(development,'train',device)
    manifest = Path(cfg['author_training_manifest'])
    if digest(manifest) != cfg['author_training_manifest_sha256']:
        raise ValueError('Audited author training data changed')
    pool = torch.cat((base,samples(manifest,cfg['author_supplement_count'],cfg['seed'],device)))
    optimizer = torch.optim.AdamW(model.inversion.parameters(),lr=cfg['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs'],eta_min=cfg['learning_rate']*.12)
    rng = np.random.default_rng(cfg['seed'])
    kernel = window(device)
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses=[]
        for _ in range(cfg.get('passes',1)):
            order=torch.from_numpy(rng.permutation(len(pool))).to(device)
            for ids in order.split(cfg['batch_size']):
                clean=pool.index_select(0,ids)
                if rng.random()<.5:
                    clean=clean.flip((-1,))
                if rng.random()<.25:
                    clean=clean.flip((-2,))
                shape=(len(clean),1,1,1)
                gain=torch.as_tensor(rng.uniform(.80,1.20,shape),device=device,dtype=clean.dtype)
                shift=torch.as_tensor(rng.uniform(-.045,.045,shape),device=device,dtype=clean.dtype)
                clean=(clean*gain+shift).clamp(0,1)
                mode=rng.choice(('additive','mixed','broad'),p=(.23,.48,.29))
                measured,target_bias,target_gain=degrade(clean,rng,.15 if mode=='broad' else .08,mode)
                image,_,bias,gain=model.inversion(measured)
                error = image-clean
                spectral = long_columns(error.mean(-2,keepdim=True)).square().mean()
                l,c = ssim_factors(image,clean,kernel)
                measurement=((1+gain)*image+bias).clamp(0,1)
                reconstruction = error.square().mean() + .75*spectral + .007*(1-(l*c).mean())
                sensor = (bias-target_bias).square().mean() + .22*(gain-target_gain).square().mean()
                fidelity = (measurement-measured).square().mean()
                loss = reconstruction + .23*sensor + .20*fidelity
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.inversion.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
        scheduler.step()
        print(f'RF16 independent inversion {epoch}/{cfg["epochs"]} loss {np.mean(losses):.7f}',flush=True)
        yield epoch


@torch.no_grad()
def inspect_inversion(model,panel,device):
    from .column_mean_study import radiometric_components
    from .public_destripe import scores
    kernel = window(device)
    result = {}
    for seed,batch in panel.items():
        source = {}
        for clean,observed,_,prior,*_ in batch['case1']:
            clean,observed,prior=(value.to(device) for value in (clean,observed,prior))
            image,affine,*_ = model.inversion(observed)
            for label,value in (('standalone',image),('affine_only',affine),('rf14',prior)):
                values = {**scores(value.clamp(0,1),clean,kernel), **radiometric_components(value,clean,spectrum=True)}
                source.setdefault(label,[]).append(values)
        result[str(seed)] = {label:{key:float(np.mean([row[key] for row in rows])) for key in rows[0]}
                             for label,rows in source.items()}
    return result

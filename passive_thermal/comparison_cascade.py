"""Evaluate one locked segmenter on identical raw and restored thermal inputs."""

import torch
from torch.nn import functional as F

from .column_correction import digest
from .comparison_restoration import RF19, make_model
from .comparison_segmentation import make_segmentation, rows_for, segmentation_scores
from .native_detail_study import example, frozen
from .study import load, save


def cascade_preprocessor(run, name):
    if name=="original":
        preprocess=None
    elif name=="projection":
        def preprocess(image):
            return image-image.mean(-2,keepdim=True)-image.mean(-1,keepdim=True)+2*image.mean((-2,-1),keepdim=True)
    elif name=="ascnet":
        model=make_model("ascnet",run/"assets").cuda().eval()

        def preprocess(image):
            h,w=image.shape[-2:]
            padded=F.pad(image.clamp(0,1),(0,(-w)%16,0,(-h)%16),mode="replicate")
            with torch.autocast("cuda",enabled=False):
                return model(padded.float()).clamp(0,1)[...,:h,:w]
    elif name=="radflow_rf19":
        root=RF19/"rounds/r05"
        saved=load(root/"decision_metrics.json")
        if digest(root/"weights/mean.pt")!=saved["sha256"]:
            raise ValueError("The RF19 reference checkpoint changed.")
        state=torch.load(root/"weights/mean.pt",map_location="cpu",weights_only=True)
        model,bias,_,_=frozen(RF19,state["config"])
        model.load_state_dict(state["state"],strict=True)
        model.eval()
        option=saved["option"]

        def preprocess(image):
            h,w=image.shape[-2:]
            padded=F.pad(image.clamp(0,1),(0,(-w)%16,0,(-h)%16),mode="replicate")
            values=[]
            with torch.autocast("cuda",enabled=False):
                for raw in padded.float().split(1):
                    _,_,baseline,prior,_,support=example(model,bias,raw,raw)
                    restored=model(raw,baseline,prior,support,option["strength"],option["kind"])
                    values.append(restored.clamp(0,1)[...,:h,:w])
            return torch.cat(values)
    else:
        raise ValueError(f"Unsupported cascade: {name}")
    return preprocess


def evaluate_cascade(run, job, settings, out):
    dataset=job["dataset"]
    manifest,tests=rows_for(dataset,"test")
    root=run/"jobs"/f"segformer_b0-{dataset}"
    choice=load(root/"selected.json")
    if digest(root/"selected.pt")!=choice["sha256"]:
        raise ValueError("The common frozen segmentation checkpoint changed.")
    segmenter=make_segmentation("segformer_b0",run/"assets",manifest.classes).cuda()
    segmenter.load_state_dict(torch.load(root/"selected.pt",map_location="cpu",weights_only=True))
    preprocess=cascade_preprocessor(run, job["model"])
    result=segmentation_scores(segmenter,tests,manifest.classes,out,settings["segmentation_conditions"],
                               preprocessor=preprocess)
    save(out/"metrics.json",result)

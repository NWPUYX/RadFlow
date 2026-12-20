"""Score a preselected unified bundle with the fixed paper comparison protocols."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import traceback

import torch
from torch import nn

from .column_correction import digest
from .comparison_restoration import score_restoration
from .comparison_segmentation import rows_for, segmentation_scores
from .study import load, save
from .unified_inference import load_unified
from .unified_study import COMPARISON, DATASETS, common_segmenter, state


class ThermalLabelReadout(nn.Module):
    def __init__(self, pipeline, dataset):
        super().__init__()
        self.pipeline = pipeline
        self.dataset = dataset

    def forward(self, raw):
        return self.pipeline(raw, self.dataset)[1]


def evaluate(selection_path, output):
    selection = load(selection_path)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    weight = Path(selection["checkpoint"])
    if not weight.is_absolute():
        weight = selection_path.resolve().parent / weight
    sha = selection["checkpoint_sha256"]
    output.mkdir(parents=True, exist_ok=True)
    paper = load(COMPARISON / "config.json")
    torch.manual_seed(paper["seed"])
    result = {"checkpoint_sha256": sha, "selection_sha256": digest(selection_path),
              "baseline_protocol_sha256": digest(COMPARISON / "config.json"),
              "segmentation": {}, "frozen_cascade": {}}
    if (output / "provenance.json").exists():
        previous = load(output / "provenance.json")
        if any(previous[name] != result[name] for name in result if not isinstance(result[name], dict)):
            raise ValueError("Official output is reserved for a different frozen selection.")
    save(output / "provenance.json", result)
    state(output, "loading_frozen_checkpoint")
    pipeline = load_unified(weight, sha, "cuda")
    state(output, "evaluating_official_restoration")
    restoration = output / "restoration"
    restoration.mkdir(exist_ok=True)
    result["restoration"] = score_restoration("radflow_unified", pipeline, restoration)
    for dataset in DATASETS:
        state(output, "evaluating_official_segmentation", dataset=dataset)
        manifest, rows = rows_for(dataset, "test")
        if len(rows) != paper["test_frames"][dataset]:
            raise ValueError(f"Unexpected official test size for {dataset}.")
        folder = output / f"segmentation-{dataset}"
        folder.mkdir(exist_ok=True)
        branch = ThermalLabelReadout(pipeline, dataset)
        result["segmentation"][dataset] = segmentation_scores(
            branch, rows, manifest.classes, folder, paper["segmentation_conditions"])
        save(folder / "metrics.json", result["segmentation"][dataset])
        if dataset in ("mfnet", "soda"):
            state(output, "evaluating_official_frozen_cascade", dataset=dataset)
            common, common_sha = common_segmenter(dataset, manifest.classes)
            folder = output / f"cascade-{dataset}"
            folder.mkdir(exist_ok=True)
            metrics = segmentation_scores(common, rows, manifest.classes, folder,
                                           paper["segmentation_conditions"], preprocessor=pipeline)
            result["frozen_cascade"][dataset] = {"frozen_segmenter_sha256": common_sha, "metrics": metrics}
            save(folder / "metrics.json", result["frozen_cascade"][dataset])
        torch.cuda.empty_cache()
    result["status"] = "complete"
    save(output / "summary.json", result)
    state(output, "complete", kind="official_frozen_version")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="Frozen selection with checkpoint and checkpoint_sha256.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--save-log", action="store_true")
    args = parser.parse_args()
    if args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    output = args.output.resolve()
    if not args.save_log:
        evaluate(args.selection, output)
        return
    log = output / "logs" / "inference.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            evaluate(args.selection, output)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()

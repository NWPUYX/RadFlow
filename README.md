# RadFlow

Source for **RadFlow: Row and Column Bias Correction for Single-Frame Thermal Infrared Segmentation** (RF135).

RadFlow estimates scene profiles removed by centered row and column projection. The correction stage can retain the observed image or use a corrected candidate. The semantic stage reviews proposed label changes using a second expert's margin on the same ordered label pair.

## Check the implementation on CPU

Use a clean Python environment with a compatible PyTorch and torchvision pair. Run these commands from the repository root.

    python -m pip install -r requirements.txt
    python check.py

The test uses synthetic tensors to verify invariance to centered additive offsets before clipping, projection idempotence and the directed expert margin. It checks that a verifier cannot introduce a third label. It does not reproduce benchmark scores.

## Source map

All paths below are relative to passive_thermal/.

| File | Role |
| --- | --- |
| unified_radflow.py | Axis terms, centered projection and reconstruction |
| routed_radflow.py | Selection among radiometric candidates |
| unified_inference.py | Restore the saved architecture and check dependency hashes |
| semantic_cross_expert_evidence.py | Evaluate the proposed change with the verifying expert |
| semantic_cross_expert_evidence_study.py | Fit and validate the last calibration stage on a frozen parent |
| semantic_candidate_risk.py | Bound the expected harm of a candidate label |
| unified_official.py | Run the frozen model on the benchmark inputs |

## Reproduction boundary

This is a source release. The two JSON files under runs/ identify the calibration settings and the selected checkpoint digest. Earlier modules are retained because the checkpoint loader and training code import them. They do not all run on a single forward pass. The selection file names one checkpoint for all domains.

The archived full evaluation requires additional assets. These include the RF135 unified checkpoint, the bias and affine proposal checkpoints and decision metadata, the MiT initializations, the trained expert checkpoints and their upstream packages, and the matched split and noise manifests. The loader validates file hashes. Preserve original bytes and line endings. Dataset images, trained parameters, external model repositories and private run directories are excluded. Standalone DINR and TINN comparison branches are outside this release.

The historical command below requires that archive, including the MFNet thermal, SODA, FMB and ASCNet INFRARED inputs. It cannot be run from the source checkout alone.

    python -m passive_thermal.unified_official runs/RF135-official-20261214/selection.json evaluation

The calibration entry point expects a trained parent, disjoint fit and validation partitions, and the panels named in the calibration configuration. Run it only in a separate working copy with the corresponding training assets.

    python -m passive_thermal.semantic_cross_expert_evidence_study fit runs/RF135-cross-expert-evidence-20261214

The correction results depend on the measurement model. Centered projection cancels zero-mean additive offsets in an unclipped image. It does not identify a global intensity shift or undo saturation.


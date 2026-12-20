"""Load one frozen RadFlow bundle and expose its shared correction operator."""

from math import isfinite
from pathlib import Path

import torch
from torch import nn

from .axis_frequency import retained_output
from .column_correction import digest
from .comparison_restoration import RF06, RF19
from .routed_radflow import RoutedRadFlow
from .shared_thermal_encoder import MIT_B5, replace_semantic_encoder
from .unified_radflow import UnifiedRadFlow, propose, reference


class RadFlowInference(nn.Module):
    def __init__(self, candidate, restorer, bias, option, spectral_sigma=None):
        super().__init__()
        self.candidate = candidate
        self.restorer = restorer
        self.bias = bias
        self.option = option
        self.spectral_sigma = spectral_sigma

    def forward(self, raw, dataset=None):
        with torch.autocast(raw.device.type, enabled=False):
            prior = propose(raw, self.restorer, self.bias, self.option)
            corrected = (self.candidate(raw, prior) if self.spectral_sigma is None else
                         retained_output(self.candidate, raw.float(), prior, self.spectral_sigma))
        if dataset is None:
            return corrected
        return corrected, self.candidate.segment(corrected, dataset)


def load_unified(checkpoint, expected_sha256, device):
    if digest(checkpoint) != expected_sha256:
        raise ValueError("Frozen unified checkpoint digest changed.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    provenance = saved["provenance"]
    encoder = RF06 / "initial/mit-b0.pth"
    routed = saved.get("architecture") == "routed"
    shared_source = Path(__file__).with_name("unified_radflow.py")
    source = Path(__file__).with_name("routed_radflow.py") if routed else shared_source
    if (digest(encoder) != provenance["encoder_sha256"] or
            digest(source) != provenance["model_source_sha256"] or
            digest(RF19 / "rounds/r05/weights/mean.pt") != provenance["rf19_sha256"]):
        raise ValueError("Unified model implementation or dependencies changed.")
    if routed and digest(shared_source) != provenance["shared_model_source_sha256"]:
        raise ValueError("Shared thermal representation implementation changed.")
    model_type = RoutedRadFlow if routed else UnifiedRadFlow
    candidate = model_type(saved["class_counts"], encoder)
    semantic_architecture = saved.get("semantic_architecture", "mit_b0")
    if semantic_architecture == "mit_b5":
        encoder_source = source.with_name("shared_thermal_encoder.py")
        blocks_source = source.with_name("segformer.py")
        if (digest(MIT_B5) != provenance["semantic_encoder_sha256"] or
                digest(encoder_source) != provenance["semantic_architecture_source_sha256"] or
                digest(blocks_source) != provenance["semantic_blocks_source_sha256"]):
            raise ValueError("Frozen semantic representation provenance changed.")
        replace_semantic_encoder(candidate, saved["class_counts"], pretrained=False)
    elif semantic_architecture != "mit_b0":
        raise ValueError(f"Unknown semantic architecture: {semantic_architecture}")
    candidate.load_state_dict(saved["candidate"], strict=True)
    if "semantic_fusion_moments" in saved:
        from .semantic_domain_normalization import attach_fusion_moments

        dependencies = ("semantic_domain_normalization.py", "native_thermal_alignment.py")
        if ({name: digest(source.with_name(name)) for name in dependencies} !=
                provenance["semantic_fusion_moments_sources"]):
            raise ValueError("Frozen domain normalization implementation changed.")
        attach_fusion_moments(candidate, saved["semantic_fusion_moments"])
    if "semantic_domain_adapters" in saved:
        from .semantic_domain_adapter import attach_semantic_adapters

        adapters = saved["semantic_domain_adapters"]
        if (type(adapters["scoped"]) is not bool or
                digest(source.with_name("semantic_domain_adapter.py")) != provenance["semantic_domain_adapter_sha256"]):
            raise ValueError("Frozen semantic adapter configuration changed.")
        attach_semantic_adapters(candidate, adapters["scoped"], adapters["tensors"])
    if "semantic_local_contrast" in saved:
        from .semantic_local_contrast import attach_local_contrast

        if ("edge_gradient_revision" not in saved or
                digest(source.with_name("semantic_local_contrast.py")) != provenance["semantic_local_contrast_sha256"]):
            raise ValueError("Frozen semantic local contrast configuration changed.")
        attach_local_contrast(candidate, saved["semantic_local_contrast"])
    restorer, bias, option, _, inputs = reference(device)
    if option != saved["rf19_option"] or inputs["bias_sha256"] != provenance["bias_sha256"]:
        raise ValueError("Frozen correction configuration differs from the bundle.")
    restorer.load_state_dict(saved["proposal"], strict=True)
    bias.load_state_dict(saved["bias"], strict=True)
    sigma = saved.get("spectral_sigma")
    if sigma is not None:
        axis_source = source.with_name("axis_frequency.py")
        if not routed or not isinstance(sigma, int) or sigma <= 0 or digest(axis_source) != provenance["axis_source_sha256"]:
            raise ValueError("Frozen spectral correction configuration changed.")
    pipeline = RadFlowInference(candidate, restorer, bias, option, sigma)
    if "axis_refiner" in saved:
        from .axis_refinement import GUARD_SOURCES, AxisResidualRefiner, RefinedRadFlow

        if not routed or sigma is None or digest(source.with_name("axis_refinement.py")) != provenance["axis_refinement_source_sha256"]:
            raise ValueError("Frozen residual refinement implementation changed.")
        if {name: digest(source.with_name(name)) for name in GUARD_SOURCES} != provenance["axis_guard_dependencies"]:
            raise ValueError("Frozen additive guard implementation changed.")
        refiner = AxisResidualRefiner()
        refiner.load_state_dict(saved["axis_refiner"], strict=True)
        pipeline = RefinedRadFlow(pipeline, refiner)
    if "row_refiner" in saved:
        from .row_refinement import RowRefinedRadFlow

        if "axis_refiner" not in saved or digest(source.with_name("row_refinement.py")) != provenance["row_refinement_source_sha256"]:
            raise ValueError("Frozen row refinement implementation changed.")
        row_refiner = AxisResidualRefiner()
        row_refiner.load_state_dict(saved["row_refiner"], strict=True)
        pipeline = RowRefinedRadFlow(pipeline, row_refiner)
    if "gradient_row_strength" in saved:
        from .gradient_row import GradientRowRadFlow

        strength = saved["gradient_row_strength"]
        if ("row_refiner" not in saved or not 0 < strength <= 1 or
                {name: digest(source.with_name(name)) for name in ("gradient_row.py", "gradient_row_study.py")}
                != provenance["gradient_row_sources"]):
            raise ValueError("Frozen gradient-row correction configuration changed.")
        pipeline = GradientRowRadFlow(pipeline, strength)
    if "additive_evidence_threshold" in saved:
        from .evidence_radflow import EvidenceGatedRadFlow

        threshold = saved["additive_evidence_threshold"]
        if ("gradient_row_strength" not in saved or not isinstance(threshold, (int, float)) or
                not isfinite(threshold) or threshold < 0 or
                {name: digest(source.with_name(name)) for name in ("additive_evidence.py", "evidence_radflow.py")}
                != provenance["additive_evidence_sources"]):
            raise ValueError("Frozen additive-evidence gate configuration changed.")
        pipeline = EvidenceGatedRadFlow(pipeline.row, pipeline.strength, threshold)
    if "column_gradient" in saved:
        from .bidirectional_radflow import BidirectionalRadFlow

        if ("additive_evidence_threshold" not in saved or saved["column_gradient"] != "transpose_row_v1" or
                digest(source.with_name("bidirectional_radflow.py")) != provenance["bidirectional_source_sha256"]):
            raise ValueError("Frozen column gradient implementation changed.")
        pipeline = BidirectionalRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold)
    if "censored_recovery" in saved:
        from .censor_aware_radflow import CensorAwareRadFlow

        if ("column_gradient" not in saved or saved["censored_recovery"] != "dominant_axis_v1" or
                {name: digest(source.with_name(name)) for name in ("censor_aware_radflow.py", "censored_recovery.py")}
                != provenance["censored_recovery_sources"]):
            raise ValueError("Frozen saturated-pixel recovery implementation changed.")
        pipeline = CensorAwareRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold)
    if "weak_recovery_threshold" in saved:
        from .weak_aware_radflow import WeakAwareRadFlow

        threshold = saved["weak_recovery_threshold"]
        if ("censored_recovery" not in saved or not isinstance(threshold, (int, float)) or
                not isfinite(threshold) or threshold <= 0 or
                {name: digest(source.with_name(name)) for name in ("weak_aware_radflow.py", "weak_additive.py")}
                != provenance["weak_recovery_sources"]):
            raise ValueError("Frozen weak recovery implementation changed.")
        pipeline = WeakAwareRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold, threshold)
    if "adaptive_column_revision" in saved:
        from .adaptive_column_radflow import AdaptiveColumnRadFlow, ADAPTIVE_COLUMN_SOURCES

        if ("weak_recovery_threshold" not in saved or saved["adaptive_column_revision"] != "severity_200_v1" or
                {name: digest(source.with_name(name)) for name in ADAPTIVE_COLUMN_SOURCES}
                != provenance["adaptive_column_sources"]):
            raise ValueError("Frozen severity-adjusted correction changed.")
        pipeline = AdaptiveColumnRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold, pipeline.weak_threshold)
    if "long_column_refiner" in saved:
        from .long_column_radflow import LongColumnRadFlow, LongColumnRefiner

        if ("adaptive_column_revision" not in saved or
                digest(source.with_name("long_column_radflow.py")) != provenance["long_column_source_sha256"]):
            raise ValueError("Frozen long-column residual implementation changed.")
        refiner = LongColumnRefiner()
        refiner.load_state_dict(saved["long_column_refiner"], strict=True)
        pipeline = LongColumnRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold, pipeline.weak_threshold,
                                     refiner)
    if "weak_crossfit_revision" in saved:
        from .weak_crossfit_radflow import WeakCrossfitRadFlow

        if ("long_column_refiner" not in saved or saved["weak_crossfit_revision"] != "held_band_quartile_v1" or
                digest(source.with_name("weak_crossfit_radflow.py")) != provenance["weak_crossfit_source_sha256"]):
            raise ValueError("Frozen held-band weak-correction implementation changed.")
        pipeline = WeakCrossfitRadFlow(pipeline.row, pipeline.strength, pipeline.evidence_threshold,
                                     pipeline.weak_threshold, pipeline.long_column)
    if "joint_axis_refiner" in saved:
        from .joint_axis_radflow import JointAxisRadFlow, JointAxisRefiner

        if ("weak_crossfit_revision" not in saved or saved.get("joint_axis_revision") != "shared_bounded_v1" or
                digest(source.with_name("joint_axis_radflow.py")) != provenance["joint_axis_source_sha256"]):
            raise ValueError("Frozen joint-axis correction implementation changed.")
        refiner = JointAxisRefiner()
        refiner.load_state_dict(saved["joint_axis_refiner"], strict=True)
        pipeline = JointAxisRadFlow(pipeline, refiner)
    if "joint_axis_multiplier" in saved:
        from .joint_axis_dose_radflow import JointAxisDoseRadFlow

        gain = saved["joint_axis_multiplier"]
        if ("joint_axis_refiner" not in saved or type(gain) not in (int, float) or not 0 <= gain <= 1.5 or
                digest(source.with_name("joint_axis_dose_radflow.py")) != provenance["joint_axis_dose_source_sha256"]):
            raise ValueError("Frozen joint-axis strength changed.")
        pipeline = JointAxisDoseRadFlow(pipeline, gain)
    if "edge_projection_amount" in saved:
        from .edge_projection_radflow import EdgeProjectionRadFlow

        amount = saved["edge_projection_amount"]
        if ("joint_axis_multiplier" not in saved or type(amount) not in (int, float) or not 0 <= amount <= 1 or
                digest(source.with_name("edge_projection_radflow.py")) != provenance["edge_projection_source_sha256"]):
            raise ValueError("Frozen vertical-edge risk projection changed.")
        pipeline = EdgeProjectionRadFlow(pipeline, amount)
    if "semantic_context_amount" in saved:
        from .semantic_context_radflow import SemanticContextRadFlow

        fraction = saved["semantic_context_amount"]
        if ("edge_projection_amount" not in saved or type(fraction) not in (int, float) or not 0 <= fraction <= 1 or
                digest(source.with_name("semantic_context_radflow.py")) != provenance["semantic_context_source_sha256"]):
            raise ValueError("Frozen crop-context inference changed.")
        pipeline = SemanticContextRadFlow(pipeline, fraction)
    if "edge_gradient_revision" in saved:
        from .edge_gradient_radflow import EdgeGradientRadFlow

        if ("semantic_context_amount" not in saved or saved["edge_gradient_revision"] != "common_shift_v1" or
                digest(source.with_name("edge_gradient_radflow.py")) != provenance["edge_gradient_source_sha256"]):
            raise ValueError("Frozen vertical-edge common shift changed.")
        pipeline = EdgeGradientRadFlow(pipeline)
    if "unbounded_edge_amount" in saved:
        from .unbounded_edge_radflow import UnboundedEdgeRadFlow

        amount = saved["unbounded_edge_amount"]
        if ("edge_gradient_revision" not in saved or type(amount) not in (int, float) or not 0 < amount <= 1 or
                digest(source.with_name("unbounded_edge_radflow.py")) != provenance["unbounded_edge_source_sha256"]):
            raise ValueError("Frozen unbounded edge guard changed.")
        pipeline = UnboundedEdgeRadFlow(pipeline, amount)
    if "unbounded_edge_floor_dn" in saved:
        from .unbounded_edge_coherence import PREVIOUS_FLOOR, UnboundedEdgeCoherenceRadFlow

        floor = saved["unbounded_edge_floor_dn"]
        if ("unbounded_edge_amount" not in saved or type(floor) not in (float, int) or not 0 < floor < PREVIOUS_FLOOR or
                digest(source.with_name("unbounded_edge_coherence.py")) != provenance["unbounded_edge_coherence_sha256"]):
            raise ValueError("Frozen unbounded edge coherence setting changed.")
        pipeline = UnboundedEdgeCoherenceRadFlow(pipeline, floor)
    if "semantic_presence" in saved:
        from .semantic_presence_radflow import SemanticPresenceRadFlow

        value = saved["semantic_presence"]
        amount = value["amount"]
        tables = value["tables"]
        if ("edge_gradient_revision" not in saved or type(amount) not in (int, float) or not 0 < amount <= 1 or
                set(tables) != set(saved["class_counts"]) or
                digest(source.with_name("semantic_presence_radflow.py")) != provenance["semantic_presence_source_sha256"]):
            raise ValueError("Frozen thermal class presence calibration changed.")
        for name, count in saved["class_counts"].items():
            table = tables[name]
            if ({key: tuple(value.shape) for key, value in table.items()} !=
                    {"center": (count, 4), "scale": (count, 4), "weight": (count, 4),
                     "intercept": (count,), "prior": (count,), "supported": (count,)} or
                    not all(value.isfinite().all() for value in table.values()) or
                    not (table["scale"] > 0).all() or not ((table["prior"] > 0) & (table["prior"] < 1)).all()):
                raise ValueError(f"Invalid class presence table for {name}.")
        pipeline = SemanticPresenceRadFlow(pipeline, tables, amount)
    if "semantic_scene_presence" in saved:
        from .semantic_scene_context import SemanticScenePresenceRadFlow

        value = saved["semantic_scene_presence"]
        amount, tables = value["amount"], value["tables"]
        if ("edge_gradient_revision" not in saved or type(amount) not in (int, float) or not 0 < amount <= 1 or
                set(tables) != set(saved["class_counts"]) or
                digest(source.with_name("semantic_scene_context.py")) != provenance["semantic_scene_source_sha256"]):
            raise ValueError("Frozen thermal scene presence calibration changed.")
        width = 2 * candidate.backbone.projections[-1].in_channels
        for name, count in saved["class_counts"].items():
            table = tables[name]
            rank = table["projection"].shape[-1]
            if (not 1 <= rank <= width or
                    {key: tuple(value.shape) for key, value in table.items()} !=
                    {"center": (width,), "scale": (width,), "projection": (width, rank),
                     "weight": (rank, count), "intercept": (count,), "prior": (count,), "supported": (count,)} or
                    not all(value.isfinite().all() for value in table.values()) or
                    not (table["scale"] > 0).all() or not ((table["prior"] > 0) & (table["prior"] < 1)).all()):
                raise ValueError(f"Invalid scene presence table for {name}.")
        pipeline = SemanticScenePresenceRadFlow(pipeline, tables, amount)
    if "semantic_reflection_amount" in saved:
        from .semantic_reflection_radflow import SemanticReflectionRadFlow

        amount = saved["semantic_reflection_amount"]
        if ("edge_gradient_revision" not in saved or type(amount) not in (int, float) or not 0 < amount <= 1 or
                digest(source.with_name("semantic_reflection_radflow.py")) !=
                provenance["semantic_reflection_source_sha256"]):
            raise ValueError("Frozen semantic reflection setting changed.")
        pipeline = SemanticReflectionRadFlow(pipeline, amount)
    if "semantic_zoom" in saved:
        from .semantic_zoom_radflow import SemanticZoomRadFlow

        value = saved["semantic_zoom"]
        scale, amount = value["scale"], value["amount"]
        if (not hasattr(pipeline, "context_amount") or type(scale) not in (int, float) or not 1 < scale <= 2
                or type(amount) not in (int, float) or not 0 < amount <= 1
                or digest(source.with_name("semantic_zoom_radflow.py")) != provenance["semantic_zoom_source_sha256"]):
            raise ValueError("Frozen semantic resolution setting changed.")
        pipeline = SemanticZoomRadFlow(pipeline, scale, amount)
    if "semantic_neighbor_amount" in saved:
        from .semantic_neighbor_radflow import SemanticNeighborRadFlow

        amount = saved["semantic_neighbor_amount"]
        if (type(amount) not in (int, float) or not 0 < amount <= 1 or
                digest(source.with_name("semantic_neighbor_radflow.py")) != provenance["semantic_neighbor_source_sha256"]):
            raise ValueError("Frozen semantic neighborhood setting changed.")
        pipeline = SemanticNeighborRadFlow(pipeline, amount)
    if "semantic_rank" in saved:
        from .semantic_rank_radflow import FEATURES, SemanticRankRadFlow

        rank = saved["semantic_rank"]
        amount, tables = rank["amount"], rank["tables"]
        thermal_features = rank.get("thermal_features", False)
        scene_prototypes = rank.get("scene_prototypes", False)
        rank_source = ("semantic_thermal_rank.py" if thermal_features else
                       "semantic_scene_rank.py" if scene_prototypes else "semantic_rank_radflow.py")
        if (not hasattr(pipeline, "context_amount") or type(amount) not in (int, float) or not 0 < amount <= 1
                or type(thermal_features) is not bool or type(scene_prototypes) is not bool
                or (thermal_features and scene_prototypes)
                or set(tables) != set(saved["class_counts"])
                or digest(source.with_name(rank_source)) != provenance["semantic_rank_source_sha256"]):
            raise ValueError("Frozen semantic candidate ranking changed.")
        module, features = SemanticRankRadFlow, FEATURES
        if thermal_features or scene_prototypes:
            if digest(source.with_name("semantic_rank_radflow.py")) != provenance["semantic_rank_base_source_sha256"]:
                raise ValueError("Frozen base candidate ranking features changed.")
            if "semantic_transition" in saved or "semantic_prototype_rank" in saved:
                raise ValueError("This rank evidence extension requires the direct ranking readout.")
        if thermal_features:
            from .semantic_thermal_rank import THERMAL_FEATURES, SemanticThermalRankRadFlow

            module, features = SemanticThermalRankRadFlow, THERMAL_FEATURES
        if scene_prototypes:
            from .semantic_scene_rank import SCENE_DEPENDENCIES, SCENE_FEATURES, SemanticSceneRankRadFlow

            if {name: digest(source.with_name(name)) for name in SCENE_DEPENDENCIES} != provenance["semantic_rank_scene_sources"]:
                raise ValueError("Frozen scene prototype dependencies changed.")
            module, features = SemanticSceneRankRadFlow, SCENE_FEATURES
        for name, classes in saved["class_counts"].items():
            table = tables[name]
            if table.shape != (classes, features) or table.dtype != torch.float32 or not table.isfinite().all():
                raise ValueError(f"Invalid semantic ranking weights for {name}.")
        pipeline = module(pipeline, tables, amount)
    if "semantic_transition" in saved:
        from .semantic_transition_radflow import SemanticTransitionRadFlow

        tables = saved["semantic_transition"]
        if ("semantic_rank" not in saved or set(tables) != set(saved["class_counts"])
                or digest(source.with_name("semantic_transition_radflow.py")) != provenance["semantic_transition_source_sha256"]):
            raise ValueError("Frozen semantic transition gating changed.")
        for name, classes in saved["class_counts"].items():
            table = tables[name]
            if table.shape != (classes, classes) or table.dtype != torch.bool or table.diag().any():
                raise ValueError(f"Invalid semantic transition table for {name}.")
        pipeline = SemanticTransitionRadFlow(pipeline, tables)
    if "semantic_prototype_rank" in saved:
        from .semantic_prototype_rank import SemanticPrototypeRankRadFlow

        value = saved["semantic_prototype_rank"]
        amount, tables = value["amount"], value["tables"]
        nullspace = value.get("nullspace", False)
        evidence_stage = value.get("evidence_stage")
        filename = "semantic_nullspace_rank.py" if nullspace else "semantic_prototype_rank.py"
        if evidence_stage is not None:
            if (type(evidence_stage) is not int or not 0 <= evidence_stage < len(candidate.backbone.stages)
                    or nullspace or digest(source.with_name("native_thermal_alignment.py")) !=
                    provenance["semantic_prototype_rank_stage_features_sha256"]):
                raise ValueError("Invalid intermediate prototype feature source.")
            filename = "semantic_intermediate_rank.py"
        if ("semantic_rank" not in saved or "semantic_transition" in saved
                or type(amount) not in (int, float) or not 0 < amount <= 1
                or type(nullspace) is not bool
                or set(tables) != set(saved["class_counts"])
                or digest(source.with_name(filename)) != provenance["semantic_prototype_rank_source_sha256"]):
            raise ValueError("Frozen semantic rank prototype setting changed.")
        for name, classes in saved["class_counts"].items():
            table = tables[name]
            width = (candidate.heads[name].in_channels if evidence_stage is None
                     else candidate.backbone.projections[evidence_stage].in_channels)
            if (table["centers"].shape != (classes, width) or table["centers"].dtype != torch.float32
                    or not table["centers"].isfinite().all() or table["supported"].shape != (classes,)
                    or table["supported"].dtype != torch.bool):
                raise ValueError(f"Invalid semantic rank prototypes for {name}.")
            if nullspace:
                basis = table["basis"]
                weights = candidate.heads[name].weight.detach().flatten(1).float()
                contrasts = weights - weights.mean(0)
                if (basis.ndim != 2 or basis.size(1) != width or basis.size(0) >= classes
                        or basis.dtype != torch.float32 or not basis.isfinite().all()
                        or not torch.allclose(basis @ basis.T, torch.eye(basis.size(0)), atol=1e-5, rtol=1e-5)
                        or not torch.allclose(contrasts, (contrasts @ basis.T) @ basis, atol=1e-5, rtol=1e-5)):
                    raise ValueError(f"Invalid centered-head basis for {name}.")
        if nullspace:
            from .semantic_nullspace_rank import SemanticNullspaceRankRadFlow

            pipeline = SemanticNullspaceRankRadFlow(pipeline, tables, amount)
        elif evidence_stage is not None:
            from .semantic_intermediate_rank import SemanticIntermediateRankRadFlow

            pipeline = SemanticIntermediateRankRadFlow(pipeline, tables, amount, evidence_stage)
        else:
            pipeline = SemanticPrototypeRankRadFlow(pipeline, tables, amount)
    if "semantic_disagreement" in saved:
        from .comparison_segmentation import make_segmentation
        from .semantic_disagreement import FEATURES, REFERENCE, SemanticDisagreementRadFlow
        from .unified_study import COMPARISON

        routing = saved["semantic_disagreement"]
        amount, tables, references = routing["amount"], routing["tables"], routing["reference_sha256"]
        counts = saved["class_counts"]
        sources = ("semantic_disagreement.py", "comparison_segmentation.py")
        contextual = routing.get("scene_agreement", False)
        reflected = routing.get("reflected_agreement", False)
        paired = routing.get("paired_reflection", False)
        cues = (contextual, reflected, paired)
        by_domain = isinstance(amount, dict)
        if by_domain:
            from .semantic_domain_disagreement import SemanticDomainDisagreementRadFlow

            valid_amount = (set(amount) == set(counts) and any(amount.values())
                            and all(type(value) in (int, float) and 0. <= value <= 1. for value in amount.values()))
            gate = SemanticDomainDisagreementRadFlow
            sources += ("semantic_domain_disagreement.py",)
        else:
            valid_amount = type(amount) in (int, float) and 0. < amount <= 1.
            gate = SemanticDisagreementRadFlow
        width = FEATURES
        if contextual:
            from .semantic_scene_disagreement import SCENE_FEATURES, SemanticSceneDisagreementRadFlow

            width = SCENE_FEATURES
            gate = SemanticSceneDisagreementRadFlow
            sources += ("semantic_scene_disagreement.py",)
        if reflected:
            from .semantic_reflected_disagreement import REFLECTED_FEATURES, SemanticReflectedDisagreementRadFlow

            width = REFLECTED_FEATURES
            gate = SemanticReflectedDisagreementRadFlow
            sources += ("semantic_reflected_disagreement.py",)
        if paired:
            from .semantic_paired_reflection import PAIRED_FEATURES, SemanticPairedReflectionRadFlow
            from .semantic_scene_rank import SemanticSceneRankRadFlow

            if not isinstance(pipeline, SemanticSceneRankRadFlow):
                raise ValueError("Paired reflection requires the verified scene ranking readout.")
            width = PAIRED_FEATURES
            gate = SemanticPairedReflectionRadFlow
            sources += ("semantic_reflected_disagreement.py", "semantic_paired_reflection.py")
        if (not valid_amount or any(type(value) is not bool for value in cues) or sum(cues) > 1
                or (any(cues) and not by_domain)
                or set(tables) != set(counts)
                or set(references) != set(counts) or provenance["semantic_disagreement_sources"] != {
                    name: digest(source.with_name(name)) for name in sources}):
            raise ValueError("The frozen semantic disagreement calibration changed.")
        experts = {}
        for name, classes in counts.items():
            table = tables[name]
            if (set(table) != {"weight", "bias", "supported"}
                    or table["weight"].shape != (width,) or table["bias"].shape != (classes, classes)
                    or table["supported"].shape != (classes, classes) or table["supported"].dtype != torch.bool
                    or any(table[key].dtype != torch.float32 or not table[key].isfinite().all() for key in ("weight", "bias"))
                    or table["supported"].diag().any()):
                raise ValueError(f"Invalid dispute calibration table for {name}.")
            ref_path = COMPARISON / "jobs" / f"{REFERENCE}-{name}" / "selected.pt"
            if digest(ref_path) != references[name]:
                raise ValueError(f"Independent expert weights changed for {name}.")
            if by_domain and amount[name] == 0.:
                continue
            expert = make_segmentation(REFERENCE, COMPARISON / "assets", classes)
            expert.load_state_dict(torch.load(ref_path, map_location="cpu", weights_only=True), strict=True)
            experts[name] = expert
        pipeline = gate(pipeline, experts, tables, amount)
    if "semantic_expansion" in saved:
        from .semantic_candidate_expansion import FEATURES, SemanticCandidateExpansionRadFlow
        from .semantic_paired_reflection import SemanticPairedReflectionRadFlow

        expansion = saved["semantic_expansion"]
        tables, amounts, counts = expansion["tables"], expansion["amount_by_domain"], saved["class_counts"]
        outcomes = expansion.get("outcome_calibration", False)
        utility = expansion.get("iou_utility", False)
        limits = expansion.get("risk_limits")
        readout = SemanticCandidateExpansionRadFlow
        tail = ()
        width = (FEATURES,)
        if outcomes:
            from .semantic_candidate_outcomes import OUTCOMES, SemanticCandidateOutcomeRadFlow

            if (digest(source.with_name("semantic_candidate_outcomes.py")) !=
                    provenance["semantic_expansion_outcome_source_sha256"]):
                raise ValueError("The semantic candidate outcome model changed.")
            readout = SemanticCandidateOutcomeRadFlow
            tail = (OUTCOMES,)
            width = (OUTCOMES, FEATURES)
        if utility:
            from .semantic_candidate_utility import SemanticCandidateUtilityRadFlow

            if (digest(source.with_name("semantic_candidate_utility.py")) !=
                    provenance["semantic_expansion_utility_source_sha256"]):
                raise ValueError("The semantic candidate IoU utility changed.")
            readout = SemanticCandidateUtilityRadFlow
        if limits is not None:
            from .semantic_candidate_risk import SemanticCandidateRiskRadFlow

            if (not utility or not isinstance(limits, dict) or set(limits) != set(counts)
                    or any(type(value) not in (int, float) or not 0. <= value <= 1. for value in limits.values())
                    or digest(source.with_name("semantic_candidate_risk.py")) !=
                    provenance["semantic_expansion_risk_source_sha256"]):
                raise ValueError("The semantic candidate risk limits changed.")
            readout = SemanticCandidateRiskRadFlow
        slopes = expansion.get("slope_calibration")
        detail = expansion.get("detail_calibration")
        private = expansion.get("private_calibration")
        if private is not None:
            from .semantic_candidate_private import SemanticCandidatePrivateRadFlow

            if (limits is None or slopes is not None or detail is not None or set(private) != {"levels", "tables"}
                    or set(private["levels"]) != set(counts) or set(private["tables"]) != set(counts)
                    or any(type(value) not in (int, float) or not 0. <= value <= 1.
                           for value in private["levels"].values())
                    or digest(source.with_name("semantic_candidate_private.py")) !=
                    provenance["semantic_expansion_private_source_sha256"]):
                raise ValueError("The private candidate calibration changed.")
            for name, classes in counts.items():
                values = private["tables"][name]
                dims = {"weight": (OUTCOMES, FEATURES), "bias": (classes, classes, OUTCOMES),
                        "utility": (classes, classes, OUTCOMES)}
                if (set(values) != {*dims, "supported"}
                        or values["supported"].shape != (classes, classes) or values["supported"].dtype != torch.bool
                        or values["supported"].diag().any()
                        or any(values[key].shape != shape or values[key].dtype != torch.float32
                               or not values[key].isfinite().all() for key, shape in dims.items())
                        or not torch.equal(values["utility"], tables[name]["utility"])):
                    raise ValueError(f"Invalid private proposal calibration for {name}.")
            readout = SemanticCandidatePrivateRadFlow
        if detail is not None:
            from .semantic_candidate_detail import SemanticCandidateDetailRadFlow

            if (limits is None or slopes is not None or set(detail) != {"levels", "weights"}
                    or set(detail["levels"]) != set(counts) or set(detail["weights"]) != set(counts)
                    or any(type(value) not in (int, float) or not 0. <= value <= 1.
                           for value in detail["levels"].values())
                    or any(tensor.shape != (OUTCOMES,) or tensor.dtype != torch.float32 or not tensor.isfinite().all()
                           for tensor in detail["weights"].values())
                    or digest(source.with_name("semantic_candidate_detail.py")) !=
                    provenance["semantic_expansion_detail_source_sha256"]):
                raise ValueError("The low-pass candidate calibration changed.")
            readout = SemanticCandidateDetailRadFlow
        if slopes is not None:
            from .semantic_candidate_slopes import SemanticCandidateSlopesRadFlow

            if (limits is None or set(slopes) != {"levels", "effects"}
                    or set(slopes["levels"]) != set(counts) or set(slopes["effects"]) != set(counts)
                    or any(type(value) not in (int, float) or not 0. <= value <= 1.
                           for value in slopes["levels"].values())
                    or digest(source.with_name("semantic_candidate_slopes.py")) !=
                    provenance["semantic_expansion_slopes_source_sha256"]):
                raise ValueError("The semantic candidate slope calibration changed.")
            for name, classes in counts.items():
                effects = slopes["effects"][name]
                shapes = {"slopes": (classes, classes, OUTCOMES, FEATURES), "centers": (classes, classes, FEATURES)}
                if (set(effects) != set(shapes) or any(effects[key].shape != shape or effects[key].dtype != torch.float32
                        or not effects[key].isfinite().all() for key, shape in shapes.items())
                        or effects["slopes"][~tables[name]["supported"]].count_nonzero()):
                    raise ValueError(f"Invalid pairwise candidate slopes for {name}.")
            readout = SemanticCandidateSlopesRadFlow
        if (not isinstance(pipeline, SemanticPairedReflectionRadFlow) or set(tables) != set(counts)
                or set(amounts) != set(counts) or not any(amounts.values())
                or type(outcomes) is not bool or type(utility) is not bool or (utility and not outcomes)
                or any(type(value) not in (int, float) or not 0. <= value <= 1. for value in amounts.values())
                or any(amounts[name] and pipeline.amount[name] == 0. for name in amounts)
                or digest(source.with_name("semantic_candidate_expansion.py")) != provenance["semantic_expansion_source_sha256"]):
            raise ValueError("The frozen semantic candidate expansion changed.")
        for name, classes in counts.items():
            table = tables[name]
            keys = {"weight", "bias", "supported"} | ({"utility"} if utility else set())
            if (set(table) != keys
                    or table["weight"].shape != width or table["bias"].shape != (classes, classes, *tail)
                    or table["supported"].shape != (classes, classes) or table["supported"].dtype != torch.bool
                    or any(table[key].dtype != torch.float32 or not table[key].isfinite().all() for key in ("weight", "bias"))
                    or table["supported"].diag().any()):
                raise ValueError(f"Invalid expanded candidate calibration for {name}.")
            if utility and (table["utility"].shape != (classes, classes, *tail)
                            or table["utility"].dtype != torch.float32 or not table["utility"].isfinite().all()
                            or (table["utility"].abs() > 1.).any()):
                raise ValueError(f"Invalid candidate IoU utility for {name}.")
        args = () if limits is None else (limits,)
        if slopes is not None:
            args += (slopes,)
        if detail is not None:
            args += (detail,)
        if private is not None:
            args += (private,)
        pipeline = readout(pipeline, tables, amounts, *args)
    if "thermal_structure_residual" in saved:
        from .semantic_structure_residual import MODES, ThermalStructureRadFlow

        residual = saved["thermal_structure_residual"]
        counts = saved["class_counts"]
        if (set(residual) != {"mode", "levels", "weights"} or residual["mode"] not in MODES
                or set(residual["levels"]) != set(counts)
                or any(type(level) not in (int, float) or not 0. <= level <= 1. for level in residual["levels"].values())
                or any(tensor.dtype != torch.float32 or not tensor.isfinite().all()
                       for tensor in residual["weights"].values())
                or digest(source.with_name("semantic_structure_residual.py")) != provenance["thermal_structure_source_sha256"]):
            raise ValueError("The thermal structure residual changed.")
        pipeline = ThermalStructureRadFlow(pipeline, counts, residual)
    if "semantic_context_residual" in saved:
        from .semantic_context_residual import MODES, SemanticContextResidualRadFlow

        residual = saved["semantic_context_residual"]
        counts = saved["class_counts"]
        if (set(residual) != {"mode", "levels", "weights"} or residual["mode"] not in MODES
                or set(residual["levels"]) != set(counts)
                or any(type(level) not in (int, float) or not 0. <= level <= 1. for level in residual["levels"].values())
                or any(tensor.dtype != torch.float32 or not tensor.isfinite().all()
                       for tensor in residual["weights"].values())
                or digest(source.with_name("semantic_context_residual.py")) != provenance["context_residual_source_sha256"]):
            raise ValueError("The spatial context residual changed.")
        pipeline = SemanticContextResidualRadFlow(pipeline, counts, residual)
    if "semantic_external_proposals" in saved:
        from .comparison_segmentation import make_segmentation
        from .semantic_candidate_risk import SemanticCandidateRiskRadFlow
        from .semantic_external_proposals import METHODS, SemanticExternalProposalRadFlow
        from .unified_study import COMPARISON

        route = saved["semantic_external_proposals"]
        counts = saved["class_counts"]
        if (type(pipeline) is not SemanticCandidateRiskRadFlow
                or set(route) != {"method", "levels", "tables", "references"} or route["method"] not in METHODS
                or any(set(route[key]) != set(counts) for key in ("levels", "tables", "references"))
                or any(type(level) not in (int, float) or not 0. <= level <= 1. for level in route["levels"].values())
                or digest(source.with_name("semantic_external_proposals.py")) != provenance["external_proposals_source_sha256"]):
            raise ValueError("The external semantic proposal calibration changed.")
        experts = nn.ModuleDict()
        for name, classes in counts.items():
            table = route["tables"][name]
            dims = {"weight": (3, 4), "bias": (classes, classes, 3), "utility": (classes, classes, 3)}
            if (set(table) != {*dims, "supported"} or table["supported"].shape != (classes, classes)
                    or table["supported"].dtype != torch.bool or table["supported"].diag().any()
                    or any(table[key].shape != shape or table[key].dtype != torch.float32 or not table[key].isfinite().all()
                           for key, shape in dims.items())
                    or not torch.equal(table["utility"], pipeline.tables[name]["utility"])):
                raise ValueError(f"Invalid external proposal calibration for {name}.")
            method = route["method"]
            ref_path = COMPARISON / "jobs" / f"{method}-{name}" / "selected.pt"
            if digest(ref_path) != route["references"][name]:
                raise ValueError(f"External expert weights changed for {name}.")
            if route["levels"][name]:
                if method == "anythermal":
                    experts[name] = pipeline.base.experts[name]
                else:
                    model = make_segmentation(method, COMPARISON / "assets", classes)
                    model.load_state_dict(torch.load(ref_path, map_location="cpu", weights_only=True), strict=True)
                    experts[name] = model
        pipeline = SemanticExternalProposalRadFlow(pipeline, experts, route)
    if "external_proposal_reflection" in saved:
        from .semantic_external_proposals import SemanticExternalProposalRadFlow
        from .semantic_external_reflection import SemanticExternalReflectionRadFlow

        cfg = saved["external_proposal_reflection"]
        counts = saved["class_counts"]
        if (not isinstance(pipeline, SemanticExternalProposalRadFlow)
                or set(cfg) != {"levels", "weights"} or set(cfg["levels"]) != set(counts) or set(cfg["weights"]) != set(counts)
                or any(type(v) not in (int, float) or not 0. <= v <= 1. or (v and not pipeline.levels[k])
                       for k, v in cfg["levels"].items())
                or any(w.shape != (3,) or w.dtype != torch.float32 or not w.isfinite().all() for w in cfg["weights"].values())
                or digest(source.with_name("semantic_external_reflection.py")) != provenance["external_reflection_source_sha256"]):
            raise ValueError("The external proposal reflection coefficients changed.")
        pipeline = SemanticExternalReflectionRadFlow(pipeline, cfg)
    presence_keys = set(saved) & {"semantic_presence_support", "semantic_local_presence_support",
                                  "semantic_local_presence_penalty"}
    if presence_keys:
        from .semantic_external_proposals import SemanticExternalProposalRadFlow
        from .semantic_presence_support import SemanticPresenceSupportRadFlow

        key = next(iter(presence_keys))
        cfg = saved[key]
        reader, source_name = SemanticPresenceSupportRadFlow, "semantic_presence_support.py"
        if key == "semantic_local_presence_support":
            from .semantic_local_presence import SemanticLocalPresenceRadFlow

            reader, source_name = SemanticLocalPresenceRadFlow, "semantic_local_presence.py"
        if key == "semantic_local_presence_penalty":
            from .semantic_presence_penalty import SemanticPresencePenaltyRadFlow

            reader, source_name = SemanticPresencePenaltyRadFlow, "semantic_presence_penalty.py"
        counts = saved["class_counts"]
        if (len(presence_keys) != 1 or not isinstance(pipeline, SemanticExternalProposalRadFlow)
                or set(cfg) != {"levels", "thresholds"} or set(cfg["levels"]) != set(counts) or set(cfg["thresholds"]) != set(counts)
                or any(type(v) not in (int, float) or not 0. <= v <= 1. or (v and not pipeline.levels[k])
                       for k, v in cfg["levels"].items())
                or any(v.shape != (counts[k],) or v.dtype != torch.float32 or not v.isfinite().all()
                       or (v < 0.).any() or (v > 1.).any() for k, v in cfg["thresholds"].items())
                or digest(source.with_name(source_name)) != provenance["presence_support_source_sha256"]):
            raise ValueError("The two-model class presence calibration changed.")
        pipeline = reader(pipeline, cfg)
    if "semantic_competing_proposals" in saved:
        from .semantic_competing_proposals import SemanticCompetingProposalsRadFlow
        from .semantic_external_proposals import SemanticExternalProposalRadFlow

        cfg = saved["semantic_competing_proposals"]
        counts = saved["class_counts"]
        if (not isinstance(pipeline, SemanticExternalProposalRadFlow) or set(cfg) != {"levels", "tables"}
                or set(cfg["levels"]) != set(counts) or set(cfg["tables"]) != set(counts)
                or any(type(v) not in (int, float) or not 0. <= v <= 1. or (v and not pipeline.levels[k])
                       for k, v in cfg["levels"].items())
                or digest(source.with_name("semantic_competing_proposals.py")) != provenance["competing_proposals_source_sha256"]):
            raise ValueError("The competing proposal calibration changed.")
        for name, classes in counts.items():
            table = cfg["tables"][name]
            dims = {"weight": (3, 4), "bias": (classes, classes, 3), "utility": (classes, classes, 3)}
            if (set(table) != {*dims, "supported"} or table["supported"].shape != (classes, classes)
                    or table["supported"].dtype != torch.bool or table["supported"].diag().any()
                    or any(table[k].shape != shape or table[k].dtype != torch.float32 or not table[k].isfinite().all()
                           for k, shape in dims.items()) or not torch.equal(table["utility"], pipeline.tables[name]["utility"])):
                raise ValueError(f"Invalid competing proposal costs for {name}.")
        pipeline = SemanticCompetingProposalsRadFlow(pipeline, cfg)
    if "semantic_cross_expert_evidence" in saved:
        from .semantic_competing_proposals import SemanticCompetingProposalsRadFlow
        from .semantic_cross_expert_evidence import SemanticCrossExpertEvidenceRadFlow

        cfg = saved["semantic_cross_expert_evidence"]
        parent = pipeline
        hashes = {name: digest(source.with_name(name)) for name in
                  ("semantic_cross_expert_evidence.py", "semantic_external_reflection.py")}
        if (not isinstance(parent, SemanticCompetingProposalsRadFlow) or set(cfg) != {"strengths", "weights"}
                or set(cfg["strengths"]) != set(cfg["weights"]) or not cfg["weights"]
                or any(name not in parent.levels or parent.levels[name] or not parent.control.levels[name]
                       or type(value) not in (int, float) or not 0. <= value <= 1.
                       for name, value in cfg["strengths"].items())
                or any(w.shape != (3,) or w.dtype != torch.float32 or not w.isfinite().all() for w in cfg["weights"].values())
                or provenance["cross_expert_sources_sha256"] != hashes):
            raise ValueError("The frozen cross-expert outcome update changed.")
        pipeline = SemanticCrossExpertEvidenceRadFlow(parent, cfg)
    if "semantic_residual_external_proposals" in saved:
        from .semantic_cross_expert_evidence import SemanticCrossExpertEvidenceRadFlow
        from .semantic_residual_external_proposals import DOMAIN, SemanticResidualExternalProposalRadFlow

        cfg = saved["semantic_residual_external_proposals"]
        classes = saved["class_counts"][DOMAIN]
        table = cfg["table"]
        dims = {"weight": (3, 4), "bias": (classes, classes, 3), "utility": (classes, classes, 3)}
        if (not isinstance(pipeline, SemanticCrossExpertEvidenceRadFlow) or not pipeline.strengths[DOMAIN]
                or set(cfg) != {"level", "table"} or type(cfg["level"]) not in (int, float) or not 0. <= cfg["level"] <= 1.
                or set(table) != {*dims, "supported"} or table["supported"].shape != (classes, classes)
                or table["supported"].dtype != torch.bool or table["supported"].diag().any()
                or any(table[k].shape != dim or table[k].dtype != torch.float32 or not table[k].isfinite().all()
                       for k, dim in dims.items())
                or not torch.equal(table["utility"], pipeline.control.control.tables[DOMAIN]["utility"])
                or provenance["residual_external_proposal_sha256"] != digest(source.with_name("semantic_residual_external_proposals.py"))):
            raise ValueError("The post-RF135 residual proposal calibration changed.")
        pipeline = SemanticResidualExternalProposalRadFlow(pipeline, cfg)
    if "semantic_scene_presence_detector" in saved:
        from .semantic_cross_expert_evidence import SemanticCrossExpertEvidenceRadFlow
        from .semantic_scene_presence_detector import DOMAIN, FEATURES, SemanticScenePresenceRadFlow

        cfg = saved["semantic_scene_presence_detector"]
        total = saved["class_counts"][DOMAIN]
        dims = {"mean": (total, FEATURES), "scale": (total, FEATURES), "weight": (total, FEATURES), "bias": (total,)}
        head = cfg["head"]
        if (not isinstance(pipeline, SemanticCrossExpertEvidenceRadFlow) or not pipeline.strengths[DOMAIN]
                or set(cfg) != {"head", "thresholds", "active", "strength"} or set(head) != set(dims)
                or type(cfg["strength"]) not in (int, float) or not 0. <= cfg["strength"] <= 1.
                or any(head[k].shape != shape or head[k].dtype != torch.float32 or not head[k].isfinite().all()
                       for k, shape in dims.items()) or (head["scale"] <= 0.).any()
                or cfg["active"].shape != (total,) or cfg["active"].dtype != torch.bool
                or cfg["thresholds"].shape != (total,) or cfg["thresholds"].dtype != torch.float32
                or not cfg["thresholds"].isfinite().all()
                or provenance["scene_presence_inference_sha256"] != digest(source.with_name("semantic_scene_presence_detector.py"))):
            raise ValueError("The scene-presence detector or its selective veto changed.")
        pipeline = SemanticScenePresenceRadFlow(pipeline, cfg)
    if "semantic_presence_spatial_guard" in saved:
        from .semantic_presence_spatial_guard import SemanticPresenceSpatialGuardRadFlow
        from .semantic_scene_presence_detector import SemanticScenePresenceRadFlow

        cfg = saved["semantic_presence_spatial_guard"]
        if (not isinstance(pipeline, SemanticScenePresenceRadFlow) or not pipeline.strength
                or set(cfg) != {"window", "minimum_vote"}
                or type(cfg["window"]) is not int or cfg["window"] < 1 or cfg["window"] % 2 != 1
                or type(cfg["minimum_vote"]) not in (int, float) or not 0. < cfg["minimum_vote"] <= 1.
                or provenance["presence_spatial_guard_sha256"] != digest(source.with_name("semantic_presence_spatial_guard.py"))):
            raise ValueError("The scene presence spatial guard changed.")
        pipeline = SemanticPresenceSpatialGuardRadFlow(pipeline, cfg)
    if "semantic_region_presence" in saved:
        from .semantic_region_presence import SemanticRegionPresenceRadFlow
        from .semantic_scene_presence_detector import DOMAIN, FEATURES, SemanticScenePresenceRadFlow

        cfg = saved["semantic_region_presence"]
        dims = dict(saved["class_counts"])[DOMAIN]
        shapes = {"mean": (dims, FEATURES), "scale": (dims, FEATURES), "weight": (dims, FEATURES), "bias": (dims,)}
        head = cfg["head"]
        if (not isinstance(pipeline, SemanticScenePresenceRadFlow) or not pipeline.strength
                or set(cfg) != {"head", "thresholds", "active"} or set(head) != set(shapes)
                or any(head[k].shape != value or head[k].dtype != torch.float32 or not head[k].isfinite().all()
                       for k, value in shapes.items()) or (head["scale"] <= 0.).any()
                or cfg["active"].shape != (dims,) or cfg["active"].dtype != torch.bool
                or cfg["thresholds"].shape != (dims,) or cfg["thresholds"].dtype != torch.float32
                or not cfg["thresholds"].isfinite().all()
                or provenance["regional_presence_inference_sha256"] != digest(source.with_name("semantic_region_presence.py"))):
            raise ValueError("The independent regional scene support changed.")
        pipeline = SemanticRegionPresenceRadFlow(pipeline, cfg)
    token_presences = set(saved) & {"semantic_region_token_presence", "semantic_pretrained_token_presence",
                                    "semantic_proposal_token_presence"}
    if token_presences:
        from .semantic_region_token_presence import FEATURES, SemanticRegionTokenPresenceRadFlow
        from .semantic_scene_presence_detector import DOMAIN, SemanticScenePresenceRadFlow

        if len(token_presences) != 1:
            raise ValueError("Only one regional thermal-token verifier is permitted.")
        key = next(iter(token_presences))
        cfg = saved[key]
        total = saved["class_counts"][DOMAIN]
        dims = {"mean": (FEATURES,), "scale": (FEATURES,), "weight": (total, FEATURES), "bias": (total,)}
        head = cfg["head"]
        reader = SemanticRegionTokenPresenceRadFlow
        required = {"head", "thresholds", "active"}
        filename, hash_key = "semantic_region_token_presence.py", "regional_token_inference_sha256"
        if key != "semantic_region_token_presence":
            from .semantic_pretrained_token_presence import SemanticPretrainedTokenPresenceRadFlow

            reader = SemanticPretrainedTokenPresenceRadFlow
            required.add("encoder")
            filename, hash_key = "semantic_pretrained_token_presence.py", "pretrained_token_inference_sha256"
            if any(not v.isfinite().all() for v in cfg["encoder"].values()):
                raise ValueError("The embedded pretrained encoder contains nonfinite weights.")
        if key == "semantic_proposal_token_presence":
            from .semantic_proposal_token_presence import SemanticProposalTokenPresenceRadFlow

            reader = SemanticProposalTokenPresenceRadFlow
            dims["mean"] = dims["scale"] = (total, FEATURES)
            filename, hash_key = "semantic_proposal_token_presence.py", "proposal_token_inference_sha256"
        if (not isinstance(pipeline, SemanticScenePresenceRadFlow) or not pipeline.strength
                or set(cfg) != required or set(head) != set(dims)
                or any(head[k].shape != shape or head[k].dtype != torch.float32 or not head[k].isfinite().all()
                       for k, shape in dims.items()) or (head["scale"] <= 0.).any()
                or cfg["active"].shape != (total,) or cfg["active"].dtype != torch.bool
                or cfg["thresholds"].shape != (total,) or cfg["thresholds"].dtype != torch.float32
                or not cfg["thresholds"].isfinite().all()
                or provenance[hash_key] != digest(source.with_name(filename))):
            raise ValueError("The regional thermal-token verifier changed.")
        pipeline = reader(pipeline, cfg)
    return pipeline.to(device).eval().requires_grad_(False)

"""Shared batching, recovery and split-aware training for the paper comparison."""

import gc
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from .column_correction import digest
from .run import save_checkpoint
from .study import load, save


def precision():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def batches(total, size):
    return (slice(start, min(total, start + size)) for start in range(0, total, size))


def plan_batch(function, ceiling, *, reserve_bytes=0):
    """Probe increasing batches and select the largest near the fastest safe rate."""
    measurements = []
    free, capacity = torch.cuda.mem_get_info()
    cap = min(int(.94 * capacity), int(.94 * (free + torch.cuda.memory_reserved())))
    sizes = sorted({ceiling, *(2**power for power in range(ceiling.bit_length()) if 2**power <= ceiling)})
    for size in sizes:
        if len(measurements) >= 2:
            left, right = measurements[-2:]
            slope = (right["allocated_mib"]-left["allocated_mib"])/(right["batch"]-left["batch"])
            forecast = (right["allocated_mib"] + max(0.,slope)*(size-right["batch"])) * 2**20
            if forecast + reserve_bytes > cap * 1.04:
                print(f"GPU_BATCH skip {size}: projected allocation {forecast/2**20:.0f} MiB",flush=True)
                break
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            function(size)
            torch.cuda.synchronize()
            start = time.perf_counter()
            function(size)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            break
        safe = peak + reserve_bytes <= cap
        measurements.append({"batch": size, "images_per_second": size / max(seconds, 1e-6),
                             "allocated_mib": round(peak / 2**20, 1), "safe": safe})
        if not safe:
            break
    safe = [item for item in measurements if item["safe"]]
    if not safe:
        raise RuntimeError("No CUDA microbatch fitted the reserved memory headroom.")
    fastest = max(item["images_per_second"] for item in safe)
    choice = max(item["batch"] for item in safe if item["images_per_second"] >= .9 * fastest)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result = {"selected": choice, "usable_mib": round(cap / 2**20), "probes": measurements}
    print(f"GPU_BATCH {result}", flush=True)
    return result


def frozen_normalization(model):
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()


def fit(model, path, specification, sample, draw, measure, loss_fn):
    """Train with a fixed effective batch, optimizer and update count."""
    path.mkdir(parents=True, exist_ok=True)
    selection = path / "selected.json"
    chosen = path / "selected.pt"
    if selection.exists():
        record = load(selection)
        if record["specification"] != specification or digest(chosen) != record["sha256"]:
            raise ValueError(f"Selected checkpoint provenance changed: {path}")
        model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True))
        return record
    recovery = path / "recovery.pt"
    params = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=specification["lr"], weight_decay=specification["weight_decay"],
                                  fused=True)
    optimizer.zero_grad(set_to_none=True)
    effective = specification["effective_batch"]
    total = specification["steps"]
    completed, history, best_state, best = 0, [], None, -math.inf
    if recovery.exists():
        old = torch.load(recovery, map_location="cpu", weights_only=True)
        if old["specification"] != specification:
            raise ValueError(f"Recovery settings changed: {path}")
        model.load_state_dict(old["weights"])
        optimizer.load_state_dict(old["optimizer"])
        history, completed, best_state, best = old["history"], old["step"], old["best_weights"], old["best"]
        del old
        print(f"{path.name} resuming checkpoint at step {completed}/{total}", flush=True)

    x, y = sample
    model.train()
    frozen_normalization(model)

    def probe(size):
        shape = (size,) + (-1,) * (x.ndim - 1)
        target_shape = (size,) + (-1,) * (y.ndim - 1)
        try:
            with precision():
                loss = loss_fn(model(x.expand(*shape).contiguous()), y.expand(*target_shape).contiguous())
            loss.backward()
        finally:
            optimizer.zero_grad(set_to_none=True)

    extra = 0 if completed else 8 * sum(value.numel() for value in params)
    batch_record = plan_batch(probe, effective, reserve_bytes=extra)
    micro = batch_record["selected"]
    save(path / "training_batch.json", batch_record)
    interval = specification["validate_every"]
    started = time.monotonic()
    for step in range(completed + 1, total + 1):
        torch.manual_seed(specification["seed"] + step)
        xx, yy = draw(step, effective)
        factor = min(1., step / min(300, max(1, total // 10))) * max(.01, (1 - step / total) ** .9)
        optimizer.param_groups[0]["lr"] = specification["lr"] * factor
        while True:
            optimizer.zero_grad(set_to_none=True)
            value = torch.zeros((), device=xx.device)
            try:
                for part in batches(effective, micro):
                    with precision():
                        loss = loss_fn(model(xx[part]), yy[part]) * ((part.stop - part.start) / effective)
                    loss.backward()
                    value += loss.detach()
                if not torch.isfinite(value):
                    raise RuntimeError(f"Nonfinite training loss at step {step}")
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                micro //= 2
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Retry step {step} at microbatch {micro}; unchanged effective batch", flush=True)
        optimizer.step()
        if step == completed + 1 or (step - completed < 100 and step % 10 == 0) or step % 100 == 0:
            print(f"{path.name} step {step}/{total} loss={float(value):.5f} microbatch={micro} "
                  f"peak_mib={torch.cuda.max_memory_allocated()/2**20:.0f} elapsed={time.monotonic()-started:.1f}s", flush=True)
        if step == total or step % interval == 0:
            # Training and native-grid validation allocate differently shaped buffers.
            # Release the previous phase before growing the allocator on WDDM.
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            score = float(measure(model))
            if not math.isfinite(score):
                raise RuntimeError(f"Nonfinite validation score at step {step}")
            history.append({"step": step, "validation": score, "loss": float(value)})
            print(f"{path.name} validation {history[-1]}", flush=True)
            if score > best:
                best = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            save_checkpoint({"specification": specification, "weights": model.state_dict(),
                             "optimizer": optimizer.state_dict(), "history": history,
                             "step": step, "best_weights": best_state, "best": best}, recovery)
            reserved = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            print(f"{path.name} validation CUDA cache: reserved {reserved/2**20:.0f} -> "
                  f"{torch.cuda.memory_reserved()/2**20:.0f} MiB", flush=True)
            model.train()
            frozen_normalization(model)
    save_checkpoint(best_state, chosen)
    record = {"specification": specification, "history": history, "best_validation": best,
              "selected_step": next(row["step"] for row in history if row["validation"] == best),
              "sha256": digest(chosen)}
    save(selection, record)
    model.load_state_dict(best_state)
    return record


_matched_batches = ContextVar("matched_batches", default=None)


@contextmanager
def matched_inference_batches(directory):
    """Replay the batch boundaries of a frozen official comparison."""
    token = _matched_batches.set(directory)
    try:
        yield
    finally:
        _matched_batches.reset(token)


@torch.inference_mode()
def prediction_batch(model, sample, total, path):
    reference = _matched_batches.get()
    if reference is not None:
        source = reference / path.name
        selected = load(source)["selected"]
        if type(selected) is not int or not 1 <= selected <= total:
            raise ValueError(f"Invalid matched batch for {source}")
        save(path, {"selected": selected, "source": str(source), "source_sha256": digest(source)})
        return selected
    if isinstance(model, nn.Module):
        model.eval()

    def probe(size):
        model(sample.expand(size, -1, -1, -1).contiguous())

    record = plan_batch(probe, total)
    save(path, record)
    return record["selected"]

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from spectral_robustness.configuration import load_config
from spectral_robustness.conflicts import build_donor_pools
from spectral_robustness.distributed import finish, initialize, progress
from spectral_robustness.evaluation import evaluate, write_csv
from spectral_robustness.losses import compute_losses
from spectral_robustness.sampling import sample_training_batch
from spectral_robustness.synthetic import (
    SyntheticExampleModel,
    generate_samples,
    make_batch,
)
from spectral_robustness.views import build_views
from torch.nn.parallel import DistributedDataParallel


def learning_rate(epoch_index: int, step_index: int, config: dict[str, Any]) -> float:
    settings = config["protocol"]["optimizer"]
    steps = config["run"]["steps_per_epoch"]
    position = epoch_index * steps + step_index + 1
    warmup = settings["warmup_epochs"] * steps
    total = config["run"]["epochs"] * steps
    if position <= warmup:
        return settings["learning_rate"] * position / max(warmup, 1)
    fraction = (position - warmup) / max(total - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return settings["minimum_learning_rate"] + cosine * (
        settings["learning_rate"] - settings["minimum_learning_rate"]
    )


def run(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["run"]
    if settings["task"] not in ("train", "evaluate"):
        raise ValueError("Task must be train or evaluate")
    if (
        settings["epochs"] < 1
        or settings["steps_per_epoch"] < 1
        or not 0 <= settings["warmup_epochs"] <= settings["epochs"]
    ):
        raise ValueError(
            "Training requires positive epochs and steps, with warmup inside the training budget"
        )
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    context = initialize(device_name=settings["device"])
    try:
        return run_with_context(config=config, context=context)
    finally:
        finish()


def run_with_context(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    settings = config["run"]
    protocol = config["protocol"]
    views = build_views(protocol=protocol)
    splits = {
        split: generate_samples(config=config["data"], protocol=protocol, split=split)
        for split in ("train", "validation", "test")
    }
    donors = {
        split: build_donor_pools(
            samples=samples, top_k=protocol["conflict"]["top_k"], seed=protocol["seed"]
        )
        for split, samples in splits.items()
    }
    model = SyntheticExampleModel(config=config).to(context["device"])
    output_dir = Path(settings["output_dir"])
    if context["is_main"]:
        output_dir.mkdir(parents=True, exist_ok=True)
    if settings["task"] == "evaluate":
        if settings["checkpoint"] is None:
            raise ValueError("Evaluation requires run.checkpoint")
        state = torch.load(
            settings["checkpoint"], map_location=context["device"], weights_only=True
        )
        model.load_state_dict(state["model"], strict=True)
        if state["model_config"] != {
            "protocol_model": protocol["model"],
            "fusion": config["fusion"],
            "data": config["data"],
        }:
            raise ValueError(
                "Checkpoint model and data settings do not match the selected configuration"
            )
    else:
        train_model(
            model=model,
            splits=splits,
            donors=donors,
            views=views,
            config=config,
            context=context,
            output_dir=output_dir,
        )
    results = evaluate(
        model=model,
        samples=splits["test"],
        donor_pools=donors["test"],
        views=views,
        config=config,
        context=context,
    )
    if context["is_main"]:
        write_csv(path=output_dir / "per_view_metrics.csv", rows=results["per_view"])
        summary = {
            "data": "synthetic",
            "fusion": config["fusion"]["name"],
            "strategy": config["strategy"]["name"],
            "view_count": len(views),
            "sample_count": len(splits["test"]),
            **results["overall"],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, sort_keys=True))
    return results


def train_model(
    model: SyntheticExampleModel,
    splits: dict[str, list[dict[str, Any]]],
    donors: dict[str, list[dict[str, list[int]]]],
    views: list[dict[str, Any]],
    config: dict[str, Any],
    context: dict[str, Any],
    output_dir: Path,
) -> None:
    settings = config["run"]
    protocol = config["protocol"]
    optimizer_config = protocol["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
        betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["epsilon"],
    )
    wrapped = model
    if context["world_size"] > 1:
        device_ids = (
            [context["device"].index] if context["device"].type == "cuda" else None
        )
        wrapped = DistributedDataParallel(
            model, device_ids=device_ids, broadcast_buffers=False
        )
    best_mrr = -1.0
    best_state = None
    history = []
    for epoch in progress(
        values=range(settings["epochs"]),
        total=settings["epochs"],
        description="Train epochs",
        is_main=context["is_main"],
    ):
        wrapped.train()
        epoch_losses = []
        for step in range(settings["steps_per_epoch"]):
            sampled = sample_training_batch(
                sample_count=len(splits["train"]),
                views=views,
                protocol=protocol,
                strategy=config["strategy"]["name"],
                epoch_index=epoch,
                step_index=step,
                warmup_epochs=settings["warmup_epochs"],
                global_batch_size=settings["global_batch_size"],
                rank=context["rank"],
                world_size=context["world_size"],
            )
            batch = make_batch(
                **sampled,
                samples=splits["train"],
                views=views,
                donor_pools=donors["train"],
                protocol=protocol,
                data_config=config["data"],
                device=context["device"],
            )
            rate = learning_rate(epoch_index=epoch, step_index=step, config=config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            outputs = wrapped(batch)
            losses = compute_losses(
                batch=batch, outputs=outputs, weights=protocol["loss_weights"]
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=optimizer_config["gradient_clip_norm"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            epoch_losses.append(losses["total"].detach())
        validation = evaluate(
            model=model,
            samples=splits["validation"],
            donor_pools=donors["validation"],
            views=[views[0]],
            config=config,
            context=context,
        )
        mrr = validation["overall"]["mrr"]
        epoch_loss = torch.stack(epoch_losses).mean().item()
        history.append(
            {
                "epoch": epoch + 1,
                "loss": epoch_loss,
                "validation_clean_mrr": mrr,
                "learning_rate": rate,
            }
        )
        if mrr > best_mrr:
            best_mrr = mrr
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
    model.load_state_dict(best_state, strict=True)
    if context["is_main"]:
        torch.save(
            {
                "model": best_state,
                "validation_clean_mrr": best_mrr,
                "model_config": {
                    "protocol_model": protocol["model"],
                    "fusion": config["fusion"],
                    "data": config["data"],
                },
            },
            output_dir / "best.pt",
        )
        write_csv(path=output_dir / "training_history.csv", rows=history)
        (output_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )


def main() -> None:
    config = load_config(overrides=sys.argv[1:])
    run(config=config)


if __name__ == "__main__":
    main()

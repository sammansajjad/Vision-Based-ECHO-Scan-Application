
"""Training loop for binary CAMUS LV segmentation (2CH or 4CH)."""

import argparse
import os
import random
import re
from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cv_pipeline.augmentation import AugmentationConfig
from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.metrics import dice_coefficient, iou_score
from cv_pipeline.models.unet import UNet


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    val_metrics,
    seed,
    validation_protocol,
    *,
    augment=False,
    augment_config=None,
    run_name="",
    view="4CH",
):
    """Save model weights, optimizer state, and experiment metadata."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "seed": seed,
            "validation_protocol": validation_protocol,
            "augment": augment,
            "augment_config": (
                asdict(augment_config)
                if augment_config is not None
                else None
            ),
            "run_name": run_name,
            "view": view,
        },
        path,
    )

    print(f"Checkpoint saved: {path}")


def load_best_dice(
    path,
    validation_protocol,
    augment=False,
    augment_config=None,
    view="4CH",
) -> float:
    """Load best Dice only from a matching experiment configuration."""
    if not os.path.exists(path):
        return -1.0

    expected_config = (
        asdict(augment_config)
        if augment_config is not None
        else None
    )

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint.get("validation_protocol") != validation_protocol:
            print(
                "Warning: Existing best checkpoint uses a different "
                "validation protocol. It will not be used for comparison."
            )
            return -1.0

        # Older checkpoints do not contain view metadata.
        # They were created by the original 4CH-only training script.
        stored_view = checkpoint.get("view", "4CH")

        if stored_view != view:
            print(
                "Warning: Existing best checkpoint belongs to a different "
                "view. It will not be used for comparison."
            )
            return -1.0

        if checkpoint.get("augment", False) != augment:
            print(
                "Warning: Existing best checkpoint uses a different "
                "augmentation setting. It will not be used for comparison."
            )
            return -1.0

        stored_config = checkpoint.get("augment_config")

        # Older augmented checkpoints used the default AugmentationConfig.
        # Only infer the default when the metadata field is genuinely absent.
        if "augment_config" not in checkpoint and augment:
            stored_config = asdict(AugmentationConfig())

        if stored_config != expected_config:
            print(
                "Warning: Existing best checkpoint uses a different "
                "augmentation configuration. It will not be used "
                "for comparison."
            )
            return -1.0

        metrics = checkpoint.get("val_metrics", {})
        dice = metrics.get("dice")

        if (
            isinstance(dice, (int, float))
            and np.isfinite(dice)
            and 0.0 <= dice <= 1.0
        ):
            return float(dice)

    except (OSError, RuntimeError, ValueError, TypeError, EOFError) as exc:
        print(
            f"Warning: Could not read best checkpoint ({exc}). "
            "It will not be used for comparison."
        )
        return -1.0

    print(
        "Warning: Existing best checkpoint has no valid Dice score. "
        "It will not be used for comparison."
    )
    return -1.0


def make_loader(
    split: str,
    batch_size: int,
    shuffle: bool,
    augment: bool = False,
    augment_seed: int = 0,
    augment_config: AugmentationConfig | None = None,
    view: str = "4CH",
) -> DataLoader:
    """Create a CAMUS DataLoader for the selected view's ED and ES frames."""

    view = view.upper()

    if view not in ("2CH", "4CH"):
        raise ValueError(
            f"Unsupported CAMUS view: {view}. Expected '2CH' or '4CH'."
        )

    dataset = CAMUSDataset(
        split=split,
        view=view,
        phases=("ED", "ES"),
        target_size=(256, 256),
        augment=augment,
        augment_seed=augment_seed,
        augment_config=augment_config,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


def sample_weighted_mean_loss(
    batch_losses: list[tuple[float, int]]
) -> float:
    """Calculate mean loss weighted by the number of samples in each batch."""
    if not batch_losses:
        raise ValueError("Cannot calculate loss from empty batches.")

    total_samples = sum(batch_size for _, batch_size in batch_losses)

    if total_samples <= 0 or any(
        batch_size <= 0 for _, batch_size in batch_losses
    ):
        raise ValueError("Batch sizes must be positive.")

    total_loss = sum(
        batch_loss * batch_size
        for batch_loss, batch_size in batch_losses
    )

    return total_loss / total_samples


def evaluate(model, loader, device):
    """Evaluate sample-weighted loss and frame-level Dice and IoU."""
    model.eval()

    dice_scores = []
    iou_scores = []
    loss_total = 0.0
    sample_count = 0

    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].unsqueeze(1).to(device)
            masks = batch["mask"].unsqueeze(1).float().to(device)

            logits = model(images)
            current_batch_size = images.shape[0]

            loss_total += (
                criterion(logits, masks).item() * current_batch_size
            )
            sample_count += current_batch_size

            predictions = (
                (torch.sigmoid(logits) >= 0.5)
                .cpu()
                .numpy()
            )
            truths = masks.cpu().numpy()

            for prediction, truth in zip(
                predictions[:, 0],
                truths[:, 0],
            ):
                prediction = prediction.astype(np.uint8)
                truth = truth.astype(np.uint8)

                dice_scores.append(
                    dice_coefficient(prediction, truth)
                )
                iou_scores.append(
                    iou_score(prediction, truth)
                )

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty DataLoader")

    return {
        "loss": loss_total / sample_count,
        "dice": float(np.mean(dice_scores)),
        "iou": float(np.mean(iou_scores)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train a U-Net for CAMUS LV segmentation (2CH or 4CH)."
    )

    parser.add_argument(
        "--view",
        type=str,
        choices=("2CH", "4CH"),
        default="4CH",
        help="CAMUS view to train on: 2CH or 4CH (default: 4CH).",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Number of frames per batch (default: 2).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=2,
        help=(
            "Maximum training batches per epoch; use 0 for the full "
            "training split (default: 2, smoke test)."
        ),
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=2,
        help=(
            "Maximum validation batches; use 0 for the full validation "
            "split (default: 2, smoke test)."
        ),
    )

    parser.add_argument(
        "--augment",
        action="store_true",
        help=(
            "Enable training-only data augmentation (requires "
            "--run-name; default: off)."
        ),
    )

    parser.add_argument(
        "--scale-off",
        action="store_true",
        help=(
            "Disable random scale variation by fixing scale at 1.0. "
            "Requires --augment."
        ),
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help=(
            "Suffix for checkpoint file names so runs do not "
            "overwrite each other (letters, digits, - and _ only; "
            "default: none)."
        ),
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    if args.max_train_batches < 0 or args.max_val_batches < 0:
        parser.error("batch limits must be zero or positive")

    if args.run_name and not re.fullmatch(
        r"[A-Za-z0-9_-]+", args.run_name
    ):
        parser.error(
            "--run-name may contain only letters, digits, '-' and '_'"
        )

    if args.augment and not args.run_name:
        parser.error("--augment requires --run-name")

    if args.scale_off and not args.augment:
        parser.error("--scale-off requires --augment")

    set_seed(args.seed)
    device = torch.device("cpu")

    augment_config = None

    if args.augment:
        if args.scale_off:
            augment_config = AugmentationConfig(
                scale_range=(1.0, 1.0)
            )
        else:
            augment_config = AugmentationConfig()

    train_loader = make_loader(
        "train",
        args.batch_size,
        shuffle=True,
        augment=args.augment,
        augment_seed=args.seed,
        augment_config=augment_config,
        view=args.view,
    )

    val_loader = make_loader(
        "validation",
        args.batch_size,
        shuffle=False,
        view=args.view,
    )

    model = UNet().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    criterion = nn.BCEWithLogitsLoss()

    checkpoint_dir = os.path.join("outputs", "checkpoints")

    run_suffix = f"_{args.run_name}" if args.run_name else ""
    view_prefix = args.view.lower()

    latest_checkpoint_path = os.path.join(
        checkpoint_dir,
        f"unet_{view_prefix}_latest{run_suffix}.pth",
    )

    if args.max_val_batches == 0:
        validation_protocol = "full_validation"
    else:
        validation_protocol = (
            f"limited_validation_{args.max_val_batches}_batches"
        )

    best_checkpoint_path = os.path.join(
        checkpoint_dir,
        f"unet_{view_prefix}_best_{validation_protocol}{run_suffix}.pth",
    )

    best_dice = load_best_dice(
        best_checkpoint_path,
        validation_protocol,
        augment=args.augment,
        augment_config=augment_config,
        view=args.view,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Device: {device}")
    print(f"View: {args.view}")
    print(f"Seed: {args.seed}")
    print(f"Batch size: {args.batch_size}")
    print("Learning rate: 0.001")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Model parameters: {parameter_count}")
    print(f"Max train batches: {args.max_train_batches}")
    print(f"Max validation batches: {args.max_val_batches}")
    print(f"Validation protocol: {validation_protocol}")
    print(f"Augment: {args.augment}")
    print(f"Scale variation disabled: {args.scale_off}")
    print(f"Augmentation config: {augment_config}")
    print(f"Run name: {args.run_name or '(none)'}")
    print(f"Latest checkpoint: {latest_checkpoint_path}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Best validation Dice for this configuration: {best_dice:.4f}")

    for epoch in range(args.epochs):
        model.train()

        batch_losses = []

        for batch_index, batch in enumerate(train_loader):
            if (
                args.max_train_batches > 0
                and batch_index >= args.max_train_batches
            ):
                break

            images = batch["image"].unsqueeze(1).to(device)
            masks = batch["mask"].unsqueeze(1).float().to(device)

            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            current_batch_size = images.shape[0]

            batch_losses.append(
                (loss.item(), current_batch_size)
            )

        if not batch_losses:
            raise ValueError("No training batches were processed.")

        if (
            args.max_val_batches > 0
            and args.max_val_batches < len(val_loader)
        ):
            validation_batches = []

            for index, batch in enumerate(val_loader):
                if index >= args.max_val_batches:
                    break

                validation_batches.append(batch)

            val_metrics = evaluate(
                model,
                validation_batches,
                device,
            )
        else:
            val_metrics = evaluate(
                model,
                val_loader,
                device,
            )

        train_loss = sample_weighted_mean_loss(batch_losses)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_dice={val_metrics['dice']:.4f} | "
            f"val_iou={val_metrics['iou']:.4f}"
        )

        save_checkpoint(
            latest_checkpoint_path,
            model,
            optimizer,
            epoch + 1,
            val_metrics,
            args.seed,
            validation_protocol,
            augment=args.augment,
            augment_config=augment_config,
            run_name=args.run_name,
            view=args.view,
        )

        current_dice = val_metrics["dice"]

        if current_dice > best_dice:
            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                epoch + 1,
                val_metrics,
                args.seed,
                validation_protocol,
                augment=args.augment,
                augment_config=augment_config,
                run_name=args.run_name,
                view=args.view,
            )

            best_dice = current_dice

            print(f"New best validation Dice: {best_dice:.4f}")

        else:
            print(
                f"Best validation Dice remains: {best_dice:.4f}"
            )


if __name__ == "__main__":
    main()

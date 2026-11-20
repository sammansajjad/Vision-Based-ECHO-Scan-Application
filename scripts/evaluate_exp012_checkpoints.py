
"""Independent evaluation of EXP-012 best validation checkpoints.

Protocol:
- CAMUS official validation split only
- 4CH view, ED and ES phases
- Six existing best checkpoints (3 seeds x 2 conditions)
- CPU inference
- Raw binary predictions at threshold 0.50
- No postprocessing or retraining
"""

from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.metrics import dice_coefficient, iou_score
from cv_pipeline.models.unet import UNet
from cv_pipeline.prediction import logits_to_binary_masks


ROOT = Path(".")
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
OUTPUT_DIR = ROOT / "outputs" / "evaluations" / "exp012"

SEEDS = (42, 123, 2026)
CONDITIONS = ("base", "aug")
PHASES = ("ED", "ES")

PROTOCOL = "full_validation"
EXPECTED_PATIENTS = 50
EXPECTED_FRAMES = 100

BATCH_SIZE = 2
THRESHOLD = 0.50
METRIC_TOLERANCE = 1e-6


def checkpoint_path(condition: str, seed: int) -> Path:
    """Return the exact expected best checkpoint path."""
    return CHECKPOINT_DIR / (
        f"unet_4ch_best_full_validation_exp012_"
        f"{condition}_s{seed}.pth"
    )


def validate_checkpoint_metadata(
    checkpoint: dict,
    condition: str,
    seed: int,
) -> None:
    """Reject checkpoints that do not match the experiment configuration."""

    expected_augment = condition == "aug"
    expected_run_name = f"exp012_{condition}_s{seed}"

    checks = {
        "seed": seed,
        "augment": expected_augment,
        "run_name": expected_run_name,
        "validation_protocol": PROTOCOL,
    }

    for key, expected in checks.items():
        actual = checkpoint.get(key)

        if actual != expected:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: "
                f"expected {expected!r}, got {actual!r}"
            )

    epoch = checkpoint.get("epoch")

    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"Invalid checkpoint epoch: {epoch!r}")

    metrics = checkpoint.get("val_metrics")

    if not isinstance(metrics, dict):
        raise ValueError("Checkpoint val_metrics must be a dictionary")

    for metric in ("dice", "iou", "loss"):
        value = metrics.get(metric)

        if not isinstance(value, (int, float)):
            raise ValueError(f"Invalid checkpoint metric: {metric}")

        if not np.isfinite(float(value)):
            raise ValueError(f"Non-finite checkpoint metric: {metric}")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model_state_dict")


def load_experiment_checkpoints() -> dict:
    """Load and validate exactly six best full-validation checkpoints."""

    checkpoints = {}

    for condition in CONDITIONS:
        for seed in SEEDS:
            path = checkpoint_path(condition, seed)

            if not path.is_file():
                raise FileNotFoundError(
                    f"Expected checkpoint is missing: {path}"
                )

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            validate_checkpoint_metadata(
                checkpoint,
                condition,
                seed,
            )

            checkpoints[(condition, seed)] = checkpoint

            print(
                f"Verified: {path.name} | "
                f"epoch={checkpoint['epoch']} | "
                f"Dice={checkpoint['val_metrics']['dice']:.6f}"
            )

    expected_count = len(CONDITIONS) * len(SEEDS)

    if len(checkpoints) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} checkpoints, "
            f"found {len(checkpoints)}"
        )

    return checkpoints


def load_validation_dataset() -> CAMUSDataset:
    """Load the official validation patients and ED/ES frames."""

    dataset = CAMUSDataset(
        split="validation",
        view="4CH",
        phases=PHASES,
        target_size=(256, 256),
        augment=False,
    )

    if len(dataset.patient_ids) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} validation patients, "
            f"found {len(dataset.patient_ids)}"
        )

    if len(dataset) != EXPECTED_FRAMES:
        raise RuntimeError(
            f"Expected {EXPECTED_FRAMES} validation frames, "
            f"found {len(dataset)}"
        )

    if len(set(dataset.patient_ids)) != EXPECTED_PATIENTS:
        raise RuntimeError("Duplicate validation patient IDs detected")

    if len(set(dataset.samples)) != len(dataset.samples):
        raise RuntimeError("Duplicate patient-phase samples detected")

    expected_samples = {
        (patient_id, phase)
        for patient_id in dataset.patient_ids
        for phase in PHASES
    }

    if set(dataset.samples) != expected_samples:
        raise RuntimeError(
            "Validation dataset does not contain exactly "
            "one ED and one ES sample per patient"
        )

    print(
        f"Validation dataset verified: "
        f"{len(dataset.patient_ids)} patients, {len(dataset)} frames"
    )

    return dataset


def evaluate_one_checkpoint(
    dataset: CAMUSDataset,
    checkpoint: dict,
    condition: str,
    seed: int,
) -> tuple[list[dict], dict]:
    """Independently evaluate one checkpoint."""

    model = UNet().to("cpu")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    records = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].unsqueeze(1)
            masks = batch["mask"].unsqueeze(1)

            logits = model(images)

            predictions = logits_to_binary_masks(
                logits,
                threshold=THRESHOLD,
            ).cpu().numpy()

            truths = masks.cpu().numpy()

            for index in range(len(predictions)):
                prediction = predictions[index, 0].astype(np.uint8)
                truth = truths[index, 0].astype(np.uint8)

                records.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "run_name": checkpoint["run_name"],
                        "epoch": checkpoint["epoch"],
                        "patient_id": batch["patient_id"][index],
                        "view": batch["view"][index],
                        "phase": batch["phase"][index],
                        "dice": dice_coefficient(prediction, truth),
                        "iou": iou_score(prediction, truth),
                    }
                )

    keys = [
        (record["patient_id"], record["phase"])
        for record in records
    ]

    if len(records) != EXPECTED_FRAMES:
        raise RuntimeError(
            f"Expected {EXPECTED_FRAMES} records, got {len(records)}"
        )

    if len(set(keys)) != EXPECTED_FRAMES:
        raise RuntimeError("Duplicate patient-phase results detected")

    if set(keys) != set(dataset.samples):
        raise RuntimeError("Evaluation patient-phase coverage mismatch")

    summary = {
        "dice": float(np.mean([record["dice"] for record in records])),
        "iou": float(np.mean([record["iou"] for record in records])),
    }

    saved_metrics = checkpoint["val_metrics"]

    for metric in ("dice", "iou"):
        difference = abs(summary[metric] - saved_metrics[metric])

        if difference > METRIC_TOLERANCE:
            raise RuntimeError(
                f"Independent {metric} mismatch: "
                f"computed={summary[metric]:.10f}, "
                f"checkpoint={saved_metrics[metric]:.10f}, "
                f"difference={difference:.10f}"
            )

    print(
        f"Independent evaluation verified | "
        f"{condition} seed {seed} | "
        f"Dice={summary['dice']:.6f} | "
        f"IoU={summary['iou']:.6f}"
    )

    return records, summary


def aggregate_results(
    records: list[dict],
    expected_patient_ids: set,
) -> dict:
    """Calculate phase, patient, seed, and paired experiment summaries."""

    phase_groups = {}
    patient_groups = {}
    run_groups = {}

    for record in records:
        condition = record["condition"]
        seed = record["seed"]
        patient_id = record["patient_id"]
        phase = record["phase"]

        run_groups.setdefault((condition, seed), []).append(record)

        phase_key = (condition, seed, phase)
        phase_groups.setdefault(phase_key, []).append(record)

        patient_key = (condition, seed, patient_id)
        patient_groups.setdefault(patient_key, []).append(record)

    expected_run_keys = {
        (condition, seed)
        for condition in CONDITIONS
        for seed in SEEDS
    }

    if set(run_groups) != expected_run_keys:
        raise RuntimeError("Missing or unexpected experiment runs")

    # ---------------------------------------------------------
    # Phase-level summaries
    # ---------------------------------------------------------

    phase_summary = []

    for condition in CONDITIONS:
        for seed in SEEDS:
            for phase in PHASES:
                group = phase_groups.get((condition, seed, phase), [])

                if len(group) != EXPECTED_PATIENTS:
                    raise RuntimeError(
                        f"Expected 50 {phase} frames for "
                        f"{condition} seed {seed}, found {len(group)}"
                    )

                patient_ids = {
                    record["patient_id"]
                    for record in group
                }

                if patient_ids != expected_patient_ids:
                    raise RuntimeError(
                        f"Patient coverage mismatch in {phase}: "
                        f"{condition} seed {seed}"
                    )

                phase_summary.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "phase": phase,
                        "frames": len(group),
                        "mean_dice": float(
                            np.mean([r["dice"] for r in group])
                        ),
                        "mean_iou": float(
                            np.mean([r["iou"] for r in group])
                        ),
                    }
                )

    # ---------------------------------------------------------
    # Patient-level summaries
    # ---------------------------------------------------------

    patient_summary = []

    for condition in CONDITIONS:
        for seed in SEEDS:
            run_patients = {
                patient_id
                for (group_condition, group_seed, patient_id)
                in patient_groups
                if group_condition == condition and group_seed == seed
            }

            if run_patients != expected_patient_ids:
                raise RuntimeError(
                    f"Patient coverage mismatch for {condition} seed {seed}"
                )

            for patient_id in sorted(expected_patient_ids):
                group = patient_groups[(condition, seed, patient_id)]

                if len(group) != 2:
                    raise RuntimeError(
                        f"Expected exactly two phases for {patient_id}, "
                        f"{condition} seed {seed}"
                    )

                phase_metrics = {
                    record["phase"]: record
                    for record in group
                }

                if set(phase_metrics) != set(PHASES):
                    raise RuntimeError(
                        f"Incomplete phases for {condition}, seed {seed}, "
                        f"patient {patient_id}"
                    )

                ed = phase_metrics["ED"]
                es = phase_metrics["ES"]

                patient_summary.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "patient_id": patient_id,
                        "ed_dice": ed["dice"],
                        "es_dice": es["dice"],
                        "mean_dice": (ed["dice"] + es["dice"]) / 2.0,
                        "ed_iou": ed["iou"],
                        "es_iou": es["iou"],
                        "mean_iou": (ed["iou"] + es["iou"]) / 2.0,
                    }
                )

    # ---------------------------------------------------------
    # Seed-level summaries
    # ---------------------------------------------------------

    seed_summary = []

    for condition in CONDITIONS:
        for seed in SEEDS:
            group = run_groups[(condition, seed)]

            if len(group) != EXPECTED_FRAMES:
                raise RuntimeError(
                    f"Expected 100 frames for {condition} seed {seed}, "
                    f"found {len(group)}"
                )

            patient_group = [
                row for row in patient_summary
                if row["condition"] == condition
                and row["seed"] == seed
            ]

            if len(patient_group) != EXPECTED_PATIENTS:
                raise RuntimeError(
                    f"Expected 50 patients for {condition} seed {seed}"
                )

            seed_summary.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "frames": len(group),
                    "patients": len(patient_group),
                    "mean_frame_dice": float(
                        np.mean([r["dice"] for r in group])
                    ),
                    "mean_frame_iou": float(
                        np.mean([r["iou"] for r in group])
                    ),
                    "mean_patient_dice": float(
                        np.mean([r["mean_dice"] for r in patient_group])
                    ),
                    "mean_patient_iou": float(
                        np.mean([r["mean_iou"] for r in patient_group])
                    ),
                }
            )

    # ---------------------------------------------------------
    # Paired seed-level comparison
    # ---------------------------------------------------------

    paired_seed_summary = []

    for seed in SEEDS:
        base = next(
            row for row in seed_summary
            if row["condition"] == "base" and row["seed"] == seed
        )

        aug = next(
            row for row in seed_summary
            if row["condition"] == "aug" and row["seed"] == seed
        )

        paired_seed_summary.append(
            {
                "seed": seed,
                "baseline_dice": base["mean_frame_dice"],
                "augmentation_dice": aug["mean_frame_dice"],
                "dice_difference_aug_minus_base": (
                    aug["mean_frame_dice"] - base["mean_frame_dice"]
                ),
                "baseline_iou": base["mean_frame_iou"],
                "augmentation_iou": aug["mean_frame_iou"],
                "iou_difference_aug_minus_base": (
                    aug["mean_frame_iou"] - base["mean_frame_iou"]
                ),
                "baseline_patient_dice": base["mean_patient_dice"],
                "augmentation_patient_dice": aug["mean_patient_dice"],
                "patient_dice_difference_aug_minus_base": (
                    aug["mean_patient_dice"] - base["mean_patient_dice"]
                ),
            }
        )

    # ---------------------------------------------------------
    # Paired patient-level comparison
    # ---------------------------------------------------------

    paired_patient_summary = []

    for seed in SEEDS:
        for patient_id in sorted(expected_patient_ids):
            base = next(
                row for row in patient_summary
                if row["condition"] == "base"
                and row["seed"] == seed
                and row["patient_id"] == patient_id
            )

            aug = next(
                row for row in patient_summary
                if row["condition"] == "aug"
                and row["seed"] == seed
                and row["patient_id"] == patient_id
            )

            paired_patient_summary.append(
                {
                    "seed": seed,
                    "patient_id": patient_id,
                    "baseline_mean_dice": base["mean_dice"],
                    "augmentation_mean_dice": aug["mean_dice"],
                    "dice_difference_aug_minus_base": (
                        aug["mean_dice"] - base["mean_dice"]
                    ),
                    "baseline_mean_iou": base["mean_iou"],
                    "augmentation_mean_iou": aug["mean_iou"],
                    "iou_difference_aug_minus_base": (
                        aug["mean_iou"] - base["mean_iou"]
                    ),
                }
            )

    if len(paired_patient_summary) != (
        len(SEEDS) * EXPECTED_PATIENTS
    ):
        raise RuntimeError("Paired patient summary has incorrect row count")

    # ---------------------------------------------------------
    # Overall summaries across seeds
    # ---------------------------------------------------------

    overall_summary = []

    for condition in CONDITIONS:
        group = [
            row for row in seed_summary
            if row["condition"] == condition
        ]

        for metric in (
            "mean_frame_dice",
            "mean_frame_iou",
            "mean_patient_dice",
            "mean_patient_iou",
        ):
            values = [row[metric] for row in group]

            overall_summary.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "mean_across_seeds": float(np.mean(values)),
                    "sd_across_seeds": float(np.std(values, ddof=1)),
                    "seed_count": len(values),
                }
            )

    for metric in (
        "dice_difference_aug_minus_base",
        "iou_difference_aug_minus_base",
        "patient_dice_difference_aug_minus_base",
    ):
        values = [row[metric] for row in paired_seed_summary]

        overall_summary.append(
            {
                "condition": "paired_aug_minus_base",
                "metric": metric,
                "mean_across_seeds": float(np.mean(values)),
                "sd_across_seeds": float(np.std(values, ddof=1)),
                "seed_count": len(values),
            }
        )

    return {
        "phase_summary": phase_summary,
        "patient_summary": patient_summary,
        "seed_summary": seed_summary,
        "paired_seed_summary": paired_seed_summary,
        "paired_patient_summary": paired_patient_summary,
        "overall_summary": overall_summary,
    }


def build_checkpoint_summary(
    checkpoints: dict,
    independent_summaries: dict,
) -> list[dict]:
    """Combine checkpoint metadata with independently recomputed metrics."""

    rows = []

    for condition in CONDITIONS:
        for seed in SEEDS:
            checkpoint = checkpoints[(condition, seed)]
            independent = independent_summaries[(condition, seed)]

            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "run_name": checkpoint["run_name"],
                    "selected_epoch": checkpoint["epoch"],
                    "checkpoint_val_dice": checkpoint["val_metrics"]["dice"],
                    "independent_dice": independent["dice"],
                    "checkpoint_val_iou": checkpoint["val_metrics"]["iou"],
                    "independent_iou": independent["iou"],
                    "checkpoint_val_loss": checkpoint["val_metrics"]["loss"],
                    "threshold": THRESHOLD,
                    "protocol": PROTOCOL,
                }
            )

    return rows


def write_csv(filename: str, rows: list[dict]) -> Path:
    """Write a list of dictionaries to a CSV file."""

    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {filename}")

    path = OUTPUT_DIR / filename

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path} | rows={len(rows)}")

    return path


def main() -> None:
    """Run independent evaluation and save all EXP-012 analysis tables."""

    print("EXP-012 INDEPENDENT CHECKPOINT EVALUATION")
    print("=" * 65)

    torch.set_num_threads(2)

    checkpoints = load_experiment_checkpoints()
    dataset = load_validation_dataset()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    expected_patient_ids = set(dataset.patient_ids)

    all_records = []
    independent_summaries = {}

    print("\nStarting independent CPU inference...")
    print(f"Checkpoints: {len(checkpoints)}")
    print(f"Validation frames per checkpoint: {len(dataset)}")
    print(f"Threshold: {THRESHOLD:.2f}")
    print()

    for condition in CONDITIONS:
        for seed in SEEDS:
            checkpoint = checkpoints[(condition, seed)]

            records, summary = evaluate_one_checkpoint(
                dataset=dataset,
                checkpoint=checkpoint,
                condition=condition,
                seed=seed,
            )

            all_records.extend(records)
            independent_summaries[(condition, seed)] = summary

    expected_total_records = (
        len(CONDITIONS) * len(SEEDS) * EXPECTED_FRAMES
    )

    if len(all_records) != expected_total_records:
        raise RuntimeError(
            f"Expected {expected_total_records} total frame records, "
            f"found {len(all_records)}"
        )

    print("\nAll six independent evaluations passed.")

    results = aggregate_results(
        records=all_records,
        expected_patient_ids=expected_patient_ids,
    )

    checkpoint_summary = build_checkpoint_summary(
        checkpoints,
        independent_summaries,
    )

    # Save seven separate analysis tables.
    write_csv("exp012_frame_results.csv", all_records)

    write_csv(
        "exp012_checkpoint_summary.csv",
        checkpoint_summary,
    )

    write_csv(
        "exp012_phase_summary.csv",
        results["phase_summary"],
    )

    write_csv(
        "exp012_patient_summary.csv",
        results["patient_summary"],
    )

    write_csv(
        "exp012_seed_summary.csv",
        results["seed_summary"],
    )

    write_csv(
        "exp012_paired_seed_summary.csv",
        results["paired_seed_summary"],
    )

    write_csv(
        "exp012_paired_patient_summary.csv",
        results["paired_patient_summary"],
    )

    write_csv(
        "exp012_overall_summary.csv",
        results["overall_summary"],
    )

    print("\n" + "=" * 65)
    print("EXP-012 INDEPENDENT EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Total frame records: {len(all_records)}")
    print(f"Independent checkpoints: {len(independent_summaries)}")
    print(f"Phase summary rows: {len(results['phase_summary'])}")
    print(f"Patient summary rows: {len(results['patient_summary'])}")
    print(f"Seed summary rows: {len(results['seed_summary'])}")
    print(
        f"Paired patient rows: "
        f"{len(results['paired_patient_summary'])}"
    )
    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

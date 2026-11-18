
"""Independent lab reproduction of baseline CAMUS validation evaluation.

Protocol:
- Official CAMUS validation split
- 4CH view, ED and ES phases
- Original baseline checkpoint
- CPU inference
- Raw predictions, threshold 0.50
- No postprocessing or augmentation

Exports one CSV row per validation frame.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.metrics import dice_coefficient, iou_score
from cv_pipeline.models.unet import UNet
from cv_pipeline.prediction import logits_to_binary_masks


# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/unet_4ch_best_full_validation.pth"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "ed407c0f4f20e04f52d973c9054b9071b78a3db50ed9c117f350199d2f816ec4"
)

CSV_PATH = Path(
    "outputs/evaluations/lab_validation_reproducibility_v3.csv"
)


EXPECTED_PATIENTS = 50
EXPECTED_FRAMES = 100
EXPECTED_PHASE_COUNTS = {"ED": 50, "ES": 50}

THRESHOLD = 0.50
DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# 2. Validate paths and dataset
# ---------------------------------------------------------

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint_hash = hashlib.sha256(
    CHECKPOINT_PATH.read_bytes()
).hexdigest()

if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
    raise ValueError(
        "Checkpoint SHA-256 mismatch. "
        "The evaluation checkpoint is not the verified baseline."
    )

print("Checkpoint SHA-256: VERIFIED")

if not CSV_PATH.parent.is_dir():
    raise FileNotFoundError(
        f"Output directory not found: {CSV_PATH.parent}"
    )

if CSV_PATH.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing CSV: {CSV_PATH}"
    )

dataset = CAMUSDataset(
    split="validation",
    view="4CH",
    phases=("ED", "ES"),
)

if dataset.split != "validation":
    raise ValueError("Only the validation split is permitted.")

if dataset.view != "4CH":
    raise ValueError("Expected 4CH view.")

if dataset.phases != ("ED", "ES"):
    raise ValueError("Expected ED and ES phases.")

if dataset.augment:
    raise ValueError("Augmentation must be disabled.")

if len(dataset.patient_ids) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected {EXPECTED_PATIENTS} patients, "
        f"found {len(dataset.patient_ids)}."
    )

if len(set(dataset.patient_ids)) != EXPECTED_PATIENTS:
    raise ValueError("Duplicate patient IDs detected.")

if len(dataset) != EXPECTED_FRAMES:
    raise ValueError(
        f"Expected {EXPECTED_FRAMES} frames, found {len(dataset)}."
    )

print("LAB VALIDATION REPRODUCIBILITY EVALUATION")
print("-" * 60)
print("Dataset integrity: PASSED")
print("Split:", dataset.split)
print("View:", dataset.view)
print("Phases:", dataset.phases)
print("Patients:", len(dataset.patient_ids))
print("Frames:", len(dataset))
print("Augmentation:", dataset.augment)


# ---------------------------------------------------------
# 3. Load and validate the original baseline checkpoint
# ---------------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True,
)

if not isinstance(checkpoint, dict):
    raise TypeError(
        "Checkpoint must contain a metadata dictionary."
    )

required_metadata = {
    "epoch",
    "model_state_dict",
    "val_metrics",
    "seed",
    "validation_protocol",
}

missing_metadata = required_metadata - set(checkpoint.keys())

if missing_metadata:
    raise ValueError(
        f"Missing checkpoint metadata: {sorted(missing_metadata)}"
    )

if checkpoint["epoch"] != 1:
    raise ValueError("Unexpected checkpoint epoch.")

if checkpoint["seed"] != 42:
    raise ValueError("Unexpected checkpoint seed.")

if checkpoint["validation_protocol"] != "full_validation":
    raise ValueError("Unexpected validation protocol.")

val_metrics = checkpoint["val_metrics"]

if not isinstance(val_metrics, dict):
    raise TypeError(
        "Checkpoint validation metrics must be a dictionary."
    )

expected_metrics = {
    "dice": 0.8717586954626387,
    "iou": 0.7774530971806173,
    "loss": 0.16523663997650145,
}

for metric_name, expected_value in expected_metrics.items():
    actual_value = val_metrics.get(metric_name)

    if actual_value is None or not np.isclose(
        actual_value,
        expected_value,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            f"Checkpoint {metric_name} mismatch: "
            f"expected {expected_value}, got {actual_value}"
        )

print("Checkpoint metadata: VERIFIED")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint seed:", checkpoint["seed"])
print("Validation protocol:", checkpoint["validation_protocol"])
print("Stored validation metrics:", val_metrics)

state_dict = checkpoint["model_state_dict"]

model = UNet(
    in_channels=1,
    out_channels=1,
).to(DEVICE)

model.load_state_dict(state_dict)
model.eval()

print("\nCheckpoint loaded:", CHECKPOINT_PATH)
print("Device:", DEVICE)
print("Threshold:", THRESHOLD)


# ---------------------------------------------------------
# 4. Evaluate every validation frame
# ---------------------------------------------------------

frame_results = []
seen_pairs = set()

phase_counts = {
    "ED": 0,
    "ES": 0,
}

patient_results = {}

for index in range(len(dataset)):

    sample = dataset[index]

    patient_id = sample["patient_id"]
    phase = sample["phase"]

    if phase not in ("ED", "ES"):
        raise ValueError(
            f"Unexpected phase {phase!r} for {patient_id}."
        )

    pair = (patient_id, phase)

    if pair in seen_pairs:
        raise ValueError(
            f"Duplicate patient-phase pair: {pair}"
        )

    seen_pairs.add(pair)

    image = sample["image"]
    ground_truth = sample["mask"]

    # Validate input image.

    if image.dtype != np.float32:
        raise TypeError(
            f"Unexpected image dtype for {pair}: {image.dtype}"
        )

    if not np.isfinite(image).all():
        raise ValueError(
            f"Non-finite image values detected for {pair}."
        )

    if image.min() < 0.0 or image.max() > 1.0:
        raise ValueError(
            f"Image values outside [0, 1] for {pair}: "
            f"min={image.min()}, max={image.max()}"
        )

    if image.shape != (256, 256):
        raise ValueError(
            f"Unexpected image shape for {pair}: {image.shape}"
        )

    # Validate ground-truth LV mask.

    if ground_truth.shape != (256, 256):
        raise ValueError(
            f"Unexpected mask shape for {pair}: "
            f"{ground_truth.shape}"
        )

    if ground_truth.dtype != np.uint8:
        raise TypeError(
            f"Unexpected mask dtype for {pair}: "
            f"{ground_truth.dtype}"
        )

    if not np.isin(ground_truth, [0, 1]).all():
        raise ValueError(
            f"Ground-truth mask is not binary for {pair}."
        )

    if ground_truth.sum() == 0:
        raise ValueError(
            f"Ground-truth mask contains no LV pixels for {pair}."
        )

    # Convert image into a model input tensor.

    image_tensor = (
        torch.from_numpy(image)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(DEVICE)
    )

    # Perform raw model inference.

    with torch.inference_mode():

        logits = model(image_tensor)

        if logits.shape != (1, 1, 256, 256):
            raise ValueError(
                f"Unexpected logits shape for {pair}: "
                f"{tuple(logits.shape)}"
            )

        if not torch.isfinite(logits).all().item():
            raise ValueError(
                f"Non-finite logits detected for {pair}."
            )

        prediction_tensor = logits_to_binary_masks(
            logits,
            threshold=THRESHOLD,
        )

    prediction = (
        prediction_tensor.squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
    )

    # Validate predicted mask.

    if prediction.shape != (256, 256):
        raise ValueError(
            f"Unexpected prediction shape for {pair}: "
            f"{prediction.shape}"
        )

    if prediction.dtype != np.uint8:
        raise TypeError(
            f"Unexpected prediction dtype for {pair}: "
            f"{prediction.dtype}"
        )

    if not np.isin(prediction, [0, 1]).all():
        raise ValueError(
            f"Non-binary prediction detected for {pair}."
        )

    # Calculate segmentation metrics.

    dice = dice_coefficient(prediction, ground_truth)
    iou = iou_score(prediction, ground_truth)

    if not np.isfinite(dice) or not np.isfinite(iou):
        raise ValueError(
            f"Non-finite metric detected for {pair}."
        )

    gt_pixels = int(ground_truth.sum())
    pred_pixels = int(prediction.sum())

    frame_results.append({
        "patient_id": patient_id,
        "phase": phase,
        "dice": dice,
        "iou": iou,
        "ground_truth_pixels": gt_pixels,
        "predicted_pixels": pred_pixels,
    })

    if patient_id not in patient_results:
        patient_results[patient_id] = {}

    patient_results[patient_id][phase] = {
        "dice": dice,
        "iou": iou,
    }

    phase_counts[phase] += 1

    if (index + 1) % 20 == 0 or index == len(dataset) - 1:
        print(f"Evaluated {index + 1}/{len(dataset)} frames")


# ---------------------------------------------------------
# 5. Validate complete patient-phase pairing
# ---------------------------------------------------------

if len(seen_pairs) != EXPECTED_FRAMES:
    raise ValueError(
        f"Expected {EXPECTED_FRAMES} unique pairs, "
        f"found {len(seen_pairs)}."
    )

if len(patient_results) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected {EXPECTED_PATIENTS} patients, "
        f"found {len(patient_results)}."
    )
expected_patient_ids = set(dataset.patient_ids)
evaluated_patient_ids = set(patient_results.keys())

if evaluated_patient_ids != expected_patient_ids:
    missing_patients = expected_patient_ids - evaluated_patient_ids
    unexpected_patients = evaluated_patient_ids - expected_patient_ids

    raise ValueError(
        "Dataset and evaluation patient IDs do not match. "
        f"Missing: {sorted(missing_patients)}; "
        f"Unexpected: {sorted(unexpected_patients)}"
    )

print("Patient identity matching: PASSED")
if phase_counts != EXPECTED_PHASE_COUNTS:
    raise ValueError(
        f"Unexpected phase counts: {phase_counts}"
    )

for patient_id, phases in patient_results.items():

    if set(phases) != {"ED", "ES"}:
        raise ValueError(
            f"Incomplete ED/ES pair for {patient_id}."
        )

print("\nPatient-phase integrity: PASSED")
print("Unique pairs:", len(seen_pairs))
print("ED frames:", phase_counts["ED"])
print("ES frames:", phase_counts["ES"])


# ---------------------------------------------------------
# 6. Calculate overall and phase-level statistics
# ---------------------------------------------------------

dice_scores = np.array(
    [row["dice"] for row in frame_results],
    dtype=np.float64,
)

iou_scores = np.array(
    [row["iou"] for row in frame_results],
    dtype=np.float64,
)

patient_mean_dice = np.array([
    (
        patient_results[patient_id]["ED"]["dice"]
        + patient_results[patient_id]["ES"]["dice"]
    ) / 2.0
    for patient_id in sorted(patient_results)
])
# Verify recomputed aggregate metrics against checkpoint metadata.

recomputed_metrics = {
    "dice": float(dice_scores.mean()),
    "iou": float(iou_scores.mean()),
}

for metric_name, actual_value in recomputed_metrics.items():

    expected_value = expected_metrics[metric_name]

    if not np.isclose(
        actual_value,
        expected_value,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError(
            f"Recomputed {metric_name} mismatch: "
            f"expected {expected_value}, got {actual_value}"
        )

print("Recomputed aggregate metrics: VERIFIED")
print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

print("\nFrame-level overall:")
print(f"Mean Dice:   {dice_scores.mean():.6f}")
print(f"Median Dice: {np.median(dice_scores):.6f}")
print(f"Mean IoU:    {iou_scores.mean():.6f}")
print(f"Median IoU:  {np.median(iou_scores):.6f}")

for phase in ("ED", "ES"):

    phase_rows = [
        row for row in frame_results
        if row["phase"] == phase
    ]

    phase_dice = np.array(
        [row["dice"] for row in phase_rows],
        dtype=np.float64,
    )

    phase_iou = np.array(
        [row["iou"] for row in phase_rows],
        dtype=np.float64,
    )

    print(f"\n{phase} results:")
    print(f"Frames:      {len(phase_rows)}")
    print(f"Mean Dice:   {phase_dice.mean():.6f}")
    print(f"Mean IoU:    {phase_iou.mean():.6f}")

print("\nPatient-level mean Dice:")
print(f"Mean:   {patient_mean_dice.mean():.6f}")
print(f"Median: {np.median(patient_mean_dice):.6f}")
print(f"Std:    {patient_mean_dice.std(ddof=0):.6f}")
print(f"Min:    {patient_mean_dice.min():.6f}")
print(f"Max:    {patient_mean_dice.max():.6f}")


# ---------------------------------------------------------
# 7. Export frame-level CSV
# ---------------------------------------------------------

fieldnames = [
    "patient_id",
    "phase",
    "dice",
    "iou",
    "ground_truth_pixels",
    "predicted_pixels",
]

with CSV_PATH.open(
    "x",
    newline="",
    encoding="utf-8",
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(frame_results)


# ---------------------------------------------------------
# 8. Final summary
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("LAB VALIDATION EVALUATION COMPLETED")
print("=" * 60)
print("Frames evaluated:", len(frame_results))
print("Patients evaluated:", len(patient_results))
print("Failed samples: 0")
print("CSV exported:", CSV_PATH)
print("Evaluation status: PASSED")

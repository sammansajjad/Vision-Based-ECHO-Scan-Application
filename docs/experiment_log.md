# Experiment Log

## EXP-001 - CAMUS 4CH Sequence and Ground-Truth Inspection

### Purpose

Understand the relationship between ECHO 4CH image sequences and their ground-truth segmentation masks.

### Dataset

CAMUS public dataset.

### Patients Inspected

- `patient0001`
- `patient0002`
- `patient0003`

### Observed Evidence

- The inspected 4CH image data contains multiple cardiac frames.
- Spatial dimensions varied between the three inspected patients:
  - `patient0001`: 549 × 389
  - `patient0002`: 748 × 584
  - `patient0003`: 591 × 487
- Sequence lengths varied between the three inspected patients:
  - `patient0001`: 20 frames
  - `patient0002`: 15 frames
  - `patient0003`: 21 frames
- For all three inspected patients, image and ground-truth sequence dimensions matched.
- Ground-truth masks contained labels 0, 1, 2, and 3:
  - Label 0: background
  - Label 1: LV cavity
  - Label 2: LV myocardium
  - Label 3: left atrium
- ED and ES correspond to different cardiac frames.
- The ES frame number is patient-specific and is available from `Info_4CH.cfg`.
- The inspection script was updated to read the ES frame from metadata instead of assuming a fixed frame number.
- For `patient0001`, the LV cavity pixel count was:
  - ED: 33,363 pixels
  - ES: 18,261 pixels

### Interpretation

The inspected CAMUS examples show that both spatial dimensions and sequence length can vary between patients. Therefore, the inspection pipeline should not assume a fixed image size or a fixed number of frames.

The ES frame should be obtained from patient metadata rather than assumed to occur at a fixed frame index.

The LV cavity pixel counts at ED and ES differed for `patient0001`, with fewer LV cavity pixels at ES. These values are 2D pixel counts and are not physical volume measurements.

### Limitations

- Only the first three inspected patients are included in this experiment.
- These observations must not be generalized to the entire CAMUS dataset without further inspection.

### Status

Completed.

---

## EXP-002 - CAMUS Expert Image-Quality Label Survey

### Purpose

Identify which expert image-quality labels exist in CAMUS and how common they are before designing an automatic quality check.

### Method

`scripts/survey_camus_quality.py` reads `ImageQuality` from `Info_2CH.cfg` and `Info_4CH.cfg` for every patient folder, using `read_camus_image_quality`. No images were read and no raw data was modified.

### Observed Evidence

- 500 patient folders were found; there were 0 read errors.
- 4CH:
  - Good: 288 (57.6%)
  - Medium: 165 (33.0%)
  - Poor: 47 (9.4%)
- 2CH:
  - Good: 217 (43.4%)
  - Medium: 214 (42.8%)
  - Poor: 69 (13.8%)

### Interpretation

CAMUS provides a three-level expert quality label per patient and view. Poor images are a minority in 4CH, so any later comparison must report group sizes and must not rely on overall accuracy alone.

### Limitations

- The label is expert-assigned, and its exact criteria are not documented in the project files inspected.
- It is not yet known whether image measurements, such as sharpness or contrast, separate Good from Poor.
- This survey does not establish clinical validity.

### Status

Completed.

---

## EXP-003 - Global Sharpness (Laplacian Variance) vs Expert Quality Label

### Purpose

Test whether a simple whole-image sharpness measure separates CAMUS Good, Medium, and Poor images.

### Method

`scripts/exp003_sharpness_by_quality.py` computed `laplacian_variance` from `src/cv_pipeline/quality_metrics.py` on the unmodified ED frame of every 4CH patient, using two variants: raw pixel values and per-image min-max scaling. Scaling was performed inside the experiment only.

Groups were compared by median, interquartile range (IQR), and area under the receiver operating characteristic curve (AUC). Per-patient values were saved to `data/processed/exp003_sharpness_4ch_ed.csv`, which is git-ignored.

### Observed Evidence

- 500 of 500 patients processed, with 0 errors.
- Pixel minimum was 0 for every frame; pixel maximum ranged from 204 to 255.
- Raw variant median:
  - Good: 315.6 (n = 288)
  - Medium: 301.0 (n = 165)
  - Poor: 295.7 (n = 47)
- Raw AUC:
  - Good vs Poor: 0.552
  - Good vs Medium: 0.532
  - Medium vs Poor: 0.522
- Min-max variant AUC:
  - Good vs Poor: 0.555
  - Good vs Medium: 0.525
  - Medium vs Poor: 0.535
- Group ranges overlapped substantially.

### Interpretation

Global Laplacian variance was only slightly better than chance at separating the expert quality groups in this experiment. The results did not justify a threshold, and no sharpness threshold was added to the pipeline.

### Limitations

- Only 4CH ED frames and one sharpness metric were tested.
- The measure includes the area outside the ultrasound sector and speckle noise.
- Confidence intervals were not computed; the Poor group was small (n = 47).
- The criteria behind the expert quality labels are not known.

### Status

Completed. Negative result.

---

## EXP-004 - Full CAMUS Image–Mask Integrity Audit

### Purpose

Verify the structural integrity of the dedicated CAMUS end-diastolic (ED) and end-systolic (ES) image and ground-truth mask pairs across both 2CH and 4CH views for all patients in the official dataset split.

### Method

`scripts/audit_camus_dataset.py` loaded the official training, validation, and testing patient lists and checked the corresponding patient directories.

For each patient, the script checked the dedicated image–mask pairs for both views and both phases. Checks included file existence, NIfTI loading, 2D dimensionality, matching image and mask shapes, matching affine matrices, finite array values, and mask labels restricted to `{0, 1, 2, 3}`. The audit did not modify raw dataset files.

### Observed Evidence

- Training split: 400 patients.
- Validation split: 50 patients.
- Testing split: 50 patients.
- Unique patient IDs across all splits: 500.
- Duplicate IDs within split files: 0.
- Overlap between split files: 0.
- Patient directories missing from the split lists: 0.
- Split IDs missing corresponding patient directories: 0.
- Expected dedicated image–mask pairs checked: 2,000.
- Pairs with errors: 0.
- Reported errors: 0.
- Audit result: PASS.

### Interpretation

All 2,000 expected dedicated image–mask pairs passed the structural checks implemented in the audit script. The official patient split lists were disjoint and collectively corresponded to all 500 patient directories found on disk.

The official patient-level split provides a structurally verified starting partition for subsequent experiments. This audit alone does not establish annotation suitability or the validity of any evaluation protocol.

### Limitations

- The audit verifies structural integrity, including file availability, successful NIfTI loading, dimensional consistency, image–mask shape and affine agreement, finite array values, and permitted annotation labels. It does not establish anatomical correctness, annotation quality, or clinical suitability.
- Binary LV-cavity mask conversion was implemented in `src/cv_pipeline/mask_utils.py` and covered by unit tests. CAMUS label `1` is mapped to foreground; all other valid CAMUS labels are mapped to background.
- Image and binary-mask transformation was implemented in `src/cv_pipeline/model_input.py` using aspect-ratio-preserving resizing, centered zero-padding, linear interpolation for images, and nearest-neighbor interpolation for masks.
- Paired image–mask transformation was integration-tested on six selected CAMUS 4CH frames: ED and ES for `patient0001`, `patient0002`, and `patient0003`. The transformation was not audited across all 2,000 image–mask pairs.
- The reported test suite covers unit tests and selected real-data integration tests. It does not measure segmentation-model performance.
- No segmentation-accuracy, diagnostic-performance, or clinical-validity claim is supported by these experiments.

### Status

Completed: structural dataset audit and initial preprocessing/segmentation-input preparation.

The full test suite passed 42 tests, including unit tests and real-data integration tests. This verifies the behavior covered by those tests; it does not establish segmentation accuracy or clinical validity.

---

## CAMUS Orientation and Model-Input Geometry Decision

### Purpose

Investigate whether the transpose used in CAMUS visualization indicates an orientation problem in the loaded image arrays, and determine whether changes are required before implementing the LV segmentation training loader.

### Method

The following components were inspected:

- `src/cv_pipeline/camus_adapter.py`
- `scripts/visualize_camus_frame.py`
- `src/cv_pipeline/model_input.py`
- `tests/test_model_input.py`
- `tests/test_real_data.py`

For `patient0003_4CH_ED.nii.gz`, the NIfTI array shape, affine matrix, axis codes, and header spacing were inspected. The existing visualization and model-input transformation tests were also reviewed.

### Observed Evidence

- The loaded image array shape was `(591, 487)`.
- The reported header zooms were approximately `(0.308, 0.308)` mm along the two array axes.
- `nib.aff2axcodes()` returned `('L', 'P', 'S')` for the image affine. The image array itself is two-dimensional; the third code describes the third coordinate direction represented by the affine, not a third array dimension.
- The adapter loads the image and mask without an explicit transpose or flip.
- The adapter checks that the image and mask have matching shapes and affine matrices.
- `visualize_camus_frame.py` transposes both arrays for display using `image.T` and `mask.T`. The loaded arrays remain unchanged.
- Visual inspection confirmed that the displayed LV mask aligned with the visible LV cavity for the inspected frame.
- All six tests in `tests.test_model_input` passed.
- The geometry transformation preserves aspect ratio, records resized dimensions and padding, applies matching geometry to the image and binary mask, uses linear interpolation for images and nearest-neighbor interpolation for masks, and keeps padding as background in the mask.

### Interpretation

The available evidence does not demonstrate an orientation error in the loaded CAMUS arrays. The transpose currently used by the visualization script is a display operation applied consistently to both the image and mask.

For the initial LV segmentation baseline, the loaded arrays will therefore be preserved without an additional orientation correction. The existing aspect-ratio-preserving resize-and-padding transformation will be reused for model input.

The initial evaluation will compare predictions and ground-truth LV masks in the same transformed coordinate system. Physical-coordinate mapping is outside the scope of this initial preprocessing step.

### Limitations

- Visual mask alignment does not independently establish anatomical orientation or validate the complete mapping between voxel coordinates and physical coordinates.
- The inspection used a selected frame and did not constitute a dataset-wide orientation audit.
- The existing geometry tests do not implement or verify an inverse transformation from model-input coordinates to the original image grid.
- The transformation does not use the NIfTI affine or physical spacing to map predictions into physical coordinates.
- Physical measurements and overlays on the original image grid will require a separately specified and tested coordinate-mapping procedure.

### Decision

**No orientation-related code change is made at this stage.**

The current array-loading and display conventions are retained. Inverse geometry mapping and physical-coordinate interpretation are deferred until required for prediction visualization or measurement extraction.

This decision is limited to the initial preprocessing and segmentation baseline. It does not claim that anatomical orientation or physical-coordinate mapping has been fully validated.

---

## EXP-005 - CAMUS Dataset Loader and PyTorch Batching

### Purpose

Implement and verify a reusable dataset loader for binary left-ventricular (LV) cavity segmentation using the official CAMUS patient splits. Prepare image-mask pairs for a future segmentation model while preserving image geometry and patient-level separation.

### Dataset

CAMUS public dataset.

- Training: 400 patients.
- Validation: 50 patients.
- Testing: 50 patients.
- Views supported by the loader: 2CH and 4CH. The audit below covers 4CH only.
- Cardiac phases: ED and ES (dedicated `_ED` and `_ES` files; see EXP-007).
- Default model-input size: 256 × 256.

### Method

The following components were implemented or extended:

- `src/cv_pipeline/camus_splits.py` loads and validates the official patient split files, and maps `train`, `validation` and `test` to the three official files.
- `src/cv_pipeline/camus_dataset.py` implements an on-demand PyTorch-compatible dataset. It reuses `load_camus_frame`, `to_binary_lv_mask` and `transform_image_and_mask`.
- `src/cv_pipeline/mask_utils.py` converts multiclass CAMUS annotations into binary LV-cavity masks.
- `src/cv_pipeline/model_input.py` resizes images and masks while preserving aspect ratio and recording padding geometry.
- `tests/test_camus_splits.py` verifies split loading, duplicate and overlap rejection, a missing split file, and unknown split names.
- `tests/test_camus_dataset.py` verifies dataset behavior using synthetic data and an injected frame loader.
- `scripts/audit_camus_dataset.py` uses the shared patient-split loader.
- `scripts/audit_camus_loader.py` audits the loader one split at a time on real data.

Samples are `(patient, phase)` pairs built from each split's patient list, so both phases of a patient always stay in that patient's split. Each sample is loaded on demand. The loader raises an error if an image has non-finite values or values outside [0, 255]; it never clips. Images are then divided by 255.0 and returned as float32 arrays of shape (H, W). Binary masks are uint8 with background 0 and LV cavity 1. No extra transpose is applied.

Image resizing uses linear interpolation and mask resizing uses nearest-neighbor interpolation. Centered zero-padding brings both arrays to the target dimensions. Geometry metadata and pixel spacing are returned with each sample.

`scripts/audit_camus_loader.py` loads every 4CH ED and ES sample of a split, records every failure instead of stopping at the first, and checks each loaded sample directly: output shapes, finite image values, mask values, non-empty LV mask, zero padding in image and mask, and the presence of both phases per patient. It reads data only. The test split was audited for integrity only, under the rule that no preprocessing or design choice may be changed because of what test frames look like.

### Observed Evidence

Loader audit, 4CH, ED and ES:

| Split | Patients | Samples enumerated | Loaded | Failed | Contract problems |
|---|---:|---:|---:|---:|---:|
| Training | 400 | 800 | 800 | 0 | 0 |
| Validation | 50 | 100 | 100 | 0 | 0 |
| Testing | 50 | 100 | 100 | 0 | 0 |

- Patients with both ED and ES loaded: 400 of 400, 50 of 50, and 50 of 50.
- Mask values across all samples in every split: exactly `{0, 1}`. No empty LV mask.
- Source image sizes (height × width ranges): training 323–1181 × 292–973; validation 387–865 × 325–714; testing 354–865 × 292–714.
- LV pixels per mask after resizing to 256 × 256: training min 910, median 4,608, max 16,578; validation min 1,631, median 4,998, max 13,593; testing min 1,757, median 4,331, max 13,127.
- Scaled image range in every split: [0.0, 1.0]. The [0, 255] guard never fired.
- An earlier inline check of all 800 training frames found float32 integer-valued images with global minimum 0, global maximum 255, and per-frame maxima from 196 to 255.
- Earlier structural audit (EXP-004): 2,000 dedicated image-mask pairs with 0 reported errors.
- A two-sample DataLoader batch of synthetic samples produced image and mask tensors of shape 2 × 16 × 16, with patient identifiers, phase labels and geometry metadata collated.
- Full automated test suite: 86 tests passed.

### Interpretation

The loader provides a reusable interface between CAMUS data and a future segmentation model. Official patient-level splits stay separate, and nothing is loaded into memory up front. All 1,000 expected 4CH ED/ES samples load end to end and satisfy the output contract that the audit measures.

The measured intensity range supports division by 255.0 for the CAMUS 4CH frames checked. The shared geometric transformation applies the same spatial mapping to each image and its mask.

Synthetic tests include a check that a deliberately shifted mask is detected by the alignment measurement, and a check that padding is zero in image and mask.

### Limitations

- No segmentation model result comes from this experiment.
- Non-empty masks, valid shapes and ranges do not establish annotation correctness or clinical suitability.
- Orientation was checked visually on selected frames only (see the orientation section). No inverse mapping to the original image grid exists, and physical measurements are not validated.
- Source frames shrink by up to about 4×, and `INTER_LINEAR` does not antialias. This is a possible preprocessing question for a later experiment.
- The dataset enforces nothing to keep the test split from being used. The rule is a convention.
- Missing or malformed files surface when a sample is loaded. The audit script is the explicit pre-training check, and it should be re-run if the data changes.
- 2CH was not audited.
- The current PyTorch environment is CPU-only.

### Status

Completed: dataset-loader implementation, real-data audit of all 4CH ED/ES samples in the three official splits, and automated regression testing.

The full test suite passed 86 tests. This verifies the behavior covered by those tests; it does not establish segmentation accuracy or clinical validity.

---

## EXP-006 - U-Net Training Smoke Test and Checkpoint Verification

### Purpose

Verify that the initial U-Net training script can perform a limited training run, evaluate the model on validation data, save a checkpoint, and load the checkpoint successfully.

### Dataset

CAMUS public dataset, 4CH view, ED and ES phases.

- Training samples available: 800.
- Validation samples available: 100.
- Input dimensions: 256 × 256.
- Device: CPU.
- Model: 2D U-Net with 1,942,289 parameters.

### Method

`scripts/train_unet.py` was implemented to train the U-Net using the Adam optimizer and binary cross-entropy with logits loss (`BCEWithLogitsLoss`).

The smoke test used:

- Epochs: 1.
- Batch size: 2.
- Maximum training batches: 2.
- Maximum validation batches: 2.
- Learning rate: 0.001.
- Random seed: 42.

These are the script's default arguments, and the checkpoint metadata confirms epoch 1 and seed 42. The batch limits are not stored in the checkpoint.

After validation, the script saved the model and optimizer state, epoch number, validation metrics, and seed to `outputs/checkpoints/unet_4ch_latest.pth`.

The saved checkpoint was then loaded using PyTorch with CPU mapping and `weights_only=True`.

### Observed Evidence

- Training script syntax check passed.
- The smoke test completed without a reported error.
- Training loss: 0.7371.
- Validation loss: 0.7310.
- Validation Dice: 0.1262.
- Validation IoU: 0.0678.
- Checkpoint file was created successfully; reported file size was 23,412,339 bytes.
- Checkpoint loading succeeded.
- The loaded checkpoint contained `epoch`, `model_state_dict`, `optimizer_state_dict`, `seed`, and `val_metrics`.
- The saved epoch was 1.
- Loaded validation metrics matched the training output.
- Reading `scripts/train_unet.py` shows it builds only the `train` and `validation` loaders and does not use the test split.
- A single-frame visualization (`scripts/evaluate_one_frame.py`, validation split, patient0200, 4CH, ED) gave Dice 0.1257 and IoU 0.0671, and its predicted mask was uniform across the whole frame.
- A follow-up check on the four validation frames scored by the smoke test (patient0200 and patient0206, ED and ES) found that the checkpoint predicts foreground for 100% of pixels in every frame, while the ground-truth LV fraction was 4.3% to 10.2%. The checkpoint is therefore an all-foreground predictor, and its Dice and IoU reflect the LV's share of the frame, not segmentation ability.
- A second limited smoke test used 1 epoch, batch size 4, a maximum of 25 training batches and 5 validation batches. It reported training loss 0.5860, validation loss 0.6923, Dice 0.2411 and IoU 0.1397. These validation metrics cover only 20 frames processed in file order and are not a full validation evaluation.
- On the four inspected validation frames, this checkpoint predicted foreground for approximately 47.5%–50.2% of pixels, compared with a ground-truth LV fraction of 4.3%–10.2%. This remains evidence of poor foreground estimation, not useful segmentation performance.
- The second smoke test overwrote `outputs/checkpoints/unet_4ch_latest.pth`. A backup of the first smoke-test checkpoint has been retained by the researcher; its filename and integrity have not been independently verified here.

### Interpretation
The Dice and IoU values come from two highly restricted smoke tests. In the first run, only two training batches were processed, resulting in at most two optimizer updates. The second run processed up to 25 training batches, but still covered only a small portion of the training data. Neither run constitutes full training. The reported Dice and IoU values must not be treated as reliable segmentation performance or compared with published results. Neither checkpoint is established as a valid segmentation baseline.

### Limitations
- The first smoke test processed two training batches and two validation batches, covering four validation frames in file order without shuffling.
- The second smoke test processed up to 25 training batches and 5 validation batches, covering at most 20 validation frames in file order without shuffling. These results are not a full validation evaluation.
- The model has not undergone full training.
- No final test-set evaluation was performed.
- No comparison with a baseline or published method was performed.
- The script hard-codes the loss, optimizer, learning rate and seed, and overwrites the same checkpoint file every epoch, with no best-checkpoint selection. These are smoke-test settings, not decided protocol (see EXP-008).
- `set_seed` seeds Python, NumPy and PyTorch only, with no determinism flags.
- No claims about clinical usefulness or diagnostic performance are supported.
- Resuming training from the saved optimizer state has not yet been tested.
- Checkpoints are stored under `outputs/`, which is covered by `.gitignore` and should not be committed to the repository.

### Status

Completed: initial training smoke test and checkpoint save/load verification.

Full training, model-performance evaluation, prediction visualization, and final test-set assessment remain pending.

---

## EXP-007 - Dedicated ED Masks vs Half-Sequence Frame 0 Masks

### Purpose

Explain why the LV cavity pixel count in EXP-001 (patient0001 ED: 33,363) differs from the count obtained through the CAMUS adapter (33,394), and decide which annotation source the baseline will use.

### Method

Read-only comparison of frame index 0 of `<patient>_4CH_half_sequence_gt.nii.gz` with the dedicated `<patient>_4CH_ED_gt.nii.gz` masks, and of the corresponding images for patient0001. Dice was computed on the binary LV cavity (label 1) using `cv_pipeline.metrics.dice_coefficient`. No raw data was modified.

### Observed Evidence

- The EXP-001 count (33,363) was reproduced from the half-sequence file. The dedicated ED mask gives 33,394.
- For patient0001, the two images are pixel-identical; 654 mask pixels differ across all labels.
- patient0001 label counts (background, LV cavity, myocardium, left atrium):
  - half-sequence: 152,626 / 33,363 / 16,156 / 11,416
  - dedicated ED: 152,593 / 33,394 / 16,164 / 11,410
- LV cavity Dice, half-sequence frame 0 vs dedicated ED:
  - patient0001: 0.9959 (654 differing pixels)
  - patient0002: 0.9988 (280 differing pixels)
  - patient0003: 0.9951 (628 differing pixels)

### Interpretation

The two annotation sources are not identical but agree closely on the LV cavity in the three patients compared. The comparison establishes agreement only. It does not show that either source is more accurate.

### Decision

The dedicated `_ED` and `_ES` image and ground-truth files are the chosen source for baseline training and evaluation. The half-sequence masks are excluded from baseline training and evaluation, so that annotation sources are not mixed. This is a baseline design choice, not a finding about annotation quality.

### Limitations

- Only three patients at ED were compared. Agreement has not been established across all patients or for ES.
- The location and cause of the differing pixels were not examined.
- Images were compared for patient0001 only.
- Which source is more accurate was not assessed.

### Status

Completed as a three-patient comparison. It is not a validation of annotation consistency across CAMUS.

---

## EXP-008 - LV Cavity Segmentation Baseline Protocol (Planned)

### Purpose

Fix the baseline design choices before the first real training run, so later changes can be compared against it. These are baseline design choices, not experimentally proven optimal settings.

### Data and Splits

- CAMUS 4CH, dedicated `_ED` and `_ES` image and `_gt` mask files (see EXP-007).
- The official patient-level splits (400 training, 50 validation, 50 testing patients) are applied to patient IDs before any frames are loaded. Both the ED and ES frames of a patient stay in that patient's split.
- Measured frame counts (EXP-005 audit): 800 training, 100 validation and 100 test frames.
- Training uses ED and ES frames jointly. This is a decided baseline choice.
- Target: LV cavity (label 1) via `to_binary_lv_mask`; all other labels are background.

### Input Preparation (baseline choices)

- Target size 256 × 256 via `transform_image_and_mask`: aspect-ratio-preserving resize with centered zero-padding. Images use linear interpolation and masks use nearest-neighbor interpolation.
- Intensity: `image / 255.0`, applied to images only. Masks are never scaled. No normalization statistics are fitted, so no validation or test data influences preprocessing.
- A later comparison with per-image z-score normalization is a separate experiment, using the same patient splits and evaluation metrics.
- Intensity-range prerequisite: completed. The range was 0 to 255 on all 800 training frames (inline check) and on all 1,000 4CH ED/ES frames in the loader audit (EXP-005).

### Evaluation

- Per-image Dice and IoU (`cv_pipeline.metrics`), reported as mean and spread, separately for ED and ES. Empty ground truth raises an error; an empty prediction scores 0.
- Evaluation is patient-separated. Model selection and tuning use the validation split only.
- The 50 test patients (100 frames) remain untouched until the model configuration is frozen, and are then used once for final evaluation.
- Integrity audit rule for the test split: problems are handled by fixing data handling or documenting the exception. No normalization, target size or other design choice may change based on what test frames look like.

### Not Yet Decided

- Model architecture (a U-Net exists in the repository; its use as the baseline is not yet recorded as a decision).
- Loss function, optimizer, learning rate, batch size, number of epochs, random seed and determinism settings. The smoke test in EXP-006 used Adam, BCE with logits and learning rate 0.001 as hard-coded values, but those are not recorded as protocol choices.
- Epoch-selection and best-checkpoint strategy.
- Augmentation.
- Spacing handling and physical-unit measurements.

These will be recorded before the first real training run.

### Claims Not Made

No segmentation accuracy, diagnostic performance or clinical validity is claimed.

### Status

Planned. No full training or evaluation run has been performed. The only trained checkpoint is the one-epoch smoke test in EXP-006.
## EXP-009 - Probability Threshold Sensitivity Analysis

### Purpose

Investigate how the probability threshold used to convert U-Net output probabilities into binary LV cavity segmentation masks affects validation performance.

The experiment aimed to determine whether the existing global threshold of 0.50 was suitable or whether an alternative threshold could improve segmentation results.

### Method

`scripts/evaluate_threshold_sensitivity.py` evaluated the existing U-Net checkpoint on the official CAMUS 4CH validation split.

The experiment used 50 validation patients and 100 frames (50 ED and 50 ES), with the existing preprocessing pipeline.

The model's sigmoid output probabilities were converted into binary masks using five thresholds:

- 0.30
- 0.40
- 0.50
- 0.60
- 0.70

For each threshold, Dice and IoU scores were calculated by comparing the predicted LV cavity mask against the ground-truth mask.

The experiment also examined ED and ES phase-specific results to observe whether threshold sensitivity differed between the two phases.

A paired threshold comparison was conducted in a separate script, `scripts/compare_thresholds_paired.py`, to examine whether changing the threshold improved or worsened individual validation frames compared with the baseline threshold of 0.50.

No post-processing was applied when comparing the raw thresholded predictions.

### Observed Evidence

**Overall validation results:**

| Probability threshold | Mean Dice | Mean IoU |
|---|---:|---:|
| 0.30 | 0.8207 | 0.7046 |
| 0.40 | 0.8639 | 0.7658 |
| 0.50 | 0.8718 | 0.7775 |
| 0.60 | 0.8676 | 0.7711 |
| 0.70 | 0.8516 | 0.7476 |

The threshold of 0.50 achieved the highest overall mean Dice and IoU among the five evaluated thresholds.

**Phase-specific observations:**

- ED and ES showed different threshold-response patterns.
- Their phase-specific mean results did not provide sufficient justification for introducing separate thresholds.
- The global threshold of 0.50 remained the best overall choice for the evaluated validation set.

**Paired threshold comparison:**

- Alternative thresholds were compared against the baseline threshold of 0.50 on individual frames.
- The paired comparison showed that alternative thresholds often worsened more frames than they improved.
- Some individual cases benefited from a lower threshold, but these improvements did not translate into better overall validation performance.

**Difficult-case observation:**

- patient0291 ES had a raw Dice score of approximately 0.675 at threshold 0.50.
- Lowering the threshold to 0.30 improved this particular case.
- However, this case-specific improvement did not justify changing the global threshold.
- The largest-connected-component post-processing operation had no effect on this difficult case.

### Interpretation

The probability threshold has a noticeable effect on LV cavity segmentation performance.

Among the evaluated thresholds, 0.50 achieved the highest overall validation mean Dice of approximately 0.8718 and mean IoU of approximately 0.7775.

Although lower thresholds improved certain individual cases, they also reduced performance across other frames. The paired comparison did not support replacing the global threshold with an alternative value.

ED and ES showed different threshold-response patterns, but the available results did not establish a reliable reason to introduce phase-specific thresholds.

Therefore, the global probability threshold of 0.50 was retained as the baseline for subsequent experiments, including EXP-010.

### Limitations

- Evaluation covered only the 50-patient validation split and 4CH view.
- The existing checkpoint represents partial training, not demonstrated convergence.
- Only five probability thresholds were evaluated.
- No independent test-set evaluation was performed.
- Threshold performance may differ with a fully trained model or a different dataset.
- No confidence intervals or inferential statistical tests were calculated.
- Individual improvements do not establish that a threshold generalizes to unseen patients.
- Dice and IoU overlap metrics do not establish anatomical correctness, diagnostic performance, or clinical validity.

### Status

Completed: probability threshold sensitivity evaluation, ED/ES threshold observations, paired threshold comparison, and baseline threshold selection.

The global probability threshold of 0.50 was retained for subsequent validation experiments. No phase-specific threshold or alternative global threshold was adopted.

## EXP-010 - Patient-Level ED/ES Segmentation Performance Analysis

### Purpose

Investigate patient-level variation in LV cavity segmentation performance and compare Dice scores between ED and ES phases.

### Method

`scripts/analyze_patient_performance.py` evaluated the existing U-Net checkpoint on the official CAMUS 4CH validation split.

The experiment used 50 patients and 100 frames (50 ED and 50 ES), with the existing preprocessing pipeline and a global probability threshold of 0.50.

Predictions were evaluated without post-processing. ED and ES results were paired using patient ID and phase labels, not dataset indices.

For each patient, the following were calculated:

- ED Dice.
- ES Dice.
- Patient mean Dice: `(ED + ES) / 2`.
- ED–ES difference: `ED Dice - ES Dice`.

The script checked the expected patient and frame counts, duplicate patient-phase pairs, and missing phases before calculating statistics.

Patient-level results were exported to `outputs/evaluations/exp010_patient_performance.csv`.

### Observed Evidence

- Validation patients: 50.
- Evaluated frames: 100.
- ED frames: 50.
- ES frames: 50.
- Unique patients: 50.
- Duplicate patient-phase pairs: 0.
- Missing phases: 0.
- Dataset and pairing integrity checks: PASS.

**Phase-level mean Dice:**

- ED: 0.890374.
- ES: 0.853143.

**Patient-level mean Dice statistics:**

- Mean: 0.871759.
- Median: 0.882385.
- Population standard deviation: 0.046743.
- Minimum: 0.749900.
- Maximum: 0.934819.

**ED–ES paired differences:**

- Mean difference: +0.037231.
- Median difference: +0.030481.
- ED higher: 35 patients.
- ES higher: 15 patients.
- Exact ties: 0.

**Five lowest patient-level mean Dice:**

- patient0284: 0.7499.
- patient0291: 0.7631.
- patient0314: 0.7644.
- patient0232: 0.7806.
- patient0268: 0.8013.

**Five highest patient-level mean Dice:**

- patient0279: 0.9348.
- patient0265: 0.9330.
- patient0303: 0.9312.
- patient0271: 0.9288.
- patient0256: 0.9283.

The exported CSV contained 50 rows, 50 unique patient IDs, and the five expected columns.

### Interpretation

The mean patient-level Dice was 0.871759.

ED achieved a higher mean Dice than ES, with an observed mean difference of 0.037231. ED Dice was higher for 35 of the 50 patients.

Performance varied across patients. patient0291 and patient0314 showed particularly weak ES segmentation, while patient0284 had relatively low performance in both phases.

The mean patient-level Dice equals the overall mean of the 100 frame-level Dice values because each patient contributes exactly one ED and one ES frame.

These findings are descriptive and do not establish statistical significance or explain the causes of performance variation.

The global threshold of 0.50 from EXP-009 was retained. No phase-specific threshold was introduced.

### Limitations

- Evaluation covered only the 50-patient validation split and 4CH view.
- The existing checkpoint represents partial training, not demonstrated convergence.
- No confidence intervals or inferential statistical tests were calculated.
- No correlation with image quality, LV size, or LV shape was evaluated.
- No causal explanation for the observed phase difference was established.
- No final test-set evaluation was performed.
- Dice overlap does not establish anatomical correctness, diagnostic performance, or clinical validity.

### Status

Completed: patient-level ED/ES pairing, validation evaluation, descriptive statistical analysis, integrity checks, and CSV export.

Qualitative investigation of difficult patient cases was subsequently conducted in EXP-011.

## EXP-011 - Qualitative Investigation of Difficult Patient Cases in LV Segmentation

### Purpose

Investigate difficult patient-level validation cases identified during EXP-010 to understand the behavior and limitations of the existing U-Net LV cavity segmentation baseline.

The experiment aimed to characterize segmentation errors through quantitative TP/FP/FN analysis and qualitative visualization of selected ED and ES frames.

The investigation focused on understanding whether difficult cases demonstrated under-segmentation, over-segmentation, or spatial disagreement between predicted and ground-truth LV cavity masks.

### Method

`scripts/analyze_failure_cases.py` evaluated selected difficult cases from the official CAMUS 4CH validation split.

The experiment investigated four patient-phase combinations:

- patient0291 ES.
- patient0314 ES.
- patient0284 ED.
- patient0284 ES.

The existing U-Net checkpoint, `outputs/checkpoints/unet_4ch_best_full_validation.pth`, was used with the existing preprocessing pipeline and a global probability threshold of 0.50.

Predictions were generated using sigmoid probabilities followed by binary thresholding. No post-processing, retraining, fine-tuning, or preprocessing modifications were applied.

For each selected case, the script loaded the original-resolution ultrasound image and corresponding dedicated ED/ES annotation.

The original annotation was converted into a binary LV cavity mask and transformed using the existing 256 × 256 preprocessing pipeline.

Original-to-model mask correspondence and geometry metadata were checked before inference.

The following quantitative measurements were calculated:

- Ground-truth foreground pixels.
- Predicted foreground pixels.
- True-positive pixels.
- False-positive pixels.
- False-negative pixels.
- Dice coefficient.
- Intersection over Union (IoU).
- Relative foreground area difference.

Relative foreground area difference was calculated as:

`((Predicted pixels - Ground-truth pixels) / Ground-truth pixels) × 100`

A six-panel visualization was generated for each case, containing the original ultrasound image, ground-truth mask, predicted mask, ground-truth overlay, prediction overlay, and TP/FP/FN error map.

The error map represented true-positive pixels in green, false-positive pixels in red, and false-negative pixels in blue.

Quantitative results were exported into separate CSV files for each patient-phase combination.

### Observed Evidence

**\*\*Experimental execution and integrity checks:\*\***

- Difficult validation cases investigated: 4.
- View: 4CH.
- Phases: ED and ES.
- Model input dimensions: 256 × 256.
- Probability threshold: 0.50.
- Device: CPU.
- Original-to-model mask correspondence: PASS for all four cases.
- Geometry metadata comparison: PASS for all four cases.
- Existing checkpoint loaded successfully for all four cases.
- Four qualitative visualization figures generated.
- Four quantitative CSV files generated.
- Existing patient0291 results were preserved.

**\*\*Quantitative results:\*\***

| Patient | Phase | Ground-truth pixels | Predicted pixels | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| patient0291 | ES | 3,793 | 2,045 | 1,969 | 76 | 1,824 |
| patient0314 | ES | 2,433 | 2,919 | 1,746 | 1,173 | 687 |
| patient0284 | ED | 6,072 | 7,221 | 5,047 | 2,174 | 1,025 |
| patient0284 | ES | 5,111 | 6,698 | 4,372 | 2,326 | 739 |

**\*\*Segmentation overlap metrics:\*\***

| Patient | Phase | Dice | IoU |
|---|---|---:|---:|
| patient0291 | ES | 0.674546 | 0.508917 |
| patient0314 | ES | 0.652466 | 0.484193 |
| patient0284 | ED | 0.759347 | 0.612054 |
| patient0284 | ES | 0.740452 | 0.587871 |

**\*\*Relative foreground area difference:\*\***

- patient0291 ES: -46.08%.
- patient0314 ES: +19.98%.
- patient0284 ED: +18.92%.
- patient0284 ES: +31.05%.

**\*\*Qualitative observations:\*\***

- patient0291 ES showed substantial under-segmentation. The prediction captured the central portion of the ground-truth LV region but underestimated its overall spatial extent. False-negative pixels (1,824) substantially exceeded false-positive pixels (76).
- patient0314 ES showed predominantly over-segmentation. The prediction included additional foreground regions outside the ground-truth LV mask. False-positive pixels (1,173) exceeded false-negative pixels (687).
- patient0284 ED showed predominantly over-segmentation, with the predicted foreground region extending beyond the ground-truth annotation. The error map contained 2,174 false-positive pixels and 1,025 false-negative pixels.
- patient0284 ES also showed predominantly over-segmentation. The predicted foreground area was larger than the ground-truth region, with 2,326 false-positive pixels compared with 739 false-negative pixels.

**\*\*ED/ES comparison for patient0284:\*\***

- ED achieved a Dice score of 0.759347, while ES achieved 0.740452.
- ES produced more false-positive pixels than ED (2,326 compared with 2,174).
- ES produced fewer false-negative pixels than ED (739 compared with 1,025).
- Relative foreground area difference increased from +18.92% in ED to +31.05% in ES.
- Both phases demonstrated predominantly over-segmentation.

### Interpretation

The four investigated cases demonstrated different patterns of LV cavity segmentation errors.

patient0291 ES showed predominantly under-segmentation, with a substantially smaller predicted foreground region and a high number of false-negative pixels.

In contrast, patient0314 ES, patient0284 ED, and patient0284 ES demonstrated predominantly over-segmentation, with predicted foreground areas larger than their corresponding ground-truth regions.

The patient0284 phase comparison showed lower Dice performance in ES than ED, together with a greater relative foreground area difference and more false-positive pixels.

These findings demonstrate that difficult segmentation cases can exhibit different types of spatial disagreement, even when evaluated using the same model, preprocessing pipeline, and probability threshold.

The qualitative visualizations supported the quantitative error measurements and provided additional insight into the spatial distribution of segmentation errors.

However, the investigation does not establish the underlying causes of these errors or demonstrate that a particular preprocessing or model modification would improve performance.

The existing global probability threshold of 0.50 was retained, and no changes were made to the baseline model or evaluation protocol.

### Limitations

- Investigation covered only four selected patient-phase combinations from the official validation split and 4CH view.
- The selected cases were identified from previous validation findings and do not represent a random sample of the validation population.
- The existing checkpoint represents partial training, not demonstrated convergence.
- No retraining, fine-tuning, threshold optimization, or post-processing was performed.
- No independent test-set evaluation was performed.
- Pixel counts represent foreground pixels in the transformed 256 × 256 masks, not physical LV area or volume.
- Relative foreground area difference does not represent clinical measurement error.
- No anatomical correctness assessment of the ground-truth annotations was performed.
- No causal investigation was conducted to establish why the observed segmentation errors occurred.
- Dice and IoU overlap metrics do not establish anatomical correctness, diagnostic performance, or clinical validity.

### Status

Completed: investigation of four difficult validation cases, original-to-model mask correspondence verification, geometry metadata checks, quantitative TP/FP/FN analysis, Dice and IoU calculation, relative foreground area analysis, qualitative visualization generation, and patient-specific CSV exports.

The experiment identified both under-segmentation and over-segmentation patterns across the selected cases.

The existing U-Net checkpoint, preprocessing pipeline, and global probability threshold of 0.50 were retained without modification. No model improvement or clinical validation is claimed.
## EXP-015 - CAMUS-Inspired 4CH LV Geometry and Diameter Search Audit

### Purpose

Investigate the CAMUS-inspired Simpson-style LV geometry procedure and examine the behaviour of its perpendicular diameter-search method before selecting an approach for future EF-estimation experiments.

The investigation focused on base and apex identification, long-axis construction, diameter sampling, initial-distance search behaviour, and agreement between the original search measurements and independently detected mask-intersection intervals.

### Dataset and Scope

- Dataset: CAMUS.
- View: 4CH.
- Mask source: Ground-truth LV cavity masks (label 1).
- Selected training cases: patient0182 ES, patient0318 ES, and patient0411 ED.
- Diameters examined: 20 per case, 60 total.
- Isotropic spacing: approximately 0.308 mm/pixel.
- EF estimation: Not performed.

### Method

- Reproduced the CAMUS-inspired base, apex, long-axis, and perpendicular diameter construction.
- Retained the original CAMUS boundary-search starting distance of 8 pixels.
- Audited all 20 diameter positions in each selected case.
- Recorded rounded sample-centre membership in the binary mask.
- Inspected complete normal lines using bilinear interpolation of the resized binary mask and a 0.5 threshold.
- Compared original diameter measurements with detected contiguous interval widths for valid-crossing cases.

### Observed Evidence

The all-20-diameter audit generated 60 summary records and 66 detected interval records.

**Sample-centre membership:**

| Patient | Phase | Centres inside mask |
|---|---|---:|
| patient0182 | ES | 19/20 |
| patient0318 | ES | 20/20 |
| patient0411 | ED | 19/20 |
| **Total** | | **58/60** |

All three first-diameter positions had an interpolated centre value of 0.5. However, only patient0182 ES and patient0411 ED had rounded centre pixels outside the binary mask.

**Detected interval distribution:**

| Intervals per diameter | Number of diameters |
|---:|---:|
| 1 | 58 |
| 2 | 1 |
| 6 | 1 |
| **Total** | **60** |

**Original search status:**

- 57 diameters had valid crossings in both search directions.
- 3 first-diameter cases returned the initial 8-pixel distance in both directions.
- Each of these three original measurements was approximately 4.928 mm.

**Agreement for the 57 valid-crossing diameters:**

| Metric | Result |
|---|---:|
| Mean signed difference | +0.144579 mm |
| Mean absolute difference | 0.144609 mm |
| Maximum absolute difference | 0.278895 mm |
| Minimum signed difference | -0.000844 mm |
| Maximum signed difference | +0.278895 mm |

The three exceptional first diameters had different complete-line intersection patterns:

- patient0182 ES: 6 intervals, with widths from approximately 0.189 to 6.814 mm.
- patient0318 ES: 1 interval, approximately 10.773 mm.
- patient0411 ED: 2 intervals, approximately 1.693 and 12.512 mm.

### Interpretation

The original CAMUS search measurements showed close numerical agreement with the complete-line interval-width diagnostic for the 57 valid-crossing diameters.

The three initial-background cases behaved differently. Both directional searches returned the initial 8-pixel distance, producing a fixed measurement of approximately 4.928 mm, while the complete-line analysis detected different interval patterns.

These findings identify an initial-distance limitation that requires caution when interpreting the affected measurements. They do not justify automatically replacing the original measurements with the nearest or longest detected interval.

The original geometry implementation was retained without modification.

### Limitations

- Only three selected training patient-phase cases were included in the all-20-diameter audit.
- Ground-truth masks were used; U-Net-predicted masks were not evaluated in this experiment.
- The interval diagnostic and original search use the same resized binary masks and are not independent anatomical measurements.
- Bilinear interpolation and the 0.5 threshold are diagnostic choices.
- Numerical agreement does not establish anatomical correctness or clinical measurement accuracy.
- No expert anatomical reference measurements were available.
- No EF calculation, EF regression, or EF-based classification was performed.
- The investigation does not establish the suitability of a 4CH-only method for biplane Simpson EF estimation.

### Status

Completed: selected-case geometry inspection, original diameter-search investigation, all-20-diameter audit, complete-line intersection analysis, numerical agreement verification, and formal report preparation.

Generated outputs:

- `outputs/evaluations/exp015_all_diameter_intersections/all_20_diameters_summary.csv`
- `outputs/evaluations/exp015_all_diameter_intersections/all_20_diameters_intervals.csv`
- `docs/experiments/EXP-015_ef_geometry_audit_report.md`

The original CAMUS-inspired geometry and search implementation remain unchanged. No EF-estimation or clinical-validity claim is made.

## EXP-016 - CAMUS EF Metadata Integrity Audit

### Objective

Audit the completeness, validity, and consistency of CAMUS patient-level Ejection Fraction (EF) metadata before beginning EF estimation development. Verify the official train, validation, and test split coverage and inspect view-specific metadata in `Info_2CH.cfg` and `Info_4CH.cfg`.

### Dataset and Scope

- Dataset: CAMUS.
- Metadata source: `Info_2CH.cfg` and `Info_4CH.cfg`.
- Patient population: all 500 patients listed in the official dataset splits.
- Official split: 400 training, 50 validation, and 50 test patients.
- Audited fields: EF, ED, ES, NbFrame, Sex, Age, and ImageQuality.
- Both views were audited independently. ImageQuality was retained separately for each view because image quality can differ between 2CH and 4CH.

The audit checked:
- Patient directory coverage against official split IDs.
- Presence and validity of EF values in both views.
- Numerical agreement of 2CH and 4CH EF values.
- ED and ES frame indices against each view's NbFrame.
- Cross-view consistency of Sex and Age.
- Metadata parsing and validation errors.
- Duplicate patient IDs in the generated audit CSV.

### Results

**Overall result: PASS**

| Check | Result |
|---|---:|
| Official patients audited | 500 |
| Training patients | 400 |
| Validation patients | 50 |
| Test patients | 50 |
| Patient directories missing from splits | 0 |
| Split IDs missing patient directories | 0 |
| Patients with valid EF in both views | 500 |
| Patients with matching 2CH/4CH EF | 500 |
| EF mismatches | 0 |
| Patients with valid ED/ES indices in both views | 500 |
| Patients with matching Sex | 500 |
| Patients with matching Age | 500 |
| Patients with metadata errors | 0 |
| Duplicate patient IDs in CSV | 0 |

ImageQuality values were retained independently for 2CH and 4CH and were not compared across views.

### Interpretation

The audit establishes that all 500 official CAMUS patients have valid EF metadata in both view-specific configuration files and that the two recorded EF values agree for every patient.

This supports treating the CAMUS EF metadata as a single patient-level reference target in subsequent EF estimation experiments. ED and ES frame indices must nevertheless remain view-specific because the corresponding frame numbers can differ between views.

The audit also confirms complete metadata coverage across the official splits. The test split was inspected for dataset-integrity verification only; its EF values must remain excluded from model development, method selection, and threshold tuning.

### Limitations

- This experiment verifies metadata integrity, not the accuracy of EF estimates derived from image segmentation.
- Agreement between two metadata files does not independently establish the clinical accuracy of the recorded EF values.
- No EF regression, EF estimation from predicted masks, or EF-based classification was performed.
- No clinical thresholds or classification categories were selected.
- The audit does not establish that the current 4CH-only segmentation pipeline can reproduce the CAMUS biplane Simpson EF calculation.

### Generated Outputs

- `scripts/audit_camus_ef_metadata.py`
- `outputs/audits/camus_ef_metadata/camus_ef_metadata_audit.csv`
- `outputs/audits/camus_ef_metadata/camus_ef_metadata_audit_summary.txt`

### Status

Completed: official split coverage verification, 2CH/4CH EF metadata validation, ED/ES frame-index validation, Sex and Age consistency checks, view-specific ImageQuality handling, CSV integrity checks, and summary report generation.

**Final status: PASS.** No EF estimation or clinical-validity claim is made.

## EXP-018: Preliminary Biplane Simpson EF Estimation

### Objective

Integrate the trained 2CH and 4CH U-Net segmentation models with the CAMUS biplane Simpson method to estimate EDV, ESV, and EF from ED and ES masks.

### Configuration

- Patient: patient0001 (training split)
- 2CH checkpoint: `unet_2ch_best_full_validation_exp017_2ch_baseline_s42.pth`
- 4CH checkpoint: `unet_4ch_best_full_validation_exp013_scaleoff_seed123.pth`
- Segmentation threshold: 0.50
- Postprocessing: None
- Geometry: EXP-015 implementation
- Volume and EF rounding: Official CAMUS notebook convention

### Results

| Measurement | Ground-truth masks | Predicted masks |
|---|---:|---:|
| EDV | 95 mL | 85 mL |
| ESV | 44 mL | 35 mL |
| EF | 54% | 59% |
| Common disk step | 3.90208 mm | 3.67957 mm |

CAMUS metadata reference EF: 54%.

- Ground-truth-derived EF difference: 0 percentage points.
- Predicted-mask EF difference: +5 percentage points.

### Interpretation

The ground-truth mask calculation reproduced the CAMUS metadata EF for this patient after applying the official notebook's integer-volume and integer-EF rounding convention.

The predicted-mask calculation produced an EF of 59%. The lower predicted EDV and ESV demonstrate how segmentation differences can propagate into biplane volume and EF estimates.

This experiment establishes an initial integration of both view-specific segmentation models with the biplane EF calculation pipeline. It is a single-patient engineering proof of concept, not a statistical or clinical validation.

### Generated Outputs

- `scripts/run_exp018_single_patient_ef.py`
- `outputs/evaluations/exp018_single_patient_ef/patient0001_ef_results.csv`
- `docs/experiments/EXP-018_preliminary_biplane_ef.md`

### Verification

- Both model checkpoints loaded successfully with strict state-dictionary matching.
- All four view/phase masks were generated and restored to original dimensions.
- Ground-truth and predicted biplane calculations completed.
- Full project test suite: **133 passed, 111 subtests passed, 0 failures**.

### Limitations and Next Work

- Only one training patient was evaluated.
- Matching the metadata after rounding is an implementation consistency check, not independent validation.
- Further multi-patient validation is required.
- No EF-based classification thresholds or categories were established.
- The official test split remains reserved for final evaluation.

**Final status: PASS for initial biplane pipeline integration. No clinical accuracy or generalisation claim is made.**

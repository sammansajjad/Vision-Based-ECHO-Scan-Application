# EXP-018: Preliminary Biplane Simpson EF Estimation

## 1. Objective

Integrate the trained 2CH and 4CH LV segmentation models with a biplane Simpson's method implementation to calculate end-diastolic volume (EDV), end-systolic volume (ESV), and ejection fraction (EF).

This experiment establishes an initial engineering proof of concept. It is not a clinical validation study.

## 2. Dataset and Case

- Dataset: CAMUS
- Patient: patient0001
- Views: 2CH and 4CH
- Cardiac phases: ED and ES
- Reference EF from CAMUS metadata: 54%
- Mask classes: LV cavity only (original CAMUS label 1)

## 3. Models and Checkpoints

| View | Checkpoint | Best epoch | Seed |
|---|---|---:|---:|
| 2CH | unet_2ch_best_full_validation_exp017_2ch_baseline_s42.pth | 18 | 42 |
| 4CH | unet_4ch_best_full_validation_exp013_scaleoff_seed123.pth | 16 | 123 |

Both models use the same U-Net architecture and were loaded with strict state-dictionary compatibility.

## 4. Method

For each view and phase:

1. Load the CAMUS image, annotation, and pixel spacing.
2. Convert the original annotation to a binary LV cavity mask using label 1 only.
3. Apply the model's established image preprocessing and 256 x 256 input geometry.
4. Generate a predicted mask using sigmoid probabilities and threshold 0.50.
5. Restore the predicted mask to the original image dimensions.
6. Transpose both ground-truth and predicted masks and reverse the spacing order to match the geometry convention audited in EXP-015.
7. Calculate 20 LV diameters and the long-axis-derived disk step size using the EXP-015 geometry implementation.
8. Calculate biplane volumes using the 2CH and 4CH diameters and a common step size, selected as the maximum of the four individual step sizes.
9. Convert volume from mm3 to mL and round EDV and ESV to integer mL before calculating EF, following the official CAMUS notebook convention.

The biplane volume calculation is:

V = (pi / 4) * delta_z * sum(d_2CH,i * d_4CH,i)

The ejection fraction calculation is:

EF = 100 * (EDV - ESV) / EDV

The final EF is rounded to an integer percentage.

## 5. Results

### 5.1 Ground-truth masks

| Measurement | Result |
|---|---:|
| EDV | 95 mL |
| ESV | 44 mL |
| EF | 54% |
| Common disk step | 3.90208 mm |
| CAMUS metadata EF | 54% |
| EF difference | 0 percentage points |

### 5.2 Predicted masks

| Measurement | Result |
|---|---:|
| EDV | 85 mL |
| ESV | 35 mL |
| EF | 59% |
| Common disk step | 3.67957 mm |
| CAMUS metadata EF | 54% |
| EF difference | +5 percentage points |

### 5.3 Interpretation

The ground-truth mask calculation produced an EF of 54%, matching the CAMUS metadata reference after applying the official notebook's rounding convention.

The predicted-mask calculation produced an EF of 59%, which is 5 percentage points higher than the reference. Predicted EDV and ESV were both lower than their ground-truth-derived counterparts. The difference between the two volume estimates indicates that segmentation errors can propagate into the biplane volume and EF calculations.

This single-patient result demonstrates that the two view-specific segmentation models can be integrated with the biplane calculation pipeline. It does not establish EF accuracy or generalisation.

## 6. Implementation and Output

- Script: scripts/run_exp018_single_patient_ef.py
- Output CSV: outputs/evaluations/exp018_single_patient_ef/patient0001_ef_results.csv
- Geometry implementation reused from: scripts/inspect_exp015_ef_geometry.py
- Segmentation threshold: 0.50
- Postprocessing: None

## 7. Limitations

1. Only one patient was evaluated.
2. The result is an engineering integration check, not a statistical evaluation.
3. CAMUS metadata EF is a dataset reference and should not be interpreted as independent clinical validation.
4. Segmentation errors can affect both EDV and ESV and consequently alter EF.
5. No EF-based classification thresholds or categories were established in this experiment.
6. No claims of clinical readiness, diagnostic performance, or generalisation can be made from this result.

## 8. Next Work

1. Verify the implementation on additional training cases as engineering checks.
2. Evaluate the biplane pipeline on the validation split after resolving any geometry or numerical issues.
3. Quantify EDV, ESV, and EF errors separately.
4. Investigate segmentation-related volume errors before designing EF-based classification.
5. Preserve the official test split for final evaluation after the pipeline and decision rules are frozen.

## 9. Conclusion

EXP-018 successfully integrated the 2CH and 4CH U-Net segmentation models with a biplane Simpson EF calculation pipeline. The ground-truth mask result matched the CAMUS metadata EF for patient0001 after reproducing the official notebook's rounding convention. The predicted-mask result differed by 5 percentage points. Further multi-patient evaluation is required before drawing conclusions about performance.

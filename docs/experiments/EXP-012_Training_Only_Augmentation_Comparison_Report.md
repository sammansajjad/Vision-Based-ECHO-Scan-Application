# EXP-012: Effect of Training-Only Data Augmentation on CAMUS 4CH Left Ventricular Segmentation

## 1. Experiment Overview

**Experiment ID:** EXP-012  
**Task:** Left ventricular (LV) cavity segmentation  
**Dataset:** CAMUS  
**View:** 4CH (four-chamber)  
**Phases:** End-diastole (ED) and end-systole (ES)  
**Model:** 2D U-Net  
**Evaluation split:** Official validation split

### Research question

Does applying data augmentation during training improve U-Net LV cavity segmentation performance on the CAMUS 4CH ED/ES validation dataset compared with training without augmentation?

This experiment investigates the effect of training-only data augmentation on automated LV cavity segmentation. Three paired random seeds were used to examine whether the observed results were consistent across independent runs.

## 2. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Model | 2D U-Net |
| Input channels | 1 |
| Output channels | 1 |
| Model parameters | 1,942,289 |
| Training patients | 400 |
| Training frames | 800 |
| Validation patients | 50 |
| Validation frames | 100 |
| Random seeds | 42, 123, 2026 |
| Maximum epochs | 20 |
| Batch size | 2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | BCEWithLogitsLoss |
| Prediction threshold | 0.50 |
| Evaluation device | CPU |
| Validation protocol | Full official validation after each epoch |

The experiment followed the official CAMUS patient-level data split. Training and validation data were kept separate, and no random frame-level splitting was performed.

Two training conditions were compared:

- **Baseline:** Model training without data augmentation.
- **Augmentation:** Model training with the configured training-only augmentation pipeline.

Validation images remained unaugmented in both conditions.

The same model architecture, optimizer configuration, training duration, validation protocol, and prediction threshold were used for both conditions.

## 3. Experimental Design

Six independent training runs were conducted.

| Condition | Random seeds |
|---|---|
| Baseline | 42, 123, 2026 |
| Augmentation | 42, 123, 2026 |

For each run, the best checkpoint was selected using validation Dice. The selected checkpoint was subsequently evaluated independently on all 100 official validation frames.

The evaluation used raw model predictions with a sigmoid probability threshold of 0.50. No post-processing was applied.

The independent evaluation process also checked:

- Checkpoint metadata and experimental configuration.
- Patient and cardiac-phase coverage.
- Duplicate and missing evaluation records.
- Agreement between independently recomputed metrics and saved checkpoint metrics.

## 4. Independent Evaluation Verification

All six checkpoints passed metadata verification.

| Condition | Seed | Best epoch | Dice | IoU |
|---|---:|---:|---:|---:|
| Baseline | 42 | 15 | 0.935961 | 0.881109 |
| Baseline | 123 | 19 | 0.937881 | 0.884481 |
| Baseline | 2026 | 19 | 0.933538 | 0.876962 |
| Augmentation | 42 | 19 | 0.933955 | 0.877919 |
| Augmentation | 123 | 15 | 0.930941 | 0.873993 |
| Augmentation | 2026 | 16 | 0.931875 | 0.874589 |

All six independent evaluations reproduced the saved validation metrics within the evaluator's configured tolerance.

A total of 600 frame-level evaluation records were generated, corresponding to 100 validation frames for each of the six checkpoints.

## 5. Overall Results

Mean performance across the three random seeds:

| Metric | Baseline | Augmentation | Difference (Aug − Base) |
|---|---:|---:|---:|
| Mean frame Dice | 0.935793 | 0.932257 | −0.003536 |
| Mean frame IoU | 0.880850 | 0.875500 | −0.005350 |
| Mean patient Dice | 0.935793 | 0.932257 | −0.003536 |
| Mean patient IoU | 0.880850 | 0.875500 | −0.005350 |

The augmentation condition produced lower mean Dice and IoU than the baseline.

The mean paired Dice difference was −0.003536, equivalent to approximately −0.354 percentage points. The mean paired IoU difference was −0.005350, approximately −0.535 percentage points.

The baseline achieved higher Dice and IoU in all three paired seed comparisons.

### 5.1 Paired-seed comparison

| Seed | Dice difference | IoU difference |
|---:|---:|---:|
| 42 | −0.002005 | −0.003190 |
| 123 | −0.006940 | −0.010488 |
| 2026 | −0.001663 | −0.002373 |

All three paired comparisons favoured the baseline. However, the magnitude of the difference varied between seeds.

This consistency is descriptive evidence within the tested configuration. It does not establish statistical significance or demonstrate that the same outcome will occur under other training configurations.

## 6. Phase-Specific Results

The validation results were examined separately for end-diastole (ED) and end-systole (ES).

### 6.1 Dice

| Phase | Baseline mean Dice | Augmentation mean Dice | Difference |
|---|---:|---:|---:|
| ED | 0.946838 | 0.946546 | −0.000292 |
| ES | 0.924748 | 0.917968 | −0.006780 |

### 6.2 IoU

| Phase | Baseline mean IoU | Augmentation mean IoU | Difference |
|---|---:|---:|---:|
| ED | 0.899649 | 0.899665 | +0.000016 |
| ES | 0.862051 | 0.851335 | −0.010716 |

The ED results were nearly equivalent between the two conditions. ED IoU was also practically unchanged.

The ES results showed a larger difference. Baseline ES Dice and IoU were higher for all three seeds.

The observed overall performance difference therefore appears to be driven primarily by the ES phase.

## 7. Patient-Level Analysis

Patient-level metrics were calculated by pairing each patient's ED and ES results.

The evaluation generated:

- 300 patient-condition-seed records.
- 150 paired patient comparisons.
- 50 validation patients per condition and seed.

Each patient-level record contains ED Dice, ES Dice, mean Dice, ED IoU, ES IoU, and mean IoU.

The paired-patient results show that augmentation did not affect every patient in the same direction. Some patients had higher scores under augmentation, while others had lower scores.

This indicates that the aggregate difference does not imply a uniform performance reduction across all patients.

Patient-level differences are descriptive. They do not establish that augmentation affects particular image-quality categories, anatomical characteristics, or patient groups.

## 8. Interpretation and Discussion

The experiment did not demonstrate an improvement from training-only data augmentation under the tested configuration.

The baseline achieved higher overall validation Dice and IoU across all three paired seeds. Phase-specific analysis showed that ED performance remained approximately comparable, whereas ES performance was consistently lower in the augmentation condition.

Several factors should be considered when interpreting these findings:

1. Only three random seeds were evaluated per condition.
2. The best checkpoint for each run was selected using validation Dice.
3. The same validation split was subsequently used for independent checkpoint evaluation. Independent inference verifies reproducibility of the reported metrics but does not eliminate checkpoint-selection optimism.
4. The experiment tested one augmentation configuration. It does not establish that all augmentation strategies are ineffective.
5. The experiment evaluated segmentation performance rather than clinical diagnostic performance.

The findings should therefore be interpreted as an experimental comparison of two training conditions on the CAMUS 4CH validation split.

## 9. Limitations

- Only three random seeds were evaluated per condition.
- The validation set was used for checkpoint selection and final reported evaluation.
- The experiment covered CAMUS 4CH ED/ES LV cavity segmentation only.
- The experiment did not evaluate other echocardiographic views or imaging modalities.
- No external dataset was used.
- No clinical validation or diagnostic assessment was performed.
- The observed phase-specific differences do not establish their underlying cause.

## 10. Conclusion

Under the EXP-012 experimental configuration, training-only data augmentation did not improve U-Net LV cavity segmentation performance on the CAMUS 4CH validation dataset.

The baseline achieved a mean Dice of 0.935793 compared with 0.932257 for augmentation. This direction was consistent across all three paired seeds.

The phase-specific analysis indicated nearly equivalent ED performance but lower ES performance in the augmentation condition.

Based on these results, the baseline is retained as the stronger-performing condition among those tested. The finding is exploratory and should not be generalized beyond the experimental setup.

The official CAMUS test split remains untouched and available for a separately planned final evaluation.

## 11. Generated Evaluation Evidence

All generated evaluation files are stored in:

`outputs/evaluations/exp012/`

| File | Contents |
|---|---|
| `exp012_frame_results.csv` | 600 frame-level evaluation records |
| `exp012_checkpoint_summary.csv` | Six independently evaluated checkpoints |
| `exp012_phase_summary.csv` | ED/ES metrics for each run |
| `exp012_patient_summary.csv` | 300 patient-level records |
| `exp012_seed_summary.csv` | Six run-level summaries |
| `exp012_paired_seed_summary.csv` | Three paired-seed comparisons |
| `exp012_paired_patient_summary.csv` | 150 paired-patient comparisons |
| `exp012_overall_summary.csv` | Overall condition and paired-difference summaries |

**Reproducibility status:** All six checkpoint evaluations passed, and all eight CSV outputs were successfully generated.

---

## Project Research Positioning

This experiment contributes to the research and development of a computer vision-based assistive application for echocardiographic image analysis. The broader project investigates automated image processing, left ventricular segmentation, measurement and feature extraction, and downstream analysis.

The current implementation is a research-oriented prototype. It has not yet undergone clinical validation and is not intended to replace clinical judgment or provide autonomous medical diagnoses.
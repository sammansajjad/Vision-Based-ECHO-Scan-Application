\# EXP-014: Left Ventricular Cavity Measurement Evaluation



\## 1. Objective



The objective of EXP-014 was to implement and evaluate geometric measurements derived from segmented left ventricular (LV) cavity regions in CAMUS 4CH echocardiographic images.



The experiment examined whether measurements calculated from U-Net predictions were consistent with measurements calculated from the corresponding ground-truth LV masks.



The evaluated measurements were:

\- LV cavity area

\- LV cavity perimeter

\- Equivalent diameter

\- Centroid coordinates

\- Bounding-box width and height



This experiment is a research evaluation of segmentation-derived measurements. It does not establish clinical measurement accuracy or diagnostic validity.



\## 2. Experimental Configuration



| Parameter | Configuration |

|---|---|

| Dataset | CAMUS |

| View | 4CH |

| Split | Official validation |

| Patients | 50 |

| Frames | 100 |

| Cardiac phases | ED and ES |

| Frames per phase | 50 |

| Segmentation model | 2D U-Net |

| Checkpoint | EXP-013 scale-off, seed 123 |

| Input resolution | 256 × 256 |

| Prediction threshold | 0.50 |

| Post-processing | None |

| Inference device | CPU |



The selected checkpoint was `unet\_4ch\_best\_full\_validation\_exp013\_scaleoff\_seed123.pth`. It was selected because it achieved the highest best validation Dice among the three EXP-013 seed runs (0.9371). This selection does not establish it as the final model for the complete project.



\## 3. Measurement Methodology



\### 3.1 Ground-truth and predicted masks



The original CAMUS ground-truth LV masks were loaded directly from the dataset. Predicted masks were generated using the selected U-Net checkpoint.



Inference was performed on the dataset's 256 × 256 input representation. The predicted binary masks were then restored to the original image dimensions using the stored image geometry.



The original ground-truth masks were used directly rather than resizing them to the model input resolution. This maintained a common original-image coordinate grid for measurement comparison.



\### 3.2 Measurement calculations



Let:

\- \\(N\\) be the number of foreground LV pixels.

\- \\(s\_r\\) be pixel spacing along the row axis.

\- \\(s\_c\\) be pixel spacing along the column axis.



\*\*Area\*\*



\\\[

A=N \\times s\_r \\times s\_c

\\]



\*\*Equivalent diameter\*\*



\\\[

D\_{\\mathrm{eq}}=\\sqrt{\\frac{4A}{\\pi}}

\\]



\*\*Centroid\*\*



The centroid was calculated from the mean foreground row and column coordinates, multiplied by their respective pixel spacings.



These coordinates are relative to the image-array origin; they are not transformed into anatomical or world coordinates.



\*\*Bounding-box dimensions\*\*



The width and height were calculated from the inclusive foreground extent along the column and row axes, respectively, and converted into millimetres using the corresponding pixel spacing.



\*\*Perimeter\*\*



Perimeter was estimated by counting exposed pixel edges and weighting each edge by its corresponding physical pixel spacing.



This is a grid-based boundary estimate. It is not a sub-pixel contour measurement.



\### 3.3 Evaluation metrics



Segmentation overlap was evaluated using Dice and Intersection over Union (IoU).



Measurement differences were evaluated using mean absolute error (MAE) and median absolute error.



For area, signed bias was also calculated:



\\\[

\\mathrm{Signed\\ Area\\ Bias}

=\\mathrm{Predicted\\ Area}-\\mathrm{Ground\\ Truth\\ Area}

\\]



A negative value indicates underestimation, while a positive value indicates overestimation.



Absolute relative area error was calculated as:



\\\[

\\mathrm{Relative\\ Error}(\\%)

=

\\frac{|A\_{\\mathrm{pred}}-A\_{\\mathrm{GT}}|}

{A\_{\\mathrm{GT}}}\\times100

\\]



\## 4. Quantitative Results



\### 4.1 Segmentation overlap



| Metric | Validation result |

|---|---:|

| Mean Dice | 0.9333 |

| Mean IoU | 0.8763 |



These values describe segmentation overlap on the 100 validation frames. They do not independently establish the accuracy of the derived geometric measurements.



\### 4.2 Measurement error



| Measurement | MAE | Median absolute error |

|---|---:|---:|

| LV area | 156.3103 mm² | 120.4298 mm² |

| LV perimeter | 7.6938 mm | 6.1600 mm |

| Equivalent diameter | 1.8373 mm | 1.3087 mm |

| Bounding-box width | 2.5287 mm | 1.8480 mm |

| Bounding-box height | 2.2977 mm | 1.8480 mm |



The results indicate that segmentation overlap and measurement error should be considered separately. A segmentation can achieve good overlap while still producing a meaningful difference in area or other geometric measurements.



\### 4.3 Area bias and relative error



| Analysis | Result |

|---|---:|

| Mean ground-truth area | 2468.70 mm² |

| Mean predicted area | 2452.13 mm² |

| Overall signed area bias | −16.57 mm² |

| Mean absolute relative area error | 7.03% |

| Median absolute relative area error | 4.37% |

| Mean centroid displacement | 1.97 mm |

| Median centroid displacement | 1.68 mm |



The overall signed bias is relatively small compared with the absolute measurement error. This is partly explained by the different error directions observed across frames.



An overall mean bias can conceal phase-specific or patient-specific differences.



\### 4.4 Phase-wise area analysis



| Phase | Frames | Mean signed area bias | Area MAE | Mean absolute relative error | Median absolute relative error |

|---|---:|---:|---:|---:|---:|

| ED | 50 | −43.20 mm² | 154.28 mm² | 5.37% | 4.18% |

| ES | 50 | +10.07 mm² | 158.34 mm² | 8.69% | 6.34% |



The ED results show average area underestimation, whereas the ES results show a small average area overestimation.



The ES phase also has a higher mean absolute relative area error. This indicates that the relative measurement discrepancy differs between the two cardiac phases.



Across all 100 frames:

\- 50 predictions overestimated ground-truth area.

\- 50 predictions underestimated ground-truth area.

\- No predictions had exactly equal predicted and ground-truth areas.



The near-zero overall signed bias should therefore not be interpreted as evidence that individual measurements are consistently accurate.



\## 5. Qualitative Failure-Case Analysis



Five validation cases with large absolute area errors were selected for visual inspection.



The visualizations included:

1\. Original ECHO image.

2\. Ground-truth LV mask.

3\. Predicted LV mask.

4\. Ground-truth and prediction boundary comparison.

5\. TP, FP and FN error map.



\### 5.1 Selected cases



| Patient / phase | Dice | Ground-truth area (mm²) | Predicted area (mm²) | Signed area error (mm²) | Dominant pattern |

|---|---:|---:|---:|---:|---|

| patient0291 ES | 0.8405 | 2754.57 | 2072.68 | −681.88 | Under-segmentation |

| patient0314 ES | 0.8782 | 1966.06 | 2485.91 | +519.85 | Over-segmentation |

| patient0291 ED | 0.9139 | 3317.01 | 2832.45 | −484.57 | Under-segmentation |

| patient0284 ES | 0.9123 | 2936.52 | 2465.33 | −471.19 | Under-segmentation |

| patient0328 ED | 0.8570 | 2063.77 | 2534.67 | +470.90 | Over-segmentation |



\### 5.2 Under-segmentation cases



\*\*patient0291 ES\*\*



The predicted region was substantially smaller than the ground-truth region. The error map showed a large number of false-negative pixels (7,653) compared with false-positive pixels (465). The predicted area was 681.88 mm² below the ground-truth area.



\*\*patient0291 ED\*\*



The prediction broadly followed the ground-truth shape but failed to capture part of its spatial extent. The error map contained 5,344 false-negative pixels and 236 false-positive pixels. The predicted area was 484.57 mm² below the ground truth.



\*\*patient0284 ES\*\*



The prediction was smaller than the ground-truth region, particularly around the lower-left boundary. The error map contained 4,980 false-negative pixels and only 13 false-positive pixels. The predicted area was 471.19 mm² below the ground truth.



\### 5.3 Over-segmentation cases



\*\*patient0314 ES\*\*



The predicted boundary extended beyond the ground-truth boundary, particularly along the lower boundary of the displayed cavity. The error map contained 5,597 false-positive pixels and 117 false-negative pixels. The predicted area exceeded the ground truth by 519.85 mm².



\*\*patient0328 ED\*\*



The predicted region extended beyond the ground-truth region, particularly along its lower boundary and right side. The error map contained 5,948 false-positive pixels and 984 false-negative pixels. The predicted area exceeded the ground truth by 470.90 mm².



\### 5.4 Qualitative interpretation



The selected cases demonstrate two principal error patterns:

\- Under-segmentation, in which the prediction excludes portions of the ground-truth LV cavity.

\- Over-segmentation, in which the prediction includes pixels outside the ground-truth LV cavity.



The error direction was not consistent across the selected patients and phases. These examples demonstrate possible failure patterns but do not establish their prevalence across the complete dataset.



The visual analysis does not establish the underlying cause of each error. No causal relationship with image quality, anatomy or acquisition conditions was tested.



\## 6. Discussion



EXP-014 demonstrates that geometric measurements can be derived from predicted LV cavity masks using original CAMUS image geometry and pixel spacing.



The validation results show that the selected segmentation model achieved a mean Dice of 0.9333 and mean IoU of 0.8763. However, the derived area measurements still showed a mean absolute error of 156.31 mm² and mean absolute relative error of 7.03%.



The phase-wise analysis revealed different signed area biases between ED and ES. The qualitative cases also demonstrated that both under-segmentation and over-segmentation can occur.



These findings are important for the next stage of the project because measurements derived from segmentation masks may influence downstream ED/ES volume estimation and ejection-fraction calculation.



In particular, a small overall signed bias does not guarantee small individual measurement errors. Therefore, downstream EF estimation should preserve patient-level ED/ES pairing and should be evaluated against reference values rather than assuming that segmentation overlap alone guarantees accurate EF estimation.



\## 7. Limitations



1\. The experiment used the official CAMUS validation split and only the 4CH view.

2\. The analysis included 50 patients and 100 ED/ES frames.

3\. The selected checkpoint was chosen from EXP-013 validation results and is not independently established as the final project model.

4\. The segmentation model used a fixed threshold of 0.50 without post-processing.

5\. Perimeter was estimated using exposed pixel edges and is grid-dependent.

6\. Centroid coordinates are relative to the image-array origin, not anatomical or world coordinates.

7\. Five qualitative cases were selected based on large absolute area errors and are not representative samples of all validation cases.

8\. The experiment does not establish clinical measurement accuracy, diagnostic reliability or medical validity.

9\. No independent external dataset was used for generalization evaluation.



\## 8. Conclusion



EXP-014 implemented and evaluated seven geometric properties of the LV cavity using ground-truth and U-Net-predicted segmentation masks.



Across 100 official validation frames, the predicted masks achieved mean Dice of 0.9333 and mean IoU of 0.8763. The LV area measurement MAE was 156.31 mm², with a mean absolute relative error of 7.03%.



The phase-wise and qualitative analyses demonstrated that area errors can occur in both directions. Consequently, segmentation-derived measurements require their own evaluation and should not be considered accurate solely because segmentation overlap is high.



The experiment establishes a measurement-extraction and evaluation component for the project's next development stage: ED/ES volume estimation and EF-based analysis.



\---



\*\*Experiment status:\*\* Completed  

\*\*Dataset:\*\* CAMUS official validation split  

\*\*Scope:\*\* 4CH ED/ES LV cavity measurements  

\*\*Interpretation:\*\* Research proof-of-concept; not clinically validated or diagnostic


# EXP-015: Simpson-Style LV Geometry and Diameter Search Audit

## 1. Objective

The objective of EXP-015 was to investigate the geometric procedure used to derive left ventricular (LV) long-axis and diameter measurements from CAMUS echocardiographic segmentation masks.

The investigation was motivated by the project's future EF-estimation objective and the need to understand the geometric behaviour of the CAMUS Simpson-style method before considering its use with the current 4CH segmentation pipeline.

The work examined:

- LV base and apex identification.
- Long-axis and perpendicular diameter construction.
- The original CAMUS diameter-search procedure.
- Initial-distance behaviour during boundary searches.
- Complete-line intersections with the resized binary LV mask.
- Agreement between original diameter measurements and independently detected contiguous intersection widths.

This experiment is a geometric implementation audit. It does not establish clinical measurement accuracy, calculate validated EF estimates, or demonstrate diagnostic performance.

## 2. Experimental Scope and Configuration

| Parameter | Configuration |
|---|---|
| Dataset | CAMUS |
| View | 4CH |
| Cases | Three selected training patient-phase cases |
| Cases examined | patient0182 ES, patient0318 ES, patient0411 ED |
| Mask source | Ground-truth LV masks |
| Target region | LV cavity, label 1 |
| Geometry implementation | CAMUS-inspired Simpson-style geometry |
| Diameters per case | 20 |
| Total diameters audited | 60 |
| Original search starting distance | 8 pixels |
| Isotropic spacing | 0.308 mm/pixel for the three audited cases |
| EF calculation | Not performed |

The three cases were selected from the previously inspected CAMUS training patients. The audit was intended to investigate the diameter-search behaviour in detail, not to establish population-level performance.

## 3. Geometry Methodology

### 3.1 Mask preparation

The CAMUS ground-truth labels were loaded for the selected patient and cardiac phase.

The LV cavity was extracted as a binary mask using label 1. The mask was transposed and its spacing order reversed to match the array convention used by the geometry implementation.

The geometry procedure then generated an isotropic resized mask.

### 3.2 Base and apex identification

The geometry implementation identifies a candidate LV base from the mask contour using its angle and contour-distance criteria.

The selected base endpoints are used to determine a base midpoint based on the contour indexing procedure.

The apex is identified as the contour point farthest from that midpoint.

The vector from the midpoint towards the apex defines the long axis.

### 3.3 Diameter construction

A perpendicular normal is calculated relative to the long axis.

Twenty sample positions are generated along the long axis using equally spaced fractions, excluding the terminal endpoint.

At each sample position, the original CAMUS procedure searches in both directions along the perpendicular normal.

The resulting two distances are added and converted to millimetres using isotropic spacing.

### 3.4 Original boundary-search behaviour

The original search begins at a distance of 8 pixels from the sample point.

The search checks the rounded image position. If the first sampled position is background or outside the image, the procedure returns the initial distance.

Otherwise, the search advances in 0.5-pixel increments until it reaches background or the image boundary.

Consequently, a returned distance of exactly 8 pixels does not necessarily represent a measured boundary crossing. It can indicate that the initial probe already encountered background.

This behaviour is retained in the original CAMUS implementation and was not modified during this investigation.

## 4. Initial Geometry Inspection

The geometry inspection examined selected ground-truth masks to assess whether the detected base, apex, and long axis were positioned plausibly relative to the LV cavity.

The previously inspected cases included:

- patient0182 ES
- patient0318 ES
- patient0411 ED

Visual inspection found that the detected base and apex were positioned plausibly relative to the visible cavity, and the long axis appeared to pass through the LV region.

These observations are qualitative visual checks. They do not constitute expert annotation, quantitative anatomical validation, or clinical validation.

## 5. Initial-Distance Investigation

An earlier first-diameter investigation identified cases in which both directional searches returned the initial 8-pixel distance.

The corresponding diameter was:

8 pixels + 8 pixels = 16 pixels

16 pixels × 0.308 mm/pixel = 4.928 mm

The same value occurred in the following cases:

| Patient | Phase | Original first diameter |
|---|---|---:|
| patient0182 | ES | 4.928 mm |
| patient0318 | ES | 4.928 mm |
| patient0411 | ED | 4.928 mm |

These results raised the question of whether the first diameter represented a true LV cavity width or merely the initial search distance.

The original implementation was preserved. Alternative search and intersection diagnostics were used only for investigation.

## 6. All-20-Diameter Audit

### 6.1 Objective

The all-20-diameter audit extended the first-diameter investigation to every diameter in the three selected cases.

The audit examined:

- Sample-point coordinates.
- Rounded sample-point membership in the binary mask.
- Interpolated mask value at the sample centre.
- Original search distance in each direction.
- Original search status in each direction.
- Original diameter in millimetres.
- Number of contiguous intersections along the complete normal line.
- Entry, exit, midpoint, and width of every detected interval.

### 6.2 Diagnostic procedure

For each of the 60 diameter positions, the audit:

1. Reproduced the original search in both normal directions with an 8-pixel starting distance.
2. Recorded the returned distances and search statuses.
3. Inspected the complete normal line through the resized binary mask.
4. Detected contiguous mask-intersection intervals using the existing diagnostic helper.
5. Recorded the signed entry and exit coordinates and calculated interval widths.
6. Compared original diameters with detected interval widths where the comparison was unambiguous.

The interval diagnostic uses bilinear interpolation of the resized binary mask and identifies contiguous runs above the 0.5 mask-value threshold.

The audit did not introduce a new interval-selection rule. In particular, it did not assume that the nearest or longest interval necessarily represents the anatomically correct LV diameter.

### 6.3 Generated outputs

The audit completed successfully and generated:

- `outputs/evaluations/exp015_all_diameter_intersections/all_20_diameters_summary.csv`
- `outputs/evaluations/exp015_all_diameter_intersections/all_20_diameters_intervals.csv`

The summary file contains 60 diameter records.

The interval file contains 66 detected interval records.

## 7. Quantitative Results

### 7.1 Centre membership

The number of rounded sample centres located inside the binary LV mask was:

| Patient | Phase | Sample centres inside mask |
|---|---|---:|
| patient0182 | ES | 19/20 |
| patient0318 | ES | 20/20 |
| patient0411 | ED | 19/20 |
| **Total** | | **58/60** |

The two sample centres outside the binary mask were the first diameter positions for patient0182 ES and patient0411 ED.

Patient0318 ES diameter 1 was inside the binary mask according to the rounded centre-pixel check. However, its bilinearly interpolated centre value was exactly 0.5.

All three first-diameter positions had an interpolated centre value of 0.5. This is a boundary-threshold value and should not be interpreted as equivalent to binary mask membership.

The verified total is **58/60 centres inside and 2/60 outside**.

### 7.2 Interval-count distribution

The complete-line intersection analysis produced:

| Number of intervals | Number of diameters |
|---:|---:|
| 1 | 58 |
| 2 | 1 |
| 6 | 1 |
| **Total** | **60** |

The mean number of detected intervals per case was:

| Patient | Phase | Mean intervals per diameter | Maximum intervals |
|---|---|---:|---:|
| patient0182 | ES | 1.25 | 6 |
| patient0318 | ES | 1.00 | 1 |
| patient0411 | ED | 1.05 | 2 |

### 7.3 Original search status

The original search statuses were grouped by the two search directions.

| Side A status | Side B status | Count |
|---|---|---:|
| valid_crossing | valid_crossing | 57 |
| initial_background | initial_background | 3 |
| **Total** | | **60** |

All three initial-background cases corresponded to diameter index 1:

- patient0182 ES
- patient0318 ES
- patient0411 ED

For these three cases, both directional searches returned 8 pixels, resulting in an original diameter of 4.928 mm.

The other 57 diameters had valid crossings in both directions.

### 7.4 Exceptional first-diameter intervals

The complete-line intersection analysis provided the following results:

**patient0182 ES, diameter 1**

Six intervals were detected. Their widths were approximately:

0.189, 0.333, 0.464, 0.590, 0.720, and 6.814 mm.

The original measurement was 4.928 mm.

**patient0318 ES, diameter 1**

One interval was detected, with a width of approximately 10.773 mm.

The original measurement was 4.928 mm.

**patient0411 ED, diameter 1**

Two intervals were detected, with widths of approximately 1.693 mm and 12.512 mm.

The original measurement was 4.928 mm.

These results demonstrate that the original initial-distance return does not consistently correspond to an individual complete-line intersection width.

No alternative interval was selected as a replacement measurement.

## 8. Agreement Analysis

### 8.1 Comparison population

The agreement analysis included only diameters satisfying both conditions:

- Original side A status was `valid_crossing`.
- Original side B status was `valid_crossing`.

Each of these 57 diameters had exactly one detected complete-line interval.

The original diameter was compared with the width of that interval.

The signed difference was defined as:

D_difference = D_original - D_interpolated

### 8.2 Results

The full-precision results were:

| Metric | Result |
|---|---:|
| Compared diameters | 57 |
| Mean signed difference | +0.144579 mm |
| Mean absolute difference | 0.144609 mm |
| Maximum absolute difference | 0.278895 mm |
| Minimum signed difference | -0.000844 mm |
| Maximum signed difference | +0.278895 mm |

The positive mean signed difference indicates that the original CAMUS measurements were, on average, slightly larger than the interpolated interval widths.

The small numerical differences indicate close agreement between the original search procedure and the complete-line interval-width calculation for these 57 cases.

This is a numerical consistency check between two procedures applied to the same resized binary masks. It is not independent anatomical validation.

## 9. Discussion

The all-20-diameter audit provides evidence that the original CAMUS search procedure generally agrees with the complete-line intersection diagnostic when both directional searches successfully find boundary crossings.

For the 57 valid-crossing diameters, each line contained one detected interval, and the mean absolute difference between the two measurements was approximately 0.145 mm.

However, the first diameter in each audited case exhibited a different behaviour.

The original searches returned the initial 8-pixel distance on both sides. The complete-line analysis found different intersection patterns across the three cases:

- Six intervals in patient0182 ES.
- One interval in patient0318 ES.
- Two intervals in patient0411 ED.

This shows that the initial-background condition can produce a fixed measurement that does not correspond to the complete-line interval width.

The interval analysis also demonstrates why selecting the nearest or longest interval without anatomical justification would be inappropriate. The observed intersections depend on the local shape and rasterized boundary of the binary mask.

The findings support retaining the original CAMUS method for reproducibility while documenting its initial-distance behaviour as a limitation.

## 10. Limitations

The following limitations apply:

1. Only three patient-phase cases were included in the all-20-diameter audit.
2. The analysis used ground-truth masks rather than U-Net-predicted masks.
3. The comparison was performed on resized binary masks and does not establish anatomical accuracy.
4. Bilinear interpolation and the 0.5 threshold are diagnostic choices that affect the detected intersection intervals.
5. A single detected interval does not independently establish that its endpoints correspond to the intended anatomical boundaries.
6. The 57-diameter agreement analysis is not an independent validation because both procedures use the same underlying mask and geometry.
7. No expert anatomical annotations or clinical reference measurements were used.
8. No EF estimation or EF-based classification was performed in this audit.
9. The current segmentation pipeline uses 4CH images. The audit does not establish the availability of a complete biplane Simpson measurement pipeline.

## 11. Research Decision

The original CAMUS geometry implementation will remain unchanged at this stage.

The three initial-background cases will be documented as methodological exceptions. No automatic correction, interval-selection rule, or replacement diameter calculation will be introduced without further investigation and justification.

The results provide a useful basis for the next stage of EF-method investigation, but they do not establish that the current 4CH geometry is sufficient for reliable EF estimation.

The CAMUS reference EF values and the official biplane Simpson methodology must remain distinct from any future single-view approximation or regression-based EF experiment.

## 12. Conclusion

EXP-015 investigated the CAMUS-inspired LV geometry and diameter-search procedure using ground-truth 4CH masks.

The all-20-diameter audit covered 60 diameters across three patient-phase cases and identified 66 complete-line intersection intervals.

Fifty-seven diameters had valid crossings in both original search directions and one detected interval. Their mean absolute difference from the complete-line interpolated interval widths was 0.144609 mm.

Three first-diameter measurements returned the initial 8-pixel distance on both sides, producing 4.928 mm measurements. Their complete-line intersection patterns differed, confirming that these measurements require caution.

The original implementation was preserved, and no unvalidated correction was introduced.

These findings contribute to the geometric investigation required before selecting and evaluating an EF-estimation approach. They do not establish clinical validity or completed EF estimation.


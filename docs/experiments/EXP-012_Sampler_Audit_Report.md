\# EXP-012 Supplemental Report: Training Augmentation Sampler Audit



\## 1. Purpose



This supplemental audit investigates whether the foreground-retention retry rule in the EXP-012 training augmentation implementation changes the distribution of sampled geometric transformations.



The specific question is whether the retry mechanism disproportionately rejects shrinking transformations and consequently biases accepted transformations toward magnification.



This was an offline audit. No model training, checkpoint modification, validation-based model selection, or test-split evaluation was performed.



\## 2. Experimental setup



| Item | Configuration |

|---|---|

| Dataset | CAMUS |

| Split | Official training split only |

| View | 4CH |

| Phases | ED and ES |

| Training frames | 800 |

| Input dimensions | 256 × 256 |

| Proposals per frame | 1,000 |

| Total proposals | 800,000 |

| Random seed | 42 |

| Scale range | 0.9–1.1 |

| Rotation range | −10° to +10° |

| Axis-0 translation | ±4% of image height |

| Axis-1 translation | ±1% of image width |

| Minimum foreground retention | 0.95 |

| Interpolation for masks | Nearest-neighbour |

| Border handling | Constant zero |



The audit reproduced the proposal sampling order and mask-warp acceptance condition used by `src/cv\_pipeline/augmentation.py`.



For each proposal, the audit sampled rotation, scale, axis-0 translation, axis-1 translation, and intensity gain. The mask was transformed using the same affine transformation convention and nearest-neighbour interpolation as the original implementation.



The proposal was accepted when:



`transformed\_mask\_pixels >= 0.95 \* original\_mask\_pixels`



The gain was sampled to preserve the random draw sequence but does not affect mask acceptance.



Each frame received 1,000 independent candidate proposals for characterization. These proposals were not treated as additional training samples.



\## 3. Overall sampler results



| Measurement | Result |

|---|---:|

| Total proposals | 800,000 |

| Accepted proposals | 501,455 |

| Rejected proposals | 298,545 |

| Acceptance rate | 62.6819% |

| Rejection rate | 37.3181% |

| Proposed scale mean | 1.00001 |

| Accepted scale mean | 1.03735 |

| Proposed scale median | 1.00002 |

| Accepted scale median | 1.03744 |



The proposed scale distribution was centred approximately at 1.0, consistent with uniform sampling over the configured interval.



The accepted scale distribution was shifted toward larger values. Its mean was 1.03735, indicating a substantial magnification bias among accepted proposals.



\## 4. Acceptance by scale interval



| Proposed scale interval | Proposed count | Accepted count | Acceptance rate |

|---|---:|---:|---:|

| 0.90–0.91 | 39,971 | 0 | 0% |

| 0.91–0.92 | 39,879 | 0 | 0% |

| 0.92–0.93 | 40,125 | 0 | 0% |

| 0.93–0.94 | 40,223 | 0 | 0% |

| 0.94–0.95 | 40,127 | 0 | 0% |

| 0.95–0.96 | 39,870 | 0 | 0% |

| 0.96–0.97 | 39,828 | 23 | 0.0577% |

| 0.97–0.98 | 39,863 | 21,342 | 53.5384% |

| 0.98–0.99 | 39,799 | 39,775 | 99.9397% |

| 0.99–1.00 | 40,261 | 40,261 | 100% |

| 1.00–1.01 | 40,484 | 40,484 | 100% |

| 1.01–1.02 | 39,573 | 39,573 | 100% |

| 1.02–1.03 | 39,849 | 39,849 | 100% |

| 1.03–1.04 | 39,760 | 39,760 | 100% |

| 1.04–1.05 | 40,049 | 40,049 | 100% |

| 1.05–1.06 | 39,967 | 39,967 | 100% |

| 1.06–1.07 | 40,318 | 40,318 | 100% |

| 1.07–1.08 | 39,962 | 39,962 | 100% |

| 1.08–1.09 | 40,046 | 40,046 | 100% |

| 1.09–1.10 | 40,046 | 40,046 | 100% |



The acceptance transition is concentrated around scale 0.975. This is consistent with the approximate relationship between linear scaling and foreground area:



`augmented\_area / original\_area ≈ scale²`



For example, a scale of approximately 0.975 produces an expected area ratio of approximately 0.951.



This relationship is approximate because rotation, translation, image boundaries, and rasterization also affect the transformed mask area.



The observed acceptance pattern is therefore not a strict scale cutoff. It is a strong scale-dependent selection effect.



\## 5. Acceptance by LV area and position



\### LV area groups



The 800 frames were divided into four approximately equal-sized groups based on original LV mask area.



| Area group | Frames | Acceptance rate |

|---|---:|---:|

| 1 | 200 | 62.6755% |

| 2 | 200 | 62.6935% |

| 3 | 200 | 62.6465% |

| 4 | 200 | 62.7120% |



The acceptance rates were highly similar across the four groups. This audit did not identify a meaningful difference in acceptance associated with original LV mask area.



\### Spatial-position groups



Frames were also grouped into a 4 × 4 grid using their original LV mask centroids.



The acceptance rates across the displayed position groups were broadly similar, with no obvious strong spatial pattern.



The position analysis is descriptive. It does not establish that translation-related clipping is absent, nor does it rule out smaller position-dependent effects.



\## 6. Interpretation



The main finding is that the foreground-retention retry rule changes the effective scale distribution.



Although the configured scale sampler proposes values approximately uniformly between 0.9 and 1.1, shrinking transformations are much more likely to be rejected. The accepted proposals consequently favour magnification.



The accepted mean scale of 1.03735 corresponds to an approximate area multiplier of:



`1.03735² ≈ 1.076`



This is a theoretical scale-based approximation, not a directly measured mean foreground-area increase from this sampler audit.



The overall proposal rejection rate was 37.3181%. This is a per-proposal rate, not the percentage of training frames left unaugmented. The original augmentation function retries up to five times before returning the unaugmented input.



The earlier preservation audit reported a mean of 1.58 attempts per frame and eight identity fallbacks among 800 frames. The sampler audit's overall acceptance rate implies approximately 1.60 attempts under a simplified independent-proposal model. These figures are consistent, although the two audits use different sampling procedures.



\## 7. Relationship to EXP-012



EXP-012 compared training with and without the configured augmentation across three random seeds.



The reported mean validation Dice was:



\- Baseline: 0.935793

\- Augmentation: 0.932257

\- Augmentation minus baseline: −0.003536



The augmentation condition performed below the baseline in all three paired seed comparisons.



The sampler audit identifies a concrete property of the augmentation implementation: the retry guard biases accepted geometric transformations toward magnification.



However, this audit does not establish that the magnification bias caused the lower validation performance in EXP-012.



Other possible explanations include image interpolation effects, changes to fan geometry and spatial priors, training dynamics, and ordinary seed-to-seed variation.



The results should therefore be interpreted as complementary evidence, not as a causal explanation of EXP-012.



\## 8. Limitations



1\. The sampler audit used one fixed random seed, 42.

2\. The audit used the official training split only and does not establish behaviour on other datasets or acquisition protocols.

3\. The 1,000 proposals per frame characterize the proposal acceptance mechanism; they are not 1,000 independent model-training runs.

4\. The scale-to-area relationship is approximate because affine transformations and rasterization affect mask area.

5\. Position-group results do not rule out smaller or more localized clipping effects.

6\. The audit evaluates mask acceptance and scale selection. It does not measure image realism, texture preservation, anatomical plausibility, or segmentation performance.

7\. The audit does not establish that the identified magnification bias caused the EXP-012 validation-performance difference.



\## 9. Research decision



The existing augmentation implementation will remain unchanged as the reference configuration for EXP-012.



No default parameter changes are justified solely by this audit.



A controlled follow-up experiment is recommended to investigate the scale component. A scale-off ablation could compare the existing baseline, existing full augmentation, and an otherwise identical augmentation condition with scale fixed at 1.0.



Such an experiment should preserve the official patient-level splits, use the same three seeds where feasible, evaluate on the untouched validation split, and leave the test split unused.



The proposed ablation would investigate whether the scale component contributes to the observed performance difference. It would not, by itself, separate the effect of scale variability from the effect of the retry guard.



\## 10. Generated audit files



The audit outputs are stored under:



`outputs/evaluations/augmentation\_sampler\_audit/`



\- `sampler\_summary.csv`

\- `scale\_distribution.csv`

\- `acceptance\_by\_area.csv`

\- `acceptance\_by\_position.csv`

\- `frame\_acceptance.csv`



The audit script is:



`scripts/audit\_augmentation\_sampler.py`



\## 11. Conclusion



The offline sampler audit demonstrates that the current foreground-retention retry rule substantially suppresses shrinking transformations and shifts the accepted scale distribution toward magnification.



This is a verified implementation-level property under the tested configuration and seed. It provides a concrete research question for a controlled follow-up ablation, but it does not establish the cause of the EXP-012 validation-performance difference or demonstrate that an alternative augmentation configuration would improve segmentation performance.



The augmentation implementation and EXP-012 checkpoints remain unchanged.


# Occlusion Robustness of ResNet-50 and ViT-B/16

**Project:** What Do Vision Transformers See That CNNs Do Not?

**Owner:** Team Member 1 (TV1)

**Official run:** `full10000_20261105T051900440637Z`

This report consolidates the original Occlusion handoff, the retained experimental results, and the paired analysis in [06_occlusion.ipynb](../notebooks/06_occlusion.ipynb). All Occlusion values come from saved predictions and analysis tables. No model inference was rerun to prepare this report. Cross-experiment observations are attributed to the corresponding team reports and are separated from explanatory hypotheses.

## Executive summary for report integration

- **Primary result:** ViT-B/16 has higher Top-1 accuracy at every tested nonzero occlusion level, despite near-matched same-run clean accuracy (80.80% ResNet, 80.75% ViT). At nominal 50% occlusion, the ViT advantage is 5.66 pp for center and 3.92 pp for random masks.
- **Paired robustness check:** On the fixed 7,615 images initially classified correctly by both models, these gaps become 7.223 and 5.030 pp. All four pointwise paired 95% bootstrap confidence intervals (CIs) exclude zero.
- **Cross-experiment implication:** Cropping shows a much smaller observed mean accuracy gap (+0.10 pp at 50% retained area); filtering and patch shuffling give different directions of prediction stability. Robustness is perturbation- and metric-dependent.
- **Mechanistic boundary:** Early spatial gradient sensitivity (ERF), class attribution (Grad-CAM), attention and cue preference provide complementary observations, not causal explanations. CKA shows partial representational alignment despite behavioral differences.

For TV6: use Sections 5–6 for Results, Sections 7–8 for Integrated Discussion, Section 9 for limitations and Section 11 for citations. This is an evidence handoff, not a replacement for the team-wide report.

## 1. Research Objective

We ask whether ResNet-50 and ViT-B/16 retain different classification performance when a controlled part of the input is hidden. We measure accuracy and prediction stability relative to each model's own clean predictions on the same images. A second question is whether the difference persists when both models initially classify an image correctly.

ResNet [1] and ViT [2] identify the model families. Input occlusion has been used to examine classifier sensitivity [3], and prior work has studied occlusion robustness in Vision Transformers [4]. These studies motivate the experiment; they do not supply its numerical results. Our fixed-mask evaluation differs from sliding occlusion-sensitivity maps and from the protocols in those papers.

The comparison concerns two pretrained checkpoints with their official preprocessing. It does not isolate architecture from training, capacity, or input preparation.

## 2. Experimental Setup

### 2.1. Data and models

The cohort contains 10,000 ImageNet-1K validation images: 1,000 classes and exactly 10 images per class. It is defined by the committed [analysis manifest](../data/manifests/analysis_10000_seed42.csv). The same image IDs and original zero-based labels are used for both models and every condition. Records are joined by `image_id`, rather than row position.

| Setting | ResNet-50 | ViT-B/16 |
| --- | --- | --- |
| Weights | `ResNet50_Weights.IMAGENET1K_V2` | `ViT_B_16_Weights.IMAGENET1K_V1` |
| Checkpoint | `resnet50-11ad3fa6.pth` | `vit_b_16-c867db91.pth` |
| Short-side resize | 232 pixels | 256 pixels |
| Center crop | 224 × 224 | 224 × 224 |
| Color / interpolation | RGB / bilinear, antialias enabled | Same |
| Tensor conversion | Float values in [0,1] | Same |
| Normalization mean | [0.485, 0.456, 0.406] | Same |
| Normalization std | [0.229, 0.224, 0.225] | Same |

There is no fine-tuning, test-time augmentation, or mask optimization. The original run used evaluation mode and `torch.inference_mode()` scoped to forward passes, batch size 16, CUDA, and an NVIDIA GeForce RTX 3060 Laptop GPU. PyTorch and torchvision versions recorded for inference are `2.5.1+cu121` and `0.20.1+cu121`.

### 2.2. Clean reference

The reference is the clean condition saved in this Occlusion run, not the full-50,000-image baseline or a historical prediction subset.

| Model | Clean Top-1 | Clean Top-5 |
| --- | ---: | ---: |
| ResNet-50 | 80.80% | 95.40% |
| ViT-B/16 | 80.75% | 95.31% |

On the full 50,000-image ImageNet validation baseline, Top-1 accuracy was 80.844% for ResNet and 81.066% for ViT (0.222 pp difference). That baseline motivates the comparison but is not the denominator or reference for the occlusion drop. Same-run clean Top-1 differs by 0.05 percentage points (pp). This is measured closeness, not a predefined matched-accuracy criterion.

## 3. Methodology

### 3.1. Perturbation order and mask geometry

The operation order is:

```text
Original RGB → official resize → official center crop → gray mask
             → tensor conversion → normalization → inference
```

A square mask with RGB fill `(128,128,128)` is applied to the 224 × 224 crop before normalization. The clean branch follows the same preprocessing without a mask. Severity `s` denotes nominal input area removed, with levels `0, 10, 20, 30, 40, 50%`.

```text
side(s) = round(224 * sqrt(s / 100))
```

The realized percentages are approximately 0.000, 10.047, 19.930, 30.152, 40.187, and 49.753 because the side length is an integer. Center masks use `left = top = (224 - side) // 2`. Random origins are sampled uniformly from valid integer coordinates `0..224-side`, inclusive. Right and bottom coordinates are exclusive.

For random masks, SHA-256 of `"42|<image_id>|<severity>"` initializes a local `random.Random` generator. Model identity is excluded, so both models receive the same input-space coordinates for each image and severity. Different severities use separate keys; masks are not nested.

The official resize sizes produce different fields of view. Matching coordinates on 224 × 224 inputs therefore does not ensure that the same source-image region is hidden.

![Examples of clean, center-masked, and random-masked inputs](../results/figures/experiments/occlusion/full10000_20261105T051900440637Z/final/occlusion_examples.png)

*Figure 1. Examples from each model's official crop. The illustrated masks have nominal area 30%; quantitative evaluation covers all six levels.*

### 3.2. Condition coverage

Clean predictions are computed once per model and reused as the 0% reference in both position curves. Each model has eleven distinct conditions: one clean, five center, and five random. The saved run contains 110,000 prediction rows per model, 24 summary rows, and 120,000 shared mask-coordinate rows, including zero-area rows for both positions.

The original generating code is the notebook. The reusable [occlusion.py](../experiments/occlusion/occlusion.py) module was extracted later and is not claimed to have generated the original artifacts.

## 4. Evaluation Metrics

For each model, position, and severity, accuracy uses all 10,000 images. Let `y_i` be the label and `T_k(i)` the top-k predicted classes.

```text
Top-k accuracy (%) = 100 * count(y_i in T_k(i)) / N, k in {1,5}
Absolute drop (pp) = clean accuracy - perturbed accuracy
Relative drop (%) = 100 * (clean accuracy - perturbed accuracy) / clean accuracy
Prediction consistency (%) = 100 * count(perturbed Top-1 = clean Top-1) / N
Prediction flip rate (%) = 100 - prediction consistency (%)
```

A negative drop means improvement. Consistency is not correctness: an unchanged wrong prediction is consistent. A flip can be correct-to-incorrect, incorrect-to-correct, or incorrect-to-a-different-incorrect label. Thus a higher flip rate does not necessarily imply a larger accuracy drop. The difference in accuracy between clean and perturbed inputs is the net balance of correct-to-incorrect and incorrect-to-correct transitions, whereas flip rate counts all label changes. Relative drop is undefined if clean accuracy is zero; neither model has that issue here. Top-1 and Top-5 drops are recorded separately.

For the additional paired analysis, conditional accuracy uses only the fixed intersection of clean-correct IDs. Accuracy gaps are always **ViT minus ResNet**, in pp. The four paired outcomes partition that intersection into both-correct, ResNet-only correct, ViT-only correct, and both-incorrect after occlusion.

## 5. Experimental Results

### 5.1. Accuracy across severity levels

All entries below are Top-1 percentages on the full cohort. The source is the retained [metrics.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/metrics.csv).

| Nominal masked area | ResNet center | ResNet random | ViT center | ViT random |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 80.80 | 80.80 | 80.75 | 80.75 |
| 10% | 77.65 | 79.14 | 78.81 | 79.37 |
| 20% | 73.67 | 76.36 | 75.46 | 77.34 |
| 30% | 68.30 | 71.60 | 71.72 | 73.31 |
| 40% | 62.97 | 66.55 | 67.75 | 69.53 |
| 50% | 56.84 | 60.48 | 62.50 | 64.40 |

![Top-1 accuracy across occlusion levels](../results/figures/experiments/occlusion/full10000_20261105T051900440637Z/final/accuracy_vs_occlusion.png)

*Figure 2. Full-cohort Top-1 accuracy for center and deterministic random masks. Each curve contains the same 10,000 images; the clean point is shared between positions.*

Accuracy declines across the observed levels for all four curves. ViT has higher Top-1 accuracy and smaller drops at every nonzero severity. Center masking produces lower accuracy than random masking at each evaluated nonzero level for each model.

### 5.2. Results at nominal 50% area

| Model / position | Top-1 (%) | Top-5 (%) | Top-1 drop (pp) | Relative Top-1 drop (%) | Consistency (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet / center | 56.84 | 79.42 | 23.96 | 29.65 | 62.21 |
| ViT / center | 62.50 | 83.13 | 18.25 | 22.60 | 69.38 |
| ResNet / random | 60.48 | 81.68 | 20.32 | 25.15 | 65.88 |
| ViT / random | 64.40 | 83.84 | 16.35 | 20.25 | 70.94 |

ViT's accuracy advantage is **5.66 pp** for center and **3.92 pp** for random. The corresponding reductions in accuracy drop relative to ResNet are 5.71 and 3.97 pp; these differ from accuracy gaps because the clean accuracies differ slightly.

![Top-1 accuracy drop across occlusion levels](../results/figures/experiments/occlusion/full10000_20261105T051900440637Z/final/accuracy_drop_vs_occlusion.png)

*Figure 3. Absolute Top-1 accuracy drop from each model's own clean reference, in pp. Lower values indicate better retention. The original plot shows point estimates; paired intervals at 50% are shown in Figure 5.*

### 5.3. Accuracy gaps and prediction stability

| Nominal area | Center gap (ViT − ResNet, pp) | Random gap (ViT − ResNet, pp) |
| ---: | ---: | ---: |
| 0% | -0.05 | -0.05 |
| 10% | +1.16 | +0.23 |
| 20% | +1.79 | +0.98 |
| 30% | +3.42 | +1.71 |
| 40% | +4.78 | +2.98 |
| 50% | +5.66 | +3.92 |

The gap increases across the tested nonzero severities in both positions. This is a descriptive severity trend, not a formal trend test. At 50%, ResNet/ViT flip rates are 37.79%/30.62% for center and 34.12%/29.06% for random. Hence ViT's advantage here is visible in both correctness and label stability. The center–random accuracy difference is 3.64 pp for ResNet and 1.90 pp for ViT at 50%; this describes these specific masking policies, not a controlled test of object versus background occlusion.

## 6. Additional Paired Analysis

### 6.1. Shared clean-correct cohort

Saved predictions were joined by image ID, with labels, unique keys, condition coverage, and correctness flags checked during the added notebook analysis. Correctness is calculated from predicted class and label. The clean groups are:

| Clean group | Number of images |
| --- | ---: |
| Both correct | 7,615 |
| ResNet only correct | 465 |
| ViT only correct | 460 |
| Both incorrect | 1,460 |
| Total | 10,000 |

The intersection of **7,615 images** is fixed for all conditional results. It accounts for differences in which clean images each model correctly classifies and does not replace the full-cohort evaluation.

### 6.2. Conditional robustness

The outcome counts in each row sum to 7,615. Accuracies are percentages; gaps are in pp.

| Position | Area (%) | Both correct | ResNet only | ViT only | Both incorrect | ResNet accuracy | ViT accuracy | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 10 | 7,105 | 142 | 240 | 128 | 95.167 | 96.454 | +1.287 |
| Center | 20 | 6,615 | 233 | 426 | 341 | 89.928 | 92.462 | +2.534 |
| Center | 30 | 6,048 | 316 | 650 | 601 | 83.572 | 87.958 | +4.386 |
| Center | 40 | 5,460 | 392 | 853 | 910 | 76.848 | 82.902 | +6.054 |
| Center | 50 | 4,797 | 486 | 1,036 | 1,296 | 69.376 | 76.599 | +7.223 |
| Random | 10 | 7,269 | 131 | 166 | 49 | 97.177 | 97.636 | +0.460 |
| Random | 20 | 6,897 | 226 | 313 | 179 | 93.539 | 94.682 | +1.142 |
| Random | 30 | 6,355 | 333 | 477 | 450 | 87.827 | 89.718 | +1.891 |
| Random | 40 | 5,790 | 392 | 685 | 748 | 81.182 | 85.030 | +3.848 |
| Random | 50 | 5,149 | 476 | 859 | 1,131 | 73.867 | 78.897 | +5.030 |

![Conditional accuracy on shared clean-correct images](../results/figures/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/paired_conditional_accuracy.png)

*Figure 4. Conditional Top-1 accuracy on the same 7,615 initially correct images. ViT retains higher accuracy at every evaluated nonzero severity for both positions.*

The advantage persists when initial correctness is held fixed by restricting the analysis to images both models classify correctly. This is a conditional comparison, not a removal of all confounding factors (for example, confidence and image difficulty). At center 50%, 1,036 images remain correct only for ViT, compared with 486 only for ResNet. At random 50%, the corresponding counts are 859 and 476.

### 6.3. Paired bootstrap intervals

We used 10,000 image-level paired percentile bootstrap resamples, seed 42, for accuracy gaps at 50% occlusion. Full-cohort resamples have size 10,000; conditional resamples have size 7,615. The intersection is fixed before resampling.

For each image, the correctness difference is -1, 0, or +1. Multinomial sampling of these three outcome counts is equivalent to resampling paired images for this statistic. Computation uses batches of 1,000, NumPy `default_rng(42)` (PCG64) reset for each interval, and linear-interpolated 2.5th/97.5th percentiles. This analysis uses only saved predictions.

| Condition | Population | N | Gap (pp) | 95% CI (pp) |
| --- | --- | ---: | ---: | --- |
| Center 50% | Full cohort | 10,000 | +5.660 | [4.810, 6.530] |
| Center 50% | Shared clean-correct | 7,615 | +7.223 | [6.225, 8.221] |
| Random 50% | Full cohort | 10,000 | +3.920 | [3.090, 4.760] |
| Random 50% | Shared clean-correct | 7,615 | +5.030 | [4.084, 5.962] |

![Paired accuracy gaps and bootstrap intervals](../results/figures/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/paired_accuracy_gap_ci.png)

*Figure 5. ViT-minus-ResNet accuracy gaps and 95% paired percentile intervals at nominal 50% area. Full and shared populations are shown separately. The dashed line marks zero.*

All four intervals exclude zero. They quantify image-level sampling uncertainty conditional on the retained masks, not variation across random-mask seeds. Resampling does not preserve class balance. No separate hypothesis tests or multi-seed variance estimates were added.

## 7. Discussion

### 7.1. What the paired evidence adds

Near-matched clean accuracy does not guarantee identical sets of correct images. The full cohort contains 925 images initially correct for only one model. The shared cohort fixes the starting correctness at 100% for both, and its post-mask accuracy is therefore a conditional retention rate. At center 50%, ViT retains 5,833 correct predictions and ResNet 5,283: a net difference of 550 images on the same 7,615 inputs. For random 50%, the corresponding net difference is 383 images. The larger conditional gaps show that the observed advantage is not restricted to images on which only ViT was correct initially. They do not prove that conditional and full-cohort gaps differ statistically, and the cohorts are not independent.

### 7.2. What the bootstrap establishes

Let d_i = I(ViT correct on image i) − I(ResNet correct on image i), where I is an indicator. The gap is 100 times the mean of d_i. Resampling the paired image records preserves the dependence of the two models' predictions on the same image. The positive interval endpoints support a positive gap under the stated sampling model. Because the original cohort is class-balanced while the bootstrap is unstratified, the intervals describe the chosen image-level resampling scheme rather than a class-quota-preserving design. They do not quantify training or mask-seed variability, nor are they simultaneous intervals across severities. No inference rerun is required for this analysis.

### 7.3. Behavioral interpretation

Under the evaluated protocol, this ViT checkpoint retains higher classification accuracy than the ResNet checkpoint as spatial evidence is removed. Nearly matched clean accuracy does not imply matching responses to occlusion. The shared clean-correct results show that the advantage is also present among images that both models initially recognize correctly.

The results support a behavioral robustness difference. They do not establish how the models use the remaining evidence. Combining information across visible regions, differing feature dependencies, and differing sensitivity to gray-mask boundaries are possible explanations. None was isolated by the experiment. Likewise, poorer center-mask performance is compatible with center-biased object evidence, but object-mask overlap was not measured.

The positive bootstrap intervals strengthen the comparison under the selected evaluation protocol. The direct empirical claim is that this ViT checkpoint better retains correctness and label stability under the specified gray-square occlusions; the mechanism remains unresolved. The analysis does not establish superior robustness to naturally occluded objects or arbitrary masks.

## 8. Cross-Experiment Integration

The following comparisons use existing team reports. They relate measurements with different targets and cohorts, without treating them as interchangeable. Cross-experiment mechanisms remain hypotheses unless separately tested.

### 8.1. Cropping: perturbation-dependent robustness

**Empirical findings.** The [Cropping report](../docs/adversarial_cropping_report.md) reports mean Top-1 accuracy of **75.93% for ResNet and 76.03% for ViT** at 50% retained source-image area, averaged over five positions. Their minimum aggregate accuracies are **75.11% and 75.12%**, at top-left and bottom-right respectively. ViT has higher prediction flip rates across the reported crop severities. These values are supported by the report and retained figures; raw predictions for the official Cropping run were not available in the reviewed repository or accessible local results, so they were not independently recounted.

Cropping retains a contiguous source-image region and then applies official resize/center crop. It changes field of view and the scale of retained features. Occlusion replaces part of the already resized/cropped input while preserving the geometry of the visible portions. Equal nominal percentages therefore do not specify equivalent visible content. Cropping also averages five positions, while Occlusion reports center and random separately. Similar aggregate crop accuracy does not imply matching prediction stability or equal response at every position.

**Quantitative contrast.** At nominal 50% occlusion, center and random accuracy gaps are +5.66 and +3.92 pp; at 50% retained crop area, the mean gap is +0.10 pp (75.93% versus 76.03%). Reported crop flip rates at this severity are 16.92% and 17.67% for ResNet and ViT. The latter result illustrates how near-equal aggregate accuracy can coexist with different label stability. The minimum aggregate crop accuracy is a minimum across five predefined positions, not a per-image adversarial optimization. Because the raw crop predictions were unavailable in the earlier review, no paired crop CI or equivalence test is claimed.

**Hypotheses.** Preserving a contiguous region and magnifying retained features may provide useful evidence for both models. Combining spatially distributed evidence or reacting differently to mask boundaries may matter more under occlusion. These explanations are consistent with the protocol differences but have not been isolated as mechanisms. In an idealized aspect-ratio-preserving crop retaining half the source area, each linear dimension is about 0.707 of the original and the corresponding resize can magnify retained features by approximately 1.414 relative to the uncropped source (before rounding and the official center crop). A center crop retains central content, whereas a center occlusion removes central content. Thus the two 50% settings cannot be interpreted as equivalent information-loss budgets. The strongest defensible explanation is that the interventions differ geometrically and behaviorally; the contribution of distributed evidence, magnification, and gray-boundary sensitivity remains hypothetical.

### 8.2. ERF: feature sensitivity and spatial distribution

**Empirical findings.** The [ERF report](erf.md) uses 2,000 images and gradients of an intermediate-feature scalar, not class logits. With shared preprocessing, ResNet A90 rises from **0.65% to 53.40%** across its four stages; ViT begins at **39.42%** at block 3 and reaches **53.53%** at block 12. A90 is the minimum pixel fraction containing 90% of gradient mass, not a contiguous region. Final-stage dispersion is **0.3068 versus 0.3514**. On 200 images, moving the probe to a quarter-grid location changes the final A90 gap from **0.2981 to 7.9250 pp**.

**Interpretation boundary.** ERF supports differences in intermediate-feature sensitivity, including spatial distribution despite similar final A90. It does not directly measure class evidence under a large mask. The hypothesis that dispersed sensitivity contributes to robustness is not established by these results, and final-stage A90 similarity is probe-dependent.

### 8.3. Grad-CAM: class-specific spatial attribution

**Empirical findings.** The [revised Grad-CAM/Attention report](gradcam_attention_revised.md) compares ground-truth-logit CAMs using ResNet `layer4[-1]` and ViT final-block `ln_1`. On the common 7 × 7 analysis grid, reported mean top-20% IoU is **0.1550**, and component counts are **1.552 versus 3.345** for ResNet/ViT. Largest-component ratios are **0.877 versus 0.621**. ResNet CAM regions are more connected under this measurement.

**Interpretation boundary.** This describes positive spatial attribution for a selected class, not the effect of removing that region. Native resolutions, target layers, and threshold ties limit comparability. The earlier report states that aggregate values were supplied by the experiment owner and had not been fully matched to exported cohort metrics; the revised report retains these values. They are reported findings, not newly validated evidence in this document. More fragmented attribution does not by itself explain the Occlusion advantage. In ViT, the selected pre-final-attention normalization layer permits gradients from the class logit to patch tokens before their final interaction with the classification token; a post-final patch representation need not have a direct gradient path to the classifier. The comparison aligns the analysis grid but cannot make the target tensors functionally equivalent. No localization ground truth or mask-overlap intervention establishes whether the highlighted regions are necessary for classification.

### 8.4. Attention: depth-dependent allocation

**Empirical findings.** On the reported 1,000-image cohort, head-averaged CLS-to-patch entropy falls from **0.9894 at block 3 to 0.7222 at block 12**. Patch-to-other-patch distant attention mass rises from **31.00% to 54.11%**. Distant means at least seven patch steps; CLS and self-attention are excluded. The final mass is close to the **53.93% uniform baseline**, not evidence of a strong preference for distant destinations.

**Hypothesis.** Attention between distant tokens provides a plausible route for combining visible information across the image. These clean-input attention summaries do not measure attention changes after masking, the content of value vectors, or the contribution of individual heads to robustness. They cannot establish that attention caused the observed accuracy difference. Numerical provenance has the same report-level qualification as Grad-CAM above.

### 8.5. Shape–Texture and texture perturbations

**Empirical findings.** The [TV4 report](tv4_report.md) uses **1,200 cue-conflict stimuli**, not the 10,000-image Occlusion cohort. Clean conditional Shape Bias is **21.24% for ResNet and 39.80% for ViT**, with coverage **71.00% and 68.25%**. Under Gaussian S3, mapped-category consistency is **19.00% versus 24.00%**; under bilateral S3 it is **50.00% versus 56.67%**. With 48-pixel patch shuffle, consistency instead favors ResNet: **63.08% versus 49.33%**.

**Interpretation boundary.** Shape Bias is `Shape/(Shape+Texture)` and must be read with coverage. It is not classification accuracy. An increase in conditional bias may occur as coverage falls. At 32-pixel patch shuffle, the reported consistency values are 54.33% for ResNet and 37.67% for ViT. ViT’s clean Shape Bias is 18.56 pp higher but remains below 50% among shape-or-texture responses. The different directions under filtering and shuffle reinforce the need to identify the perturbation and metric. A hypothesis linking cue preference to occlusion robustness remains untested. The Texture run's model metadata are incomplete, as noted in the TV4 report.

### 8.6. CKA: similarity of pooled representations

**Empirical findings.** The [CKA report](cka.md) compares spatial-mean ResNet stage outputs with mean ViT patch tokens, excluding CLS, on 10,000 images. Whole-cohort biased linear CKA peaks at ViT blocks **2, 4, 7, and 10** for ResNet stages 1–4, with scores **0.903906, 0.904623, 0.779259, and 0.465303**. Similarity is not uniform across depth.

**Interpretation boundary.** CKA describes relationships among pooled image representations. It does not identify which spatial evidence survives a mask, and pooling removes spatial structure. Low late-stage similarity can coexist with similar clean accuracy, but does not explain a robustness gap. No cross-experiment per-image association between CKA, attribution, and Occlusion performance is established here.

### 8.7. Integrated findings for TV6

| Finding | Evidence to integrate | Defensible interpretation | Claim to avoid |
| --- | --- | --- | --- |
| 1. Broader early spatial sensitivity and different cue preferences | ERF early/middle A90, Grad-CAM overlap and components, attention entropy/distant mass, conditional Shape Bias | The two checkpoints show different spatial sensitivity and cue-response patterns despite similar clean accuracy. Final ERF area convergence depends on the probe. | ViT sees information inaccessible to CNNs; attribution proves better localization. |
| 2. Occlusion advantage does not generalize uniformly across perturbations | Full and shared occlusion gaps, paired CIs, near-equal crop accuracy, filtering and shuffle consistency | ViT's advantage is clear under tested gray-square masking; the accuracy gap is much smaller under cropping, and stability favors ResNet under shuffle. | ViT is universally robust; crop equivalence is established; ERF or attention causes the advantage. |
| 3. Representational alignment varies with depth | CKA peaks at blocks 2/4/7/10, peak scores about 0.90/0.90/0.78/0.47 | Different processing and behavior coexist with strong early pooled-representation similarity and lower peak similarity at later stages. | CKA measures the fraction of shared information or proves functional equivalence. |

**Suggested integrated argument:** Establish near-matched clean accuracy, then distinguish feature sensitivity (ERF), class-specific attribution (Grad-CAM), token interaction (attention), and cue preference (Shape–Texture). Present Occlusion and Cropping as contrasting behavioral interventions, with filtering and shuffle adding metric-specific context. Finally use CKA to qualify any claim of absolute architectural difference. This is a narrative sequence, not a causal chain. The study answers the project question by identifying differences in how the two evaluated checkpoints respond to and represent visual information, not by proving that one architecture can access information the other cannot.

**Responses to the instructor's three concerns:** (1) explain why masking and cropping are not matched perturbations and identify plausible but untested mechanisms; (2) state explicitly what ERF and Grad-CAM measure and why their target representations constrain cross-model comparisons; (3) organize the findings into a common argument while marking empirical evidence and hypotheses separately.

## 9. Methodological Limitations

1. **Checkpoint and preprocessing confounds.** Training recipes, capacity, and architecture are not independently controlled. Resize 232 versus 256 changes visible content; paired mask coordinates do not remove this difference.
2. **One retained random placement.** Seed 42 supplies one random location per image/severity. There is no multi-seed variance estimate. Severity-specific masks are not nested.
3. **Nonuniform pixel coverage.** Uniform valid origins do not imply uniform pixel coverage. At nominal 50%, the 158-pixel square necessarily covers the central 92 × 92 region for every valid origin; random masking is not a center-excluding control.
4. **Artificial masks and unchanged labels.** Gray squares introduce internal boundaries and remove all cues in the masked area. Large masks can remove substantial object evidence, while the original label remains fixed. Object visibility was not annotated.
5. **Conditional cohort selection.** The 7,615-image intersection describes images initially correct for both models. It complements and does not replace full-cohort results.
6. **Bootstrap scope.** Intervals are image-level, pointwise percentile intervals for two positions and two populations at 50%. They do not preserve class quotas or quantify mask-seed, training-seed, or repeated-inference variation. The overlapping populations are not independent replications.
7. **Historical clean discrepancy.** ResNet historical baseline predictions on these IDs give 80.82% Top-1 versus 80.80% in this run. Two IDs change from correct to incorrect: `ILSVRC2012_val_00034713_n04552348.JPEG` and `ILSVRC2012_val_00030315_n03259280.JPEG`. Seventeen Top-5 class sets differ, but Top-5 correctness does not. ViT clean Top-1 and Top-5 sets match. The cause is unresolved; all Occlusion drops and paired analyses use same-run clean predictions.
8. **Scope and execution evidence.** Results concern one cohort and two checkpoints. The original metadata record an uncommitted working tree; some retained execution counts are null. Saved artifacts support the numerical analysis, but do not establish bitwise GPU reproducibility or full historical execution state.
9. **Cross-experiment evidence.** Cohorts, targets, geometry, and outcome definitions differ. Cropping raw predictions and complete Attention/Grad-CAM cohort exports were unavailable during the earlier review. No cross-experiment causal or matched per-image mechanism analysis is claimed.

## 10. Conclusion

ViT-B/16 retains higher Top-1 accuracy than ResNet-50 at all evaluated nonzero occlusion levels under the specified protocol. At nominal 50% area, full-cohort gaps are 5.66 pp for center and 3.92 pp for random. On the fixed shared clean-correct cohort, the gaps are 7.223 and 5.030 pp. All four paired bootstrap intervals exclude zero.

The findings support a perturbation-dependent behavioral advantage for the evaluated ViT checkpoint. They do not establish a universal Transformer advantage or a causal architectural mechanism. The team's Cropping, ERF, attribution, cue-bias, and representation results provide complementary observations whose targets and limitations must remain explicit.

### Recommended figures and reporting priorities

For the team-wide report, prioritize Figure 3 (accuracy drop over severity) and Figure 5 (paired gaps and intervals), with Figure 4 if space permits. Figure 2 contains overlapping information with Figure 3; Figure 1 is useful for a compact protocol illustration. Use original saved figures, not reconstructed illustrations. Report the clean reference, nominal severity, cohort denominator and metric in each relevant caption. If space is constrained, retain the paired results and the crop contrast in prose. Cross-experiment results whose raw exports are not yet available should retain their report-level provenance until checked by the relevant owner.

## 11. References

1. Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. “Deep Residual Learning for Image Recognition.” *CVPR*, 2016, pp. 770–778. [Proceedings](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). Model-family reference.
2. Alexey Dosovitskiy et al. “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.” *ICLR*, 2021. [Conference record](https://openreview.net/forum?id=YicbFdNTTy). Model-family reference.
3. Matthew D. Zeiler and Rob Fergus. “Visualizing and Understanding Convolutional Networks.” *ECCV*, 2014, pp. 818–833. [DOI](https://doi.org/10.1007/978-3-319-10590-1_53). Motivation for input occlusion as a sensitivity diagnostic; our protocol is different.
4. Muhammad Muzammal Naseer, Kanchana Ranasinghe, Salman H. Khan, Munawar Hayat, Fahad Shahbaz Khan, and Ming-Hsuan Yang. “Intriguing Properties of Vision Transformers.” *NeurIPS 34*, 2021. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/c404a5adbf90e09631678b13b05d9d7a-Abstract.html). Prior ViT robustness study with different models and conditions.

Project evidence is linked in Sections 5, 6, 8, and 12. Its numerical findings are the team's own experimental results, not values reproduced from these publications.

## 12. Reproducibility and Artifact Locations

**Integration note:** This report is located at `report/occlusion.md`. Relative links to the retained artifacts and team reports were checked before integration. The numerical results reuse the saved analyses; no inference was rerun.

All paths below are repository-relative. The original handoff has been moved into this report; this file is the consolidated Occlusion report.

### 12.1. Code and cohort

| Component | Location |
| --- | --- |
| Original generating notebook; paired analysis in Sections 10–13 | [notebooks/06_occlusion.ipynb](../notebooks/06_occlusion.ipynb) |
| Later extracted reusable module | [experiments/occlusion/occlusion.py](../experiments/occlusion/occlusion.py) |
| Model, data, and evaluation APIs | [src/models.py](../src/models.py), [src/data.py](../src/data.py), [src/evaluation.py](../src/evaluation.py) |
| Shared cohort | [data/manifests/analysis_10000_seed42.csv](../data/manifests/analysis_10000_seed42.csv) |
| Sampling configuration and protocol | [configs/analysis_set.json](../configs/analysis_set.json), [docs/experiment_protocol.md](../docs/experiment_protocol.md) |

The normalized-LF SHA-256 for the manifest and full cohort CSV is `eea185ba9e733636eb245c8d4eab3137f91af4be3d9a5f3766a48bf11d7b057f`. The original inference metadata record Python 3.12.7, NumPy 2.5.4, pandas 3.1.0, Pillow 13.0.0, PyArrow 26.0.0, and matplotlib 3.11.2, alongside the inference library versions in Section 2. These are recorded versions, not a new installation instruction.

### 12.2. Original official results

Directory: `results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/`.

| Artifact | Contents |
| --- | --- |
| [metrics.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/metrics.csv) | 24 model/position/severity summary rows |
| [metadata.json](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/metadata.json) | Run parameters, checkpoints, environment, cohort hashes, and execution provenance |
| [selected_images.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/selected_images.csv) | 10,000 IDs, original indices, and labels |
| [resnet50_predictions.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/resnet50_predictions.csv) | 110,000 condition-specific predictions |
| [vit_b_16_predictions.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/vit_b_16_predictions.csv) | 110,000 condition-specific predictions |
| [mask_coordinates.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/mask_coordinates.csv) | 120,000 shared coordinate rows |

Original figures are under `results/figures/experiments/occlusion/full10000_20261105T051900440637Z/final/`: `occlusion_examples.png`, `accuracy_vs_occlusion.png`, and `accuracy_drop_vs_occlusion.png` (Figures 1–3).

The prior verification record reports recounting all summary metrics from saved predictions, regenerating mask coordinates, and checking cohort hashes. This report reuses that evidence rather than performing another audit or inference run.

### 12.3. Additional analysis

Directory: `results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/`.

| Artifact | Contents |
| --- | --- |
| [clean_cohort_counts.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/clean_cohort_counts.csv) | Four clean-correctness groups |
| [paired_analysis.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/paired_analysis.csv) | Ten paired outcome and conditional-accuracy rows |
| [bootstrap_intervals.csv](../results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/bootstrap_intervals.csv) | Four gaps and paired bootstrap intervals, with denominator, seed, and method |

The two 300-DPI figures are under `results/figures/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/`: `paired_conditional_accuracy.png` and `paired_accuracy_gap_ci.png` (Figures 4–5). CSVs preserve more precision than the rounded report tables.

The notebook's added Sections 10–13 run independently from saved predictions. Only those new analysis cells were executed for this addition; original experiment cells and outputs were preserved. The additional export uses separate directories and refuses to overwrite existing files. No original `final` artifact was replaced.

# TV4 — Shape Bias và Texture Robustness

## 1. Methodology — Thiết lập

**Cohort:** 1.200/1.280 ảnh Geirhos cue-conflict; loại 80 ảnh cùng cue. **Models:** ResNet-50 V2 và ViT-B/16 V1, không fine-tune. Cùng IDs, labels và biến đổi RGB trước preprocessing; resize riêng 232/256 → crop 224. Khác checkpoint/preprocessing nên chưa cô lập kiến trúc.

**Mapping:** mean softmax ImageNet-1000 → 16 categories, rồi argmax. Shape/Texture/Neither xác định bằng hai cue labels. **Bias** = S/(S+T); **coverage** = (S+T)/1.200; **consistency** = mapped category không đổi; **retention** = giữ cue trong nhóm clean tương ứng. Không metric nào ở đây là classification accuracy.

Gaussian S1–S3: kernel/sigma 7/1,5; 13/3,0; 19/4,5. Bilateral: diameter 5/9/13, sigma color/space 25/50/100.

Shuffle dùng tiles 48/32 px. Clean và Gaussian S1/S2 được tái sử dụng giữa hai notebooks, không phải bằng chứng độc lập. Severity chưa hiệu chuẩn tương đương giữa Gaussian và Bilateral.

## 2. Results — Shape-vs-Texture Bias

**Bảng 1. Clean cue decisions.**

| Model | Shape | Texture | Neither | Coverage | Shape Bias (95% bootstrap CI) |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 181 | 671 | 348 | 71,00% | 21,24% (18,52–24,09) |
| ViT-B/16 | 326 | 493 | 381 | 68,25% | 39,80% (36,45–43,12) |

<table><tr>
<td width="50%"><img src="../results/tv4/figures/texture_transformation_grid.png" alt="Hình 1. Clean và sáu điều kiện filtering." width="100%"><br><em>Hình 1. Clean và sáu điều kiện filtering.</em></td>
<td width="50%"><img src="../results/tv4/figures/shape_bias_comparison.png" alt="Hình 2. Shape Bias và bootstrap CI95%." width="100%"><br><em>Hình 2. Shape Bias và bootstrap CI95%.</em></td>
</tr></table>

**Đọc kết quả:** ViT cao hơn **18,56 pp**, paired CI95% **[15,60; 21,66] pp**; thêm 145 Shape, giảm 178 Texture. Texture vẫn nhiều hơn Shape ở cả hai model.

### Controlled perturbation

**Bảng 2. Controlled perturbation: Shape Bias / coverage.**

| Condition | ResNet Shape Bias / coverage | ViT Shape Bias / coverage |
|---|---:|---:|
| Clean | 21,24% / 71,00% | 39,80% / 68,25% |
| Blur S1 | 48,86% / 54,75% | 66,76% / 58,17% |
| Blur S2 | 72,05% / 42,33% | 83,88% / 48,08% |
| Shuffle 48 px | 8,81% / 66,25% | 13,90% / 61,17% |
| Shuffle 32 px | 7,86% / 57,25% | 9,90% / 52,17% |

*Consistency ResNet/ViT: shuffle 48 px **63,08%/49,33%**; 32 px **54,33%/37,67%**, tính từ cùng paired predictions của Bảng 2.*

<table><tr>
<td width="50%"><img src="../results/tv4/figures/controlled_shape_bias_and_coverage.png" alt="Hình 3. Bias/coverage; error bars là CI của paired delta, dịch theo clean bias." width="100%"><br><em>Hình 3. Bias/coverage; error bars là CI của paired delta, dịch theo clean bias.</em></td>
<td width="50%"><img src="../results/tv4/figures/controlled_transition_heatmaps.png" alt="Hình 4. Clean → perturbed; ô là % của 1.200 ảnh, chung color scale." width="100%"><br><em>Hình 4. Clean → perturbed; ô là % của 1.200 ảnh, chung color scale.</em></td>
</tr></table>

<div style="break-before:page; page-break-before:always;"></div>

## 3. Results — Texture Robustness

### Prediction consistency

**Bảng 3. Prediction consistency (%).**

| Model | Gaussian S1 | Gaussian S2 | Gaussian S3 | Bilateral S1 | Bilateral S2 | Bilateral S3 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 46,58% | 25,83% | 19,00% | 79,33% | 64,50% | 50,00% |
| ViT-B/16 | 51,50% | 31,17% | 24,00% | 86,83% | 72,92% | 56,67% |

### Phân bố quyết định

**Bảng 4. Decision rates ở S3 (%).**

| Model / condition | Shape | Texture | Neither | Coverage |
|---|---:|---:|---:|---:|
| ResNet Gaussian S3 | 24,00% | 9,42% | 66,58% | 33,42% |
| ViT Gaussian S3 | 37,83% | 4,50% | 57,67% | 42,33% |
| ResNet Bilateral S3 | 19,25% | 35,17% | 45,58% | 54,42% |
| ViT Bilateral S3 | 33,58% | 27,25% | 39,17% | 60,83% |

### Decision retention

**Bảng 5. Decision retention ở S3 (%).**

| Model / condition | Shape retention | Texture retention |
|---|---:|---:|
| ResNet Gaussian S3 | 47,51% | 11,92% |
| ViT Gaussian S3 | 58,59% | 7,10% |
| ResNet Bilateral S3 | 73,48% | 50,97% |
| ViT Bilateral S3 | 80,06% | 53,55% |

![Decision retention](../results/tv4/figures/texture_decision_retention.png)

*Hình 5. Retention theo severity; mẫu số là nhóm clean của từng model.*

### Shape Bias và coverage

**Bảng 6. Shape Bias và coverage (%).**

| Model / condition | Shape Bias | Coverage |
|---|---:|---:|
| ResNet clean | 21,24% | 71,00% |
| ResNet Gaussian S3 | 71,82% | 33,42% |
| ViT clean | 39,80% | 68,25% |
| ViT Gaussian S3 | 89,37% | 42,33% |
| ResNet Bilateral S3 | 35,38% | 54,42% |
| ViT Bilateral S3 | 55,21% | 60,83% |

<div style="break-before:page; page-break-before:always;"></div>

![Shape Bias and coverage](../results/tv4/figures/texture_shape_bias_coverage.png)

*Hình 6. Shape Bias conditional và coverage theo severity; đường liền: Gaussian, nét đứt: Bilateral.*

## 4. Interpretation & Cross-experiment Discussion

### 4.1. Shape Bias vs. Coverage

Bảng 1 và Hình 2 cho thấy ViT tăng Shape lẫn giảm Texture so với ResNet. Nhưng ở Gaussian S2 → S3 (Hình 6), bias tăng **83,88% → 89,37%** dù Shape giảm **484 → 454**, coverage giảm **48,08% → 42,33%**. Texture giảm nhanh hơn làm tỷ lệ có điều kiện tăng; đây chưa phải cải thiện nhận diện shape. Transitions ở Hình 4 cũng cho thấy nhiều Texture đi sang Neither hơn Shape.

### 4.2. Texture Robustness

Bảng 3 và Hình 5 cho thấy ViT giữ overall prediction và Shape tốt hơn dưới filtering, còn ResNet giữ Texture tốt hơn dưới Gaussian. Khác biệt subgroup cho thấy stability không chỉ do cue preference; retention còn phụ thuộc nhóm clean khác nhau. Shuffle đảo chiều: Bảng 2 cho thấy bias và coverage giảm; consistency R/V còn **63,08%/49,33%** ở tile 48 px (ghi chú Bảng 2). Kết quả phù hợp với độ nhạy bố cục khác nhau, nhưng shuffle cũng tạo artifacts; severity giữa các họ chưa tương đương.

### 4.3. Occlusion, Cropping và ERF

**Bảng 7. Đối chiếu liên thí nghiệm.**

| Experiment | Bằng chứng ResNet / ViT | Đối chiếu |
|---|---|---|
| Occlusion, center 50% | Top-1 **56,84% → 62,50%**; [raw-verified metrics](https://github.com/chanhbui297/cnn-vit-interpretability/blob/98a66f17/results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/metrics.csv) | Cùng chiều filtering; mask xóa mọi cue trong vùng che. |
| Cropping, giữ 50%, TB 5 vị trí | Top-1 **75,93% → 76,03%**; [report TV5](../docs/adversarial_cropping_report.md), chưa raw-verified | Accuracy gần nhau; crop rồi resize khác mask. |
| ERF, shared crop, mốc cuối | A90 **53,40% → 53,53%**; dispersion **0,3068 → 0,3514**; [metrics](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_tests.csv) | Spatial sensitivity khác; không đo trực tiếp shape reliance. |

Bảng 7 cho thấy lợi thế ViT phụ thuộc phép đo. Mask xóa thông tin tại chỗ; crop rồi resize đổi scale/context, nên accuracy gần nhau khi crop không mâu thuẫn với occlusion. ERF phân tán hơn phù hợp với khác biệt spatial sensitivity, nhưng không đo shape reliance. Các kết quả có thể cùng tồn tại mà chưa chứng minh ERF hoặc Shape Bias gây robustness.

## 5. Limitations

Ảnh stylized và can thiệp nhiều cues hạn chế khái quát; bootstrap theo stimulus chưa xét nguồn lặp (160 shape/48 texture IDs); thiếu CI mọi robustness metric và model provenance Texture. TV1/TV5 dùng 10.000 ảnh ImageNet, TV3 dùng 2.000 ảnh, khác cohort TV4.

## Tài liệu tham khảo và dữ liệu

*Nguồn: [Geirhos](https://github.com/rgeirhos/texture-vs-shape), `results/tv4/`, notebooks TV4; audit/figures `dd848bfb`. CI: 2.000 bootstrap lượt riêng, 4.000 ghép cặp.*

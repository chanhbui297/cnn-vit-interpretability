# What Do Vision Transformers See That CNNs Do Not?

A completed Computer Vision study comparing **ResNet-50** and **ViT-B/16** through spatial attribution, feature sensitivity, robustness, and representation similarity. The study asks how the two pretrained checkpoints distribute and use image information when their clean classification accuracies are close.

Start with the [experiment reports](#experiments-and-reports) for methods and interpretation, or [saved results](#saved-results) for tables, predictions, and figures.

## Research questions

1. **Spatial processing:** How do Grad-CAM, Attention, and Effective Receptive Field (ERF) describe spatial information processing across depth?
2. **Behavioral robustness:** How do predictions respond to Occlusion, Cropping, cue conflict, filtering, and Patch Shuffle?
3. **Representation similarity:** How do pooled intermediate representations align across the two architectures, as measured by linear CKA?

## Main findings

Both models were evaluated on the same 50,000 ImageNet-1K validation images:

| Model | TorchVision weights | Parameters | Top-1 | Top-5 |
| --- | --- | ---: | ---: | ---: |
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V2` | 25,557,032 | 80.844% | 95.432% |
| ViT-B/16 | `ViT_B_16_Weights.IMAGENET1K_V1` | 86,567,656 | 81.066% | 95.318% |

The clean Top-1 gap is **0.222 percentage points (pp)**. Comparisons use these fixed checkpoints, with preprocessing and shared-crop settings documented for each experiment.

- **Spatial sensitivity varies with depth.** Under the shared-crop ERF setting, the first and final probes give A90 values of 0.65% and 53.40% for ResNet, compared with 39.42% and 53.53% for ViT. Grad-CAM and Attention provide complementary spatial measurements.
- **Robustness depends on the transformation.** At 50% Center Occlusion, Top-1 is 56.84% for ResNet and 62.50% for ViT. At 50% retained source-image area in Cropping, the five-position means are 75.93% and 76.03%. On the 7,615 images both models classify correctly when clean, the conditional Occlusion advantage also remains.
- **Cue preference and prediction stability are distinct.** Clean Shape Bias is 21.24% for ResNet and 39.80% for ViT, with Coverage of 71.00% and 68.25%. ViT has higher mapped-category consistency under filtering, while ResNet has higher consistency under Patch Shuffle.
- **Representation correspondence shifts with depth.** The strongest CKA matches for ResNet stages 1-4 occur at ViT blocks 2, 4, 7, and 10, with values 0.9039, 0.9046, 0.7793, and 0.4653.

See the linked reports for experimental definitions, integrated discussion, and the scope and limitations of these findings.

## Experiments and reports

All nine experiments have been completed. The notebooks are the experiment entry points; the saved-result links below identify the artifacts used to present their results.

| Experiment | Measurement | Notebook | Method and results |
| --- | --- | --- | --- |
| Baseline | ImageNet Top-1 and Top-5 accuracy | [01_baseline.ipynb](notebooks/01_baseline.ipynb) | [Baseline guide](docs/baseline.md) |
| Grad-CAM | Ground-truth-class spatial attribution, map agreement, and connected components | [02_gradcam.ipynb](notebooks/02_gradcam.ipynb) | [Grad-CAM and Attention report](report/gradcam_attention_revised.md) |
| Attention | CLS attention entropy and Distant Attention Mass | [03_attention.ipynb](notebooks/03_attention.ipynb) | [Grad-CAM and Attention report](report/gradcam_attention_revised.md) |
| ERF | Input-gradient sensitivity, A90, dispersion, and probe sensitivity | [04_erf.ipynb](notebooks/04_erf.ipynb) | [ERF report](report/erf.md) / [Execution guide](docs/erf.md) |
| Occlusion | Accuracy, prediction consistency, paired conditional accuracy, and bootstrap intervals | [06_occlusion.ipynb](notebooks/06_occlusion.ipynb) | [Occlusion report](report/occlusion.md) / [Usage guide](experiments/occlusion/README.md) |
| Adversarial Cropping | Crop-position accuracy, prediction flips, worst aggregate conditions, and transfer | [05_adversarial_cropping.ipynb](notebooks/05_adversarial_cropping.ipynb) | [Cropping report](report/adversarial_cropping_report.md) |
| Shape Bias | Shape/Texture/Neither decisions, Shape Bias, and Coverage | [shape_texture_bias.ipynb](notebooks/shape_texture_bias.ipynb) | [Shape-Texture report](report/tv4_report.md) |
| Texture Robustness | Mapped-category consistency, cue decisions, and retention under filtering and Patch Shuffle | [texture_robustness.ipynb](notebooks/texture_robustness.ipynb) | [Shape-Texture report](report/tv4_report.md) |
| CKA | Layer-wise similarity of pooled image representations | [05_cka.ipynb](notebooks/05_cka.ipynb) | [CKA report](report/cka.md) |

The [Occlusion report's cross-experiment discussion](report/occlusion.md#8-cross-experiment-integration) connects the spatial, robustness, and representation results.

## Saved results

The following links open the retained result bundles. Numerical tables in reports and notebook outputs are identified separately from prediction CSVs.

| Experiment | Numerical results | Figures |
| --- | --- | --- |
| Baseline | [Summary](results/metrics/baseline_notebook/full/summary.csv) and [full-validation predictions](results/metrics/baseline_notebook/full/) | Accuracy chart in the [baseline notebook](notebooks/01_baseline.ipynb) |
| Grad-CAM | [Report tables](report/gradcam_attention_revised.md) | [Connected components and largest-component ratios](results/figures/experiments/attention_gradcam/report/final/e1_cam_components.png) |
| Attention | [Report tables](report/gradcam_attention_revised.md) | [CLS entropy](results/figures/experiments/attention_gradcam/report/final/e2_cls_entropy.png), [Distant Attention Mass](results/figures/experiments/attention_gradcam/report/final/e2_distant_attention_mass.png), and [example maps](results/figures/experiments/attention_gradcam/report/final/e2_example_01.png) |
| ERF | [Main analysis tables](results/metrics/experiments/erf/validated_2000_20261104_ready/final/) and [200-image probe analysis](results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/) | [Main comparisons](results/figures/experiments/erf/validated_2000_20261104_ready/final/), [probe comparisons](results/figures/experiments/erf/validated_sensitivity_200_20261105/final/), and [source-run figures](results/figures/experiments/erf/) |
| Occlusion | [Original metrics, predictions, masks, and metadata](results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/final/) and [additional paired-analysis CSVs](results/metrics/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/) | [Original figures](results/figures/experiments/occlusion/full10000_20261105T051900440637Z/final/) and [paired-analysis figures](results/figures/experiments/occlusion/full10000_20261105T051900440637Z/additional_analysis/) |
| Adversarial Cropping | [Report tables](report/adversarial_cropping_report.md#3-results) and [notebook outputs](notebooks/05_adversarial_cropping.ipynb) | [Official-run figures](results/figures/experiments/adversarial_cropping/main10000_grid_kaggle_gpu_v1_20261106_9544b43/final/) |
| Shape Bias | [Summary](results/tv4/shape_texture_summary.csv), [predictions](results/tv4/shape_texture_predictions.csv), and [metadata](results/tv4/shape_texture_metadata.json) | [Shape Bias](results/tv4/figures/shape_bias_comparison.png), [decision counts](results/tv4/figures/decision_stacked_bar.png), and [category-level results](results/tv4/figures/category_shape_bias.png) |
| Texture Robustness | [Filtering summary](results/tv4/texture_summary.csv), [controlled-perturbation summary](results/tv4/controlled_perturbation_summary.csv), and [prediction, transition, and metadata files](results/tv4/) | [Filtering consistency](results/tv4/figures/texture_consistency_by_severity.png), [controlled perturbations](results/tv4/figures/controlled_shape_bias_and_coverage.png), and [TV4 figure collection](results/tv4/figures/) |
| CKA | [4 x 12 matrix](results/metrics/experiments/cka/full_20261105T011722Z_85319525/final/cka_matrix.csv) and [metadata](results/metrics/experiments/cka/full_20261105T011722Z_85319525/final/metadata.json) | [CKA heatmap](results/figures/experiments/cka/full_20261105T011722Z_85319525/final/cka_heatmap.png) |

The [ERF metric collection](results/metrics/experiments/erf/) retains the official-preprocessing, shared-crop, paired, and sensitivity source runs alongside the report analysis bundles. For Occlusion, `additional_analysis/` contains clean-cohort counts, all ten conditional-accuracy comparisons, bootstrap intervals, `paired_conditional_accuracy.png`, and `paired_accuracy_gap_ci.png` in the respective metric and figure directories. The experiment reports provide the associated run identifiers and methodological details.

## Data and experimental setup

- **ImageNet-1K validation:** 50,000 images for the full baseline. Subsequent ImageNet analyses use the [10,000-image manifest](data/manifests/analysis_10000_seed42.csv), or subsets documented for the individual experiment. The shared manifest contains 10 images per class, sampled with seed 42; ERF uses 2,000 images and Attention uses 1,000.
- **Shape-Texture cue conflict:** the `test` split of `rgeirhos/texture-shape-cue-conflict` contains 1,280 images. Shape-Texture analysis uses the 1,200 images with different shape and texture cues and the [16-category mapping](experiments/shape_texture_bias/official_mapping.py).
- **Model inputs:** RGB; official bilinear resize with short edge 232 for ResNet and 256 for ViT; center crop to 224 x 224; ImageNet normalization. Perturbation order and shared-crop settings are specified in the experiment reports.
- **Shared modules:** [src/models.py](src/models.py) loads fixed checkpoints in evaluation mode; [src/data.py](src/data.py) reads images and manifests; [src/evaluation.py](src/evaluation.py) provides prediction and metric helpers.

Dataset preparation and sampling are described in the [data guide](data/README.md), [analysis-set guide](docs/analysis_set.md), and [experiment protocol](docs/experiment_protocol.md). Raw datasets and pretrained weights are kept outside Git.

## Repository structure

```text
configs/                 Shared sampling configuration
data/manifests/          Committed image IDs and labels
docs/                    Setup guides and experimental protocol
src/                     Model/data loading and baseline evaluation
experiments/             Experiment implementations
notebooks/               Experiment workflows, analysis, and visualizations
results/metrics/          Baseline and experiment CSV/JSON artifacts
results/figures/          Experiment figures
results/tv4/              Shape-Texture predictions, summaries, metadata, and figures
report/                  Experiment reports and discussion
tests/                   Lightweight Cropping and analysis tests
requirements.txt         Project dependencies
```

## Using the repository

### Inspect saved results without inference

No dataset or model weights are needed to open the reports, CSV files, or PNG figures. Use the [saved-result links](#saved-results) to locate the relevant bundle. For example, from the repository root:

```python
from pathlib import Path
import pandas as pd

baseline = Path("results/metrics/baseline_notebook/full")
print(pd.read_csv(baseline / "summary.csv").to_string(index=False))

occlusion = Path("results/metrics/experiments/occlusion/full10000_20261105T051900440637Z")
print(pd.read_csv(occlusion / "additional_analysis/bootstrap_intervals.csv").to_string(index=False))
```

The saved-result table distinguishes report summaries, per-image outputs, figures, and notebook analysis so readers can choose the appropriate starting point.

### Set up a Python environment

The baseline was run with Python 3.12, PyTorch 2.5.1+cu121, and TorchVision 0.20.1+cu121. Consult the run metadata and experiment guides for recorded environments. From the repository root, a PowerShell setup is:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use a compatible PyTorch/TorchVision pair for the intended CPU or CUDA environment. Select this environment as the notebook kernel. For ERF statistical analysis with the recorded numerical-library versions, also follow the [ERF environment instructions](docs/erf.md) and [requirements-reproduce.txt](experiments/erf/requirements-reproduce.txt). Installing the root requirements alone does not pin the historical run environments.

### Prepare data and checkpoints for model execution

1. Follow the [ImageNet data guide](data/README.md) to place the 14 validation Parquet shards under `data/imagenet/data/`. The guide records the dataset revision and access procedure.
2. The Shape-Texture workflows load `rgeirhos/texture-shape-cue-conflict`, split `test`, through Hugging Face Datasets. See the [Shape Bias notebook](notebooks/shape_texture_bias.ipynb) for loading and cue selection. The dataset cache can be reused for later runs.
3. The shared loader uses `resnet50-11ad3fa6.pth` and `vit_b_16-c867db91.pth` in the standard PyTorch checkpoint cache. Downloads through `src.models.load_model` require explicit `allow_download=True`; individual entry points document their download settings.

### Run or analyze an experiment

Open the notebook listed in the experiment table and review its data paths, inference flags, and output settings before executing cells. Some notebooks run inference by default; **Run All is not a saved-results viewer**.

- For baseline CLI commands and output behavior, use the [baseline guide](docs/baseline.md).
- For ERF model execution and analysis of saved metrics, use the [ERF guide](docs/erf.md).
- For Occlusion metric aggregation and additional paired analysis, use the [Occlusion usage guide](experiments/occlusion/README.md) and the final sections of its notebook. Those paired-analysis cells use the saved official predictions.
- For the other experiments, use the notebook entry points in [Experiments and reports](#experiments-and-reports) and the corresponding [saved results](#saved-results).

Keep the recorded result bundles when exploring new settings. Choose separate output locations where supported and review each entry point's write behavior before running it. Per-image CSVs support metric aggregation for the analyses that retain them; plotting and statistical workflows are documented alongside their respective experiments.

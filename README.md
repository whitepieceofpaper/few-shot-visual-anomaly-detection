[README.md](https://github.com/user-attachments/files/37044676/README.md)# Few-Shot Visual Defect Detection under Real-World Shift

**NTU URECA Research Project | Computer Vision · Deep Learning · Industrial Anomaly Detection**

This project investigates how pretrained visual feature extractors can detect and localise industrial defects using only a few normal reference images, without training a defect-specific classifier. It examines performance across different datasets, reference sample sizes, image resolutions, feature representations and lighting conditions.

The objective is to develop a more reliable few-shot anomaly detection pipeline, particularly for challenging inspection scenarios where defects are small and false positives must be controlled.

## Key results

The optimised DINOv2 pipeline combines higher-resolution whole-image processing (448 × 448) with intermediate and final transformer features (layers 8 and 12).

### Four-shot performance

| Dataset | Image AUROC (%) | AU-PRO@30% (%) | AU-PRO@5% (%) | Strict localisation gain |
| --- | ---: | ---: | ---: | ---: |
| MVTec AD | 94.15 → **95.57** | 87.62 → **93.94** | 62.77 → **76.01** | +13.23 pp |
| VisA | 80.34 → **86.62** | 68.27 → **90.53** | 45.56 → **69.47** | +23.91 pp |
| MVTec AD 2 (public test) | 58.96 → **66.71** | 45.27 → **61.37** | 20.75 → **34.50** | +13.75 pp |

Values compare the 224 × 224, final-layer DINOv2 baseline against the optimised configuration. Results are means across three reference draws. Gains are paired mean differences in percentage points (pp); small rounding differences may occur.

Strict localisation also improved for 26 of 27 categories across MVTec AD and VisA in the four-shot setting.

### Reproduction of AnomalyDINO

Before developing the experimental pipeline, the published AnomalyDINO-S baseline was reproduced on MVTec AD using one normal reference image per category and three reference draws.

| Metric | Reproduced mean ± sample SD (%) | Published mean (%) |
| --- | ---: | ---: |
| Image AUROC | 96.519 ± 0.489 | 96.50 |
| AU-PRO@30% | 91.720 ± 0.077 | 91.70 |
| AU-PRO@5% | 75.035 ± 0.252 | Not reported in comparison |

The reproduced means differ from the published Image AUROC and AU-PRO@30% values by only 0.019 and 0.020 pp, respectively. AU-PRO@5% provides an additional assessment of localisation under a stricter false-positive constraint.

The reproduction uses the AnomalyDINO-S configuration, whereas the subsequent experiments use a separate DINOv2-based experimental pipeline. Their absolute scores should not be treated as a direct model ranking.

## Research questions

- **RQ1 — Feature representation:** How do the choice of pretrained feature extractor and the number of normal reference images affect few-shot defect detection?
- **RQ2 — Model optimisation:** Can higher input resolution, image tiling, multi-layer feature fusion and reference augmentation improve defect localisation?
- **RQ3 — Real-world robustness:** How does the anomaly detection pipeline respond to changes in illumination, and does the selected configuration retain its advantages across datasets?

## Methodology

1. **Reference selection:** Select normal training images using a fixed random seed. Compare 1, 2, 4, 8 and 16 reference images in the feature-extractor study, with three draws per setting.
2. **Feature extraction:** Obtain patch-level embeddings from frozen pretrained vision models (DINOv2, CLIP and Wide ResNet-50-2).
3. **Reference memory bank:** Store normal patch embeddings and compare query patch features against their nearest normal references.
4. **Anomaly scoring:** Use feature distances to identify patches that deviate from normal appearance.
5. **Anomaly localisation:** Convert patch anomaly scores into spatial anomaly maps, then compare against pixel-level ground-truth masks.
6. **Evaluation:** Report category-level and macro-average performance, together with variability across reference draws.

### Optimised DINOv2 configuration

| Component | Baseline | Optimised |
| --- | --- | --- |
| Feature extractor | DINOv2 ViT-B/14 | DINOv2 ViT-B/14 |
| Input resolution | 224 × 224 | 448 × 448 |
| Patch grid | 16 × 16 | 32 × 32 |
| Patch tokens per image | 256 | 1,024 |
| Transformer layers | 12 | 8 + 12 |
| Feature dimensions | 768 | 1,536 |
| Image processing | Whole image | Whole image |
| Reference augmentation | None | None |

Higher resolution preserves finer spatial information, while feature fusion combines representations from different depths of the transformer. This is intended to improve sensitivity to local defects without discarding higher-level contextual information.

### Evaluation metrics

- **Image AUROC:** Ability to rank defective images above normal images over possible decision thresholds.
- **AU-PRO@30%:** Area under the per-region overlap curve, evaluated up to a pixel false-positive rate of 30%.
- **AU-PRO@5%:** A stricter localisation metric evaluated up to a pixel false-positive rate of 5%, used to assess defect coverage while limiting false alarms.

A histogram-based AU-PRO implementation was also investigated to reduce the computational burden of pixel-level evaluation. On a sampled bottle-category validation, 4,096 bins produced absolute differences of approximately 0.00010 pp for AU-PRO@30% and 0.00046 pp for AU-PRO@5% relative to the exact sampled calculation.

## Main findings

- **Resolution is a major contributor:** On MVTec AD 2, increasing resolution from 224 to 448 improved four-shot AU-PRO@5% by 10.95 pp. Adding multi-layer fusion provided a further 2.79 pp.
- **Tiling is not universally beneficial:** Although feature fusion improved the tiled configuration, whole-image multi-layer processing performed better on strict localisation in the four-shot final comparison.
- **Reference augmentation has diminishing returns:** Brightness augmentation added only 0.12 pp to four-shot AU-PRO@5% on MVTec AD 2 while tripling the reference memory bank relative to the unaugmented optimised model.
- **Cross-dataset results are promising:** The fixed optimised configuration improved average detection and localisation metrics on both MVTec AD and VisA.
- **Accuracy comes at a computational cost:** The estimated four-shot FP32 reference bank grew from 3 MiB to 24 MiB, and measured shared evaluation runtime increased. The optimised model prioritises localisation performance over minimum computational cost.

## Datasets

| Dataset | Categories | Test images evaluated | Purpose |
| --- | ---: | ---: | --- |
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | 15 | 1,725 | Baseline reproduction and industrial defect analysis |
| [VisA](https://github.com/amazon-science/spot-diff) | 12 | 2,162 | More diverse object and defect appearances |
| [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) | 8 | 1,084 | Challenging public test scenarios and model optimisation |

## Notebook guide

| Notebook | Purpose |
| --- | --- |
| 01 | Preliminary DINOv2 few-shot anomaly detection investigation |
| 02 | AnomalyDINO baseline reproduction using three reference draws |
| 03 | Feature extractor and shot-count comparison — MVTec AD |
| 04 | Feature extractor and shot-count comparison — VisA |
| 05 | Feature extractor and shot-count comparison — MVTec AD 2 |
| 06 | Input resolution ablation |
| 07 | Image tiling investigation |
| 08 | Multi-layer feature fusion |
| 09 | Reference image augmentation |
| 10 | Lighting robustness evaluation |
| 11 | Final configuration comparison and optimisation |
| 12 | Cross-dataset evaluation of the selected configuration |

## Getting started

### Requirements

- Python and Jupyter Notebook / JupyterLab
- PyTorch, torchvision and Transformers
- NumPy, pandas, SciPy, scikit-learn, Matplotlib and Pillow
- The official AnomalyDINO repository and its dependencies, including FAISS, for Notebook 02

CPU execution is supported in the reproduction workflow; GPU acceleration is recommended for larger experiments where available. Consult each notebook's imports and the upstream model documentation for installation details.

### Running the experiments

1. Download and extract the datasets from their respective official sources; follow their usage terms.
2. Install the Python dependencies and obtain the pretrained model weights.
3. For the reproduction experiment, obtain the official AnomalyDINO implementation.
4. Open the desired notebook in Jupyter and modify its dataset, model, repository and output paths to match your machine.
5. Run the cells in order. Start with Notebooks 01–02 for the introductory investigation and reproduction, then proceed to the feature comparison, ablations and final evaluation.

The original experiments were conducted using local Windows paths. These need to be configured before running on a different machine. Full datasets and generated prediction maps are not required to be committed to GitHub.

## Reproducibility and limitations

- Results are descriptive means and sample standard deviations from three reference draws, rather than claims of statistical significance.
- The original seed-0 reproduction outputs were reused after checking recorded settings; the exact historical upstream code revision was not independently verified.
- The MVTec AD 2 public test results informed selection of the final configuration. They are not an independent final holdout evaluation.
- MVTec AD and VisA were also used during earlier feature-extractor experiments. The cross-dataset comparison therefore provides additional evidence of transferability, not a completely untouched external test.
- Some individual categories remain challenging despite improvements in macro-average performance.
- Further work should include independent holdout testing, additional reference draws, memory and inference profiling, and evaluation under broader real-world distribution shifts.

## References and acknowledgements

This project builds upon publicly available research implementations and benchmark datasets:

- [AnomalyDINO — Few-shot Anomaly Detection with DINOv2](https://github.com/dammsi/AnomalyDINO)
- [DINOv2 — Learning Robust Visual Features without Supervision](https://github.com/facebookresearch/dinov2)
- [CLIP](https://github.com/openai/CLIP)
- [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)
- [VisA / Spot-the-Difference](https://github.com/amazon-science/spot-diff)

The focus of this URECA project is the experimental comparison, evaluation methodology, optimisation and robustness analysis of few-shot industrial anomaly detection.


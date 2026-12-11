# few-shot-visual-anomaly-detection
Few-shot industrial anomaly detection using pretrained visual feature extractors.
# Few-Shot Visual Anomaly Detection under Real-World Shift

## Project Overview

This undergraduate research project investigates training-free, few-shot industrial anomaly detection and defect localisation using pretrained visual feature extractors.

## Research Objectives

- Investigate the effect of normal reference shot count on anomaly detection performance.
- Compare DINOv2, CLIP and WideResNet-50 feature representations.
- Evaluate performance across MVTec AD, VisA and MVTec AD 2.
- Investigate higher input resolution, image tiling, multi-layer features and reference-image augmentation.

## Methodology

- Frozen pretrained feature extractors
- Patch-level feature extraction
- Normal reference memory banks
- Nearest-neighbour cosine distance
- Image-level anomaly scoring
- Pixel-level anomaly mapping

## Preliminary Results

DINOv2-base was evaluated across all 15 MVTec AD categories using five shot settings and three reference draws, comprising 225 experiments.

| Shots | Image AUROC | AU-PRO 30% | AU-PRO 5% |
|---:|---:|---:|---:|
| 1 | 91.35% | 84.78% | 59.12% |
| 2 | 93.57% | 86.14% | 60.54% |
| 4 | 94.74% | 86.93% | 61.43% |
| 8 | 95.89% | 87.88% | 62.30% |
| 16 | 96.50% | 88.28% | 62.67% |

## Key Findings

- Increasing reference shot count improves overall anomaly detection performance, with diminishing returns.
- Object categories benefit more substantially from additional reference images than texture categories.
- Texture localisation performance deteriorates at higher shot counts under strict false-positive constraints.
- High image-level detection performance does not necessarily translate into accurate defect localisation.

## Technologies

Python, PyTorch, DINOv2, NumPy, SciPy, scikit-learn, Pandas, Matplotlib and Jupyter Notebook.

## Project Status

Research in progress. Official AnomalyDINO baseline reproduction and additional model comparisons are ongoing.

## References

- [AnomalyDINO](https://github.com/dammsi/AnomalyDINO)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

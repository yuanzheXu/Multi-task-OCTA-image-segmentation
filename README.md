# Multi-Task OCTA Image Segmentation

**Multi-task segmentation of retinal OCT/OCTA images on OCTA-500**

Yuanzhe Xu (<yuanzhexu42@163.com>), Yimin Zhang (<yiminzhang42@163.com>), Yanlin He (<ylhe@tjutcm.edu.cn>)  
Public Health Science and Engineering College, Tianjin University of Traditional Chinese Medicine, Tianjin 301617, China  
Corresponding author: Yanlin He

---

## Overview

Optical coherence tomography angiography (OCTA) enables non-invasive imaging of retinal microvasculature, while structural OCT provides complementary anatomical information about the retinal layers. Combining the two modalities is important for accurate segmentation of retinal vessels, the foveal avascular zone (FAZ) and retinal layer boundaries, especially in diseased retinas where vessels are thin, flow signals are attenuated and retinal anatomy is distorted.

This repository hosts our ongoing work on multi-task OCTA image segmentation on the OCTA-500 benchmark. The study covers multi-class vessel segmentation, retinal layer boundary localization and FAZ analysis with paired OCT and OCTA data. The repository is under construction; code, trained models and experimental results will be added here.

## OCTA-500 dataset

OCTA-500 is a public retinal OCT angiography dataset with paired OCT and OCTA volumes acquired at two fields of view (3 mm and 6 mm) from 500 subjects. The 3 mm subset contains 200 subjects and the 6 mm subset contains 300 subjects. Each subject is provided with volumetric B-scans, precomputed en-face projection maps and pixel-level annotations.

| Subset | Field of view | Subjects | Volume size (A-scan × B-scan × depth) | Train / Val / Test |
|---|---:|---:|---|---:|
| 3 mm | 3 mm | 200 | 304 × 304 × 640 | 140 / 10 / 50 |
| 6 mm | 6 mm | 300 | 400 × 400 × 640 | 240 / 10 / 50 |

- **Volumes.** For each subject, aligned OCT (structural) and OCTA (flow) volumes are stored as B-scan stacks. The 3 mm subset has 304 A-scans and 304 B-scans per volume, and the 6 mm subset has 400 A-scans and 400 B-scans per volume; both have 640 depth samples.
- **Projection maps.** En-face projections of OCT and OCTA volumes are provided for three slabs: full retina, ILM–OPL and OPL–BM.
- **Annotations.** `GT_CAVF` is a mutually exclusive five-class label: 0 background, 1 capillary, 2 artery, 3 vein, 4 FAZ. Additional binary labels include capillary, large vessel, artery, vein and 2D FAZ annotations, together with a 3D FAZ label (`GT_FAZ3D`) and six retinal layer boundaries (`GT_Layers`, including ILM and BM). Note that the binary `GT_Capillary` label covers all vessel classes (capillary, artery and vein), whereas class 1 of `GT_CAVF` is the capillary class only.
- **Splits.** The two subsets are divided at the subject level into mutually exclusive training, validation and test sets. The 3 mm and 6 mm subsets are evaluated separately.

<p align="center">
  <img src="docs/figures/octa500_samples.jpg" alt="OCTA-500 sample projections and CAVF annotation" width="94%">
</p>
<p align="center"><em>Representative en-face OCT projection, OCTA projection and GT_CAVF annotation from the 3 mm (top) and 6 mm (bottom) subsets of OCTA-500. In GT_CAVF, capillary, artery, vein and FAZ pixels are shown in red, orange, blue and green, respectively.</em></p>

## Research directions

The following directions are being developed on OCTA-500. Results will be reported in the manuscript and added to this repository.

1. **Multi-task retinal segmentation.** The primary task is CAVF multi-class segmentation of capillaries, arteries, veins and FAZ. Retinal layer boundaries are used as auxiliary geometric supervision for anatomical localization, and three-dimensional FAZ and retinal layer segmentation are studied as an independent extension. The tasks have different roles rather than being merged into a single unconstrained multi-task network.

2. **Anatomy-aware adaptive localization and projection.** Anatomical drift in diseased retinas can cause fixed-depth slab projections to miss the true retinal layers. We study OCT-guided estimation of retinal layer surfaces and adaptive projection slabs for en-face OCTA, reducing avoidable information loss before vessel segmentation.

3. **Modality-specific axial compression and projection.** OCT structural volumes and OCTA flow volumes differ in signal statistics and in how thin capillary signals should be preserved. We study separate axial encoding and projection operators for the two modalities, with the official projection maps and standard mean/max projections as controlled baselines.

4. **Reliability-guided OCT/OCTA fusion.** Structural OCT provides complementary cues where OCTA flow signals are weak or noisy. We explore reliability estimation from OCT structure and gated cross-modal feature fusion for vessel segmentation.

## Evaluation

Planned evaluation metrics include per-class Dice and IoU for capillary, artery, vein and FAZ, macro Dice and mIoU, clDice and centerline recall for capillaries, FAZ Dice, boundary distance and area error, and retinal layer boundary localization error. All comparisons follow a unified protocol on subject-level splits, and the 3 mm and 6 mm subsets are reported separately. Diseased subgroups are analyzed separately from normal cases where the sample size allows, with paired statistical tests and confidence intervals.

## Code and results

This repository is currently being prepared. The full implementation, including data preprocessing, projection and localization modules, model definitions, training and evaluation scripts, trained weights and detailed experimental results, will be released in this repository after the paper is published.

OCTA-500 is publicly available through IEEE DataPort.

## Citation

If you use OCTA-500 in your work, please cite the dataset paper:

```bibtex
@article{li2024octa500,
  title   = {OCTA-500: A retinal dataset for optical coherence tomography angiography study},
  author  = {Li, Mingchao and Huang, Kun and Xu, Qiuzhuo and Yang, Jiadong and Zhang, Yuhan and Ji, Zexuan and Xie, Keren and Yuan, Songtao and Liu, Qinghuai and Chen, Qiang},
  journal = {Medical Image Analysis},
  volume  = {93},
  pages   = {103092},
  year    = {2024},
  doi     = {10.1016/j.media.2024.103092}
}
```

The citation of our paper will be added here upon publication.

## Contact

- Yuanzhe Xu: <yuanzhexu42@163.com>
- Yimin Zhang: <yiminzhang42@163.com>
- Yanlin He (corresponding author): <ylhe@tjutcm.edu.cn>

For questions about the project or the code release, please contact the corresponding author.

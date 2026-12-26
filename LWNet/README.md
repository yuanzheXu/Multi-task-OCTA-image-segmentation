# LW-Net: Layer-wise anatomical projection for multi-task OCTA image segmentation

This folder hosts the code of **LW-Net**, the method described in the manuscript
*LW-Net: Layer-wise anatomical projection for multi-task OCTA image segmentation*.
The study is carried out on the public OCTA-500 dataset (3 mm and 6 mm subsets),
with 20-channel layer-wise anatomical projections as input.

## Method overview

- **Layer-wise anatomical projection.** The raw 640-depth OCTA volume is projected
  separately within five retinal layers and the ILM--OPL slab (maximum and mean
  projections, 12 channels), together with 8 depth-segment projections computed
  from the depth-resampled 128-depth volume. The resulting 20-channel 2D input is
  segmented by an Attention U-Net (width 64, 1.41M parameters).
- **Layer-boundary prediction.** A lightweight 2.5D U-Net predicts the retinal
  layer interfaces from the co-acquired structural OCT B-scans, so that no manual
  layer annotation is needed at inference.
- **Refinement modules.** A capillary refinement module (CRM) takes the raw OCTA
  depth slices, and a FAZ refinement module (FRM) takes the ILM--OPL maximum
  projection; each refines only its target class.

## Results on OCTA-500 test sets

| Subset | mIoU (%) | mDice (%) |
|---|---:|---:|
| OCTA_6 mm | 82.81 | 90.36 |
| OCTA_3 mm | 88.66 | 93.89 |

## Folder layout (planned)

```
LWNet/
├── data/        # dataset split and layer-wise projection builder
├── models/      # main network, 2.5D layer-boundary U-Net, CRM, FRM
├── train.py     # training entry
├── eval.py      # evaluation and metrics (IoU, Dice, clDice, FPR)
└── weights/     # trained weights
```

## Status

Code and trained weights are being prepared and will be released in this folder.
For the dataset itself, see the OCTA-500 description in the repository
[README](../README.md).

## Contact

- Yuanzhe Xu: <yuanzhexu42@163.com>
- Yimin Zhang: <yiminzhang42@163.com>
- Yanlin He (corresponding author): <ylhe@tjutcm.edu.cn>

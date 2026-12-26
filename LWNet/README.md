# LW-Net: Layer-wise anatomical projection for multi-task OCTA image segmentation

This folder hosts the code of **LW-Net**, the method described in the manuscript
*LW-Net: Layer-wise anatomical projection for multi-task OCTA image segmentation*.
The study is carried out on the public OCTA-500 dataset (3 mm and 6 mm subsets).

## Method overview

LW-Net is one model: the same width-64 attention U-Net is applied to three
complementary inputs, and the three five-class outputs are fused class-wise.

| Input view | Branch | Classes used |
|---|---|---|
| 20-channel layer-wise anatomical projection | main | all five classes |
| 128 raw OCTA depth slices (depth-resampled volume) | capillary refinement (CRM) | capillary |
| 1-channel ILM--OPL maximum projection | FAZ refinement (FRM) | FAZ |

- The 20-channel input is built by projecting the raw OCTA volume within five
  retinal layers and the ILM--OPL slab (12 anatomical layer channels) and by
  8 depth-segment projections of the depth-resampled volume.
- The layer interfaces are predicted from the co-acquired structural OCT
  B-scans by a lightweight 2.5D U-Net, so no manual layer annotation is needed
  at inference.
- The three instantiations share identical layers and width and differ only in
  the number of input channels of the first convolution (20 / 128 / 1,
  1.41M / 1.48M / 1.40M parameters).
- Fusion: the capillary probability of the CRM replaces the main one inside
  the 2-pixel band around the main capillary boundary (other classes are
  renormalised), the FAZ probability of the FRM replaces the main FAZ
  probability, and the label map is the argmax followed by keeping the largest
  connected FAZ component.

## Results on OCTA-500 test sets

| Subset | mIoU (%) | mDice (%) |
|---|---:|---:|
| OCTA_6 mm | 82.81 | 90.36 |
| OCTA_3 mm | 88.66 | 93.89 |

## Files

```
LWNet/
├── lwnet.py            # LWNet model (three input views of one attention U-Net) + fusion + predict
├── attentionunet.py    # attention U-Net topology shared by the three inputs
├── rawdepth_model.py   # raw-depth wrapper for the 128-channel input
├── models_zoo.py       # padding/cropping wrapper (and baseline backbones)
└── postprocess.py      # largest connected FAZ component
```

Usage:

```python
from lwnet import LWNet

model = LWNet.from_pretrained("path/to/weights", "3mm").eval()  # or load_branch_weights(...)
labels = model.predict(x_main20, x_raw128, x_faz1, band=2)       # [B, H, W] CAVF labels
```

## Status

Training scripts, the 2.5D layer-boundary U-Net and trained weights are being
prepared and will be added to this folder. For the dataset itself, see the
OCTA-500 description in the repository [README](../README.md).

## Contact

- Yuanzhe Xu: <yuanzhexu42@163.com>
- Yimin Zhang: <yiminzhang42@163.com>
- Yanlin He (corresponding author): <ylhe@tjutcm.edu.cn>

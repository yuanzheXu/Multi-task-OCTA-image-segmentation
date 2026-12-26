"""LW-Net model definition.

LW-Net is one model built on a single attention U-Net topology.  The same
width-64 attention U-Net is applied to three complementary inputs, and the
three five-class outputs are fused class-wise:

    input view                        branch                       classes used
    --------------------------------  ---------------------------  -------------
    X^(20) layer-wise projection      main                         k = 0..4
    X_128 raw depth slices (128 ch)   capillary refinement (CRM)   k = 1
    ILM-OPL max projection (1 ch)     FAZ refinement (FRM)         k = 4

The three branches share identical layers and width; they differ only in the
number of input channels of the first convolution (20 / 128 / 1) and are each
trained on their own input view.  At inference the capillary probability of
the CRM replaces the main one inside the K-pixel band around the main
capillary boundary (other classes renormalised to sum to one minus the
replaced capillary probability), the FAZ probability of the FRM replaces the
main FAZ probability, and the label map is the argmax followed by keeping the
largest connected FAZ component.

Checkpoint compatibility: each branch is the same wrapper module that train.py
saves (PadCrop2D(AttUNet(...)) for the 20-channel / 1-channel branches and
PadCrop2D(RawDepthOnly(AttUNet(...))) for the 128-channel branch), so the
existing weights load without key remapping.
"""

import glob
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attentionunet import AttUNet
from models_zoo import PadCrop2D
from postprocess import apply_postprocess
from rawdepth_model import RawDepthOnly

N_CLASSES = 5
DEFAULT_WIDTH = 64
BRANCH_INPUT_CHANNELS = {"main": 20, "capillary": 128, "faz": 1}


def build_attention_unet(in_channels, n_classes=N_CLASSES, channels=DEFAULT_WIDTH):
    """One instantiation of the attention U-Net shared by every LW-Net branch."""
    return PadCrop2D(AttUNet(in_channels, n_classes, channels=channels), 32)


def build_branch(name, in_channels=None, n_classes=N_CLASSES, channels=DEFAULT_WIDTH,
                 fixed_prefix=0):
    """Build one input branch of LW-Net.

    name: "main" (20-channel projection), "capillary" (128 raw depth slices)
    or "faz" (single-channel ILM-OPL projection).  For "capillary" the raw
    depth slices follow `fixed_prefix` leading projection channels, matching
    the dataset layout used during training; pass 0 when the depth slices are
    fed directly.
    """
    if name not in BRANCH_INPUT_CHANNELS:
        raise ValueError(f"unknown branch: {name}")
    in_ch = BRANCH_INPUT_CHANNELS[name] if in_channels is None else in_channels
    if name == "capillary":
        return PadCrop2D(RawDepthOnly(AttUNet(in_ch, n_classes, channels=channels),
                                      fixed=fixed_prefix), 32)
    return build_attention_unet(in_ch, n_classes, channels)


def _load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    return ckpt


class LWNet(nn.Module):
    """Complete LW-Net: shared attention U-Net topology with three input views."""

    def __init__(self, main_in=20, crm_in=128, faz_in=1, n_classes=N_CLASSES,
                 channels=DEFAULT_WIDTH, crm_prefix=0):
        super().__init__()
        self.cfg = dict(main_in=main_in, crm_in=crm_in, faz_in=faz_in,
                        n_classes=n_classes, channels=channels, crm_prefix=crm_prefix)
        self.main = build_branch("main", main_in, n_classes, channels)
        self.capillary = build_branch("capillary", crm_in, n_classes, channels,
                                      fixed_prefix=crm_prefix)
        self.faz = build_branch("faz", faz_in, n_classes, channels)

    def forward(self, x_main, x_raw, x_faz):
        """Return the five-class logits of the three branches."""
        return {
            "main": self.main(x_main),
            "capillary": self.capillary(x_raw),
            "faz": self.faz(x_faz),
        }

    def load_branch_weights(self, main=None, capillary=None, faz=None):
        """Load the trained weights of the three branches (state dicts)."""
        for name, path in (("main", main), ("capillary", capillary), ("faz", faz)):
            if path is None:
                continue
            getattr(self, name).load_state_dict(_load_state(str(path)))
        return self

    @classmethod
    def from_pretrained(cls, weights_dir, subset="3mm", **kwargs):
        """Load the three branches saved under `weights_dir` for `subset`."""
        d = Path(weights_dir)
        pats = {"main": f"*主模型*{subset}*.pt",
                "capillary": f"*CRM*{subset}*.pt",
                "faz": f"*FRM*{subset}*.pt"}
        paths = {}
        for name, pat in pats.items():
            hits = sorted(glob.glob(str(d / pat)))
            if not hits:
                raise FileNotFoundError(f"no {name} weights matching {pat} in {d}")
            paths[name] = hits[0]
        model = cls(**kwargs)
        model.load_branch_weights(**paths)
        return model

    @torch.no_grad()
    def predict(self, x_main, x_raw, x_faz, band=2, faz_largest=True):
        """Fused CAVF label maps [B, H, W] (numpy) from the three inputs."""
        out = self.forward(x_main, x_raw, x_faz)
        p = fuse_probabilities(out["main"].softmax(1),
                               out["capillary"].softmax(1),
                               out["faz"].softmax(1), band=band)
        lab = p.argmax(1).cpu().numpy()
        if faz_largest:
            lab = np.stack([apply_postprocess(x, faz_largest=True) for x in lab])
        return lab


def parameter_summary(model):
    """Parameter count of each instantiation of the shared attention U-Net."""
    return {name: sum(p.numel() for p in getattr(model, name).parameters())
            for name in ("main", "capillary", "faz")}


def _binary_dilation(mask, iterations):
    """4-connected dilation, matching scipy.ndimage.binary_dilation default."""
    m = mask.clone()
    for _ in range(iterations):
        out = m.clone()
        out[..., 1:, :] |= m[..., :-1, :]
        out[..., :-1, :] |= m[..., 1:, :]
        out[..., :, 1:] |= m[..., :, :-1]
        out[..., :, :-1] |= m[..., :, 1:]
        m = out
    return m


def _binary_erosion(mask):
    m = mask.float().unsqueeze(1)
    return (-F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)).squeeze(1) > 0.5


def capillary_band(p_main, k=2):
    """K-pixel band around the boundary of the main capillary prediction."""
    cpred = p_main.argmax(1) == 1
    bd = cpred & ~_binary_erosion(cpred)
    return _binary_dilation(bd, k)


def fuse_probabilities(p_main, p_cap, p_faz, band=2, eps=1e-6):
    """Class-wise fusion of the three branch outputs (probability tensors [B, 5, H, W]).

    band: integer K (replace capillary probability inside the K-pixel band
    around the main capillary boundary, default 2) or None / "swap" (replace
    on the whole image).  When p_cap or p_faz is None the corresponding step
    is skipped (ablation arms).
    """
    p = p_main.clone()
    if p_cap is not None:
        if band in (None, "swap"):
            mask = torch.ones_like(p[:, 0], dtype=torch.bool)
        else:
            mask = capillary_band(p_main, int(band))
        p[:, 1] = torch.where(mask, p_cap[:, 1], p[:, 1])
        others = [0, 2, 3, 4]
        mass = (1.0 - p[:, 1]).clamp(min=eps)
        nonc = p[:, others]
        nonc = nonc / nonc.sum(1, keepdim=True).clamp(min=eps) * mass.unsqueeze(1)
        p[:, others] = nonc
    if p_faz is not None:
        p[:, 4] = p_faz[:, 4]
    return p

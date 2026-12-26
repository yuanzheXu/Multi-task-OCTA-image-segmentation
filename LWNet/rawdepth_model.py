"""Raw-depth-only expert for the capillary refinement module (CRM).

The dataset always yields a few projection channels before the 128 raw depth
slices.  This wrapper drops those projections so the expert sees *only* the
128 raw depth channels, as required by the CRM design (main model keeps the 20
depth-feature channels; raw depth is used only here).
"""

import torch.nn as nn


class RawDepthOnly(nn.Module):
    def __init__(self, net, fixed):
        super().__init__()
        self.net = net
        self.fixed = fixed

    def forward(self, x):
        return self.net(x[:, self.fixed:])

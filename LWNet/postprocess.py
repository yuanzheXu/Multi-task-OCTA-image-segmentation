"""推理后处理（默认关闭，2026-12-01 新增）：

- FAZ（类 4）：只保留最大连通域（FAZ 是单连通中心凹无血管区）
- 血管（类 1-3）：去掉小于 min_vessel_px 的连通域（碎点）

阈值应在验证集上选，不碰 test。返回新的整型标签图。
"""

import numpy as np
from scipy import ndimage


def apply_postprocess(pred, min_vessel_px=0, faz_largest=True):
    out = pred.copy()

    if faz_largest:
        m = pred == 4
        if m.any():
            lab, n = ndimage.label(m)
            if n > 1:
                sizes = np.bincount(lab.ravel())
                sizes[0] = 0
                keep = int(sizes.argmax())
                out[m] = 0
                out[lab == keep] = 4

    if min_vessel_px > 0:
        for c in (1, 2, 3):
            m = out == c
            if not m.any():
                continue
            lab, n = ndimage.label(m)
            if n == 0:
                continue
            sizes = np.bincount(lab.ravel())
            small = np.where(sizes < min_vessel_px)[0]
            small = small[small > 0]
            if small.size:
                out[np.isin(lab, small)] = 0
    return out

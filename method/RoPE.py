from typing import Any, Optional, Tuple, Union
import torch
import torch.nn as nn

class Rope(nn.Module):
    def __init__(self):
        super().__init__()

# $$\theta_i = \frac{1}{\text{base}^{2i/d}}, \quad i = 0, 1, \dots, \frac{d}{2}-1$$
    def precompute_freqs_cis(dim:int,
                             end:int = 32*1024,
                             rope_base:float = 1e-6,
                             rope_scaling: Optional[dict] = None
                             ):
        # 參數講解 每個 head 的維度 head_dim
        # 最多要預先算幾個位置（序列最大長度）
        # 底數 base 越大 -> 最慢那組轉得越慢 -> 能分辨的距離越長
        # YaRN 的設定，None 代表不做長度外推
        freqs = (1.0/(rope_base ** (torch.arange(0, dim, 2).float() / dim)))
        # 每一組維度的旋轉角速度，單位是「每前進一個 token 轉幾弧度」
        attn_factor = 1.0
        # attn_factor：最後乘在 cos / sin 上的縮放，預設 1.0（等於沒有作用）
        


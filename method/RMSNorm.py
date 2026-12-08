from tokenize import tokenize
from typing import Any

import torch
import inspect

from sympy import true
from torch import nn
from transformers.integrations.mistral import tokenizer

# 首先，RMSNorm需要開方求和求倒數
# 開平方根
t = torch.rsqrt(torch.tensor(4.0))
# 創建全1張量（本質是創建一個全都是1的矩陣）
t2 = torch.ones(3,4) # 這個就是創建
class RMSNorm(nn.Module):
    def __init__(self, dim:int, eps:float=1e-6):#參數解釋：dim原公式中的d，eps是希臘字母/eps小數防止除數為0
        super().__init__()# 呼叫父類繼承父類語句
        self.dim=dim
        self.eps=eps
        self.wg=nn.Parameter(torch.ones(dim))

    def _norm(self,x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim = True) + self.eps) # x.pow(2)求平方.mean(-1,keepdim=True)
        # 求均值使用-1保持最後一個維度可以讓其在hidden_size上計算 (keepdim=True)：保留被平均掉的維度
    def forward(self,x):
        return self.wg * self._norm(x.float()).type_as(x)
        # 使用float處理可以讓精度不會丟失 .type_as(x)：轉回原本的型別

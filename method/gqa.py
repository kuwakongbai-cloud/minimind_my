from encodings import tis_620

import torch
import torch.nn as nn
from torch.nn.functional import dropout

# dropout_layer = nn.Dropout(p=0.5)
# t1=torch.Tensor([1,2,3])
# t2=dropout_layer(t1)
# print(t2)

# layer = nn.Linear(in_features=3,out_features=5,bias=True)
# t1=torch.Tensor([1,2,3])
# t2=torch.Tensor([[1,2,3]])
# output2 = layer(t2)
# print(output2)
#本质是线性变换，就是对应用的张量*w矩阵然后+b

# t=torch.tensor([[1,2,3,4,5,6],[7,8,9,10,11,12]])
# t_view = t.view(3,4)
# t_view2 = t.view(4,3)
# print(t_view)
# print(t_view2)

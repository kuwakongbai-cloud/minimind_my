# MokioMind：从零实现 Decoder-Only Transformer

> 一份围绕**模型为什么这样设计、每个模块如何计算、张量形状如何变化**编写的原理型 README。
>
> **项目状态：学习与开发中。** 本文描述的是当前源码所尝试实现的模型设计；它**不意味着当前上传的代码已经可以直接训练或推理**。源码中仍有若干实现问题，见文末「实现状态与待修复项」。

## 项目来源与复刻说明

**本项目是个人学习复刻项目，并非原创模型架构或原作者的官方仓库。** 主要参考 Bilibili UP 主 **[木乔_Mokio](https://space.bilibili.com/661890559)** 的 MokioMind 教学内容及公开源码，围绕 Decoder-Only Transformer、RoPE / YaRN、GQA、KV Cache 和 SwiGLU 进行理解、实现与技术笔记整理。

- **教学作者：** [木乔_Mokio（Bilibili）](https://space.bilibili.com/661890559)
- **直接参考仓库：** [Wood-Q/MokioMind（GitHub）](https://github.com/Wood-Q/MokioMind)
- **上游参考项目：** [jingyaogong/minimind（GitHub）](https://github.com/jingyaogong/minimind) —— MokioMind 原仓库 README 注明其基于 minimind 复刻。

本文档是对学习过程、核心原理及当前代码状态的个人整理，不能替代原作者的教程或作为原项目的官方文档。涉及原项目代码及素材的使用、转载或再分发，请以相应仓库实际声明的许可条款为准。
## 目录

- [项目来源与复刻说明](#项目来源与复刻说明)
- [1. 项目定位](#1-项目定位)
- [2. 模型整体架构](#2-模型整体架构)
- [3. 核心配置与张量形状](#3-核心配置与张量形状)
- [4. RMSNorm：归一化](#4-rmsnorm归一化)
- [5. RoPE：旋转位置编码](#5-rope旋转位置编码)
- [6. GQA：分组查询注意力](#6-gqa分组查询注意力)
- [7. Causal Mask：只关注历史](#7-causal-mask只关注历史)
- [8. KV Cache：自回归推理加速](#8-kv-cache自回归推理加速)
- [9. SwiGLU：门控前馈网络](#9-swiglu门控前馈网络)
- [10. Transformer Block 与残差连接](#10-transformer-block-与残差连接)
- [11. 从 Token 到 Logits](#11-从-token-到-logits)
- [12. 训练目标与生成过程](#12-训练目标与生成过程)
- [13. 参数量与缓存开销估算](#13-参数量与缓存开销估算)
- [14. 源码结构与当前进度](#14-源码结构与当前进度)
- [15. 建议的验证顺序](#15-建议的验证顺序)
- [致谢（Acknowledgements）](#致谢acknowledgements)



## 1. 项目定位

MokioMind 是一个基于 PyTorch、参考 Hugging Face Transformers 接口组织的**自回归语言模型（Autoregressive Language Model）**学习项目。当前主体采用 **Decoder-Only Transformer**：给定前面的 Token，预测下一个 Token。

当前设计的核心组成包括：

- **Token Embedding**：把离散的 Token ID 映射为连续向量。
- **RMSNorm**：通过均方根归一化稳定特征尺度。
- **RoPE**：通过旋转 Query / Key 编码位置信息。
- **GQA（Grouped-Query Attention）**：8 个 Query Heads 共享 2 组 Key / Value Heads，减少 KV Cache 开销。
- **Causal Self-Attention**：禁止当前位置关注未来 Token。
- **SwiGLU FFN**：门控前馈网络，提供非线性表达能力。
- **Pre-Norm + Residual**：在子层之前归一化，在子层之外保留残差路径。
- **KV Cache**：缓存历史 Key / Value，避免逐 Token 生成时反复计算历史投影。
- **LM Head**：将隐藏向量投影到词表，得到每个 Token 的预测分数（logits）。

配置中还预留了 **MoE（Mixture of Experts）** 参数，但当前上传源码中**没有实现 MoE 路由、专家网络或辅助负载均衡损失**；不能把它描述成已经具备的功能。

## 2. 模型整体架构

```mermaid
flowchart TD
    A[Input token IDs] --> B[Token Embedding]
    B --> C[Embedding Dropout]
    C --> D[Transformer Block × N]
    R[预计算 RoPE cos / sin] -.传入各层.-> D
    D --> E[Final RMSNorm]
    E --> F[LM Head]
    F --> G[Logits over vocabulary]
    G --> H[选择下一个 Token / 计算语言模型损失]

    subgraph Block [单个 Transformer Block]
       X[Hidden States] --> N1[RMSNorm]
       N1 --> ATT[GQA Causal Self-Attention]
       ATT --> ADD1[Residual Add]
       X --> ADD1
       ADD1 --> N2[RMSNorm]
       N2 --> FFN[SwiGLU FFN]
       FFN --> ADD2[Residual Add]
       ADD1 --> ADD2
       ADD2 --> Y[Hidden States]
    end
```

这个结构的关键点是：**RoPE 并不把一个“位置向量”直接加到 Embedding 上，而是在每一层 Attention 中作用于 Q 与 K**；Pre-Norm 下的两次残差相加也不能省略。

## 3. 核心配置与张量形状

以当前 `MokioMindConfig` 的默认值为例：

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `vocab_size` | 6,400 | 词表大小 \(V\) |
| `hidden_size` | 512 | 模型隐藏维度 \(D\) |
| `num_hidden_layers` | 8 | Transformer Block 层数 \(L\) |
| `num_attention_heads` | 8 | Query Head 数量 \(H_q\) |
| `num_key_value_heads` | 2 | Key/Value Head 数量 \(H_{kv}\) |
| `head_dim` | 64 | 单头维度，\(D/H_q\) |
| `n_rep` | 4 | 每组 KV 对应的 Query Head 数量，\(H_q/H_{kv}\) |
| `intermediate_size` | 1,408（自动推导） | SwiGLU 中间层宽度 |
| `max_position_embeddings` | 32,768 | 预计算 RoPE 表的最大长度 |
| `rope_theta` | 1,000,000 | RoPE 频率基数 |
| `hidden_act` | `silu` | SwiGLU 门控分支激活函数 |
| `dropout` | 0 | 默认关闭 Dropout |
| `flash_attention` | `True` | 尝试使用 PyTorch SDPA 实现 Attention |
| `inference_rope_scaling` | `False` | 默认不启用 YaRN 风格频率缩放 |
| `use_moe` | `False` | MoE 配置占位，尚未实现实际计算 |

> `intermediate_size` 在当前 `FeedForward.__init__()` 中按 `int(hidden_size * 8 / 3)` 计算，再向上取整为 64 的倍数：`ceil(1365/64)×64 = 1408`。

假设一个 Batch 有 \(B=2\) 个样本，每个样本包含 \(S=128\) 个 Token：

| 流程 | 张量形状 | 说明 |
| --- | --- | --- |
| `input_ids` | `[2, 128]` | 每个位置是整数 Token ID |
| `embed_tokens(input_ids)` | `[2, 128, 512]` | Token 向量 |
| Query 投影并拆头 | `[2, 128, 8, 64]` | 8 个 Q Heads |
| Key / Value 投影并拆头 | `[2, 128, 2, 64]` | 各有 2 个 KV Heads |
| `repeat_kv()` | `[2, 128, 8, 64]` | 逻辑上扩展到 8 Heads |
| 转换维度后 Q / K / V | `[2, 8, 128, 64]` | 适合批量矩阵乘法 |
| 注意力权重 | `[2, 8, 128, 128]` | 每个 Query 位置对应所有可见的 Key 位置 |
| Attention 输出合并 Heads | `[2, 128, 512]` | 恢复隐藏维度 |
| SwiGLU 中间张量 | `[2, 128, 1408]` | 上投影 / 门控分支 |
| 最终隐藏状态 | `[2, 128, 512]` | 保持形状 |
| `lm_head` 产生的 `logits` | `[2, 128, 6400]` | 每个位置对所有词表项打分 |

## 4. RMSNorm：归一化

RMSNorm（Root Mean Square Normalization）对向量的均方根进行归一化，不需要像 LayerNorm 一样先减去均值。

对于长度为 \(D\) 的向量 \(x\)：

\[
\operatorname{RMSNorm}(x)_i
=\gamma_i\frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2+\varepsilon}}
\]

其中：

- \(\gamma\) 是可训练的缩放参数，对应 `nn.Parameter(torch.ones(dim))`。
- \(\varepsilon\) 是小常数，防止除零与数值不稳定。
- `x.float()` 常用来在归一化统计时提升精度，再转换回输入 dtype。

核心实现：

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms_inverse = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        normalized = (x_fp32 * rms_inverse).to(dtype=x.dtype)
        return self.weight * normalized
```

**为什么使用 Pre-Norm？** 在 Attention 和 FFN 前执行归一化，并将未经子层计算的输入通过残差支路直接相加，有利于深层网络中信息与梯度传播。

## 5. RoPE：旋转位置编码

### 5.1 原理

Attention 原本只通过内容计算相关性，无法天然区分两个 Token 的位置。RoPE（Rotary Position Embedding）将向量的二维分量配对，按位置 \(p\) 对 Q 和 K 进行旋转。

对任意二维向量 \((a,b)\)，角度 \(\phi\) 的旋转为：

\[
\begin{bmatrix}a'\\b'\end{bmatrix}
=\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}
\begin{bmatrix}a\\b\end{bmatrix}
\]

第 \(i\) 组分量的基础角频率：

\[
\omega_i=\theta^{-2i/d},\quad i=0,1,\ldots,d/2-1
\]

其中 \(d=\text{head\_dim}\)，\(\theta=\text{rope\_theta}\)。第 \(p\) 个位置的旋转角度为 \(p\omega_i\)。

旋转具有一个重要性质：**对 Q、K 同时按各自位置旋转后，它们的点积可以反映相对位置差**。例如位置 \(m\) 与位置 \(n\) 的旋转矩阵满足 \(R(m)^TR(n)=R(n-m)\)。

### 5.2 张量形状

```text
head_dim = 64
基础频率 ω          : [32]
位置索引 p          : [32768]
outer(p, ω)         : [32768, 32]
重复拼接 cos / sin  : [32768, 64]
```

当前代码采用**前半维 / 后半维配对**的约定，`rotate_half()` 与 `cat([cos, cos])`、`cat([sin, sin])` 应保持一致。不能一边采用相邻两维配对，一边继续使用半维拆分的旋转函数。

建议的基础实现片段（未包含 YaRN）：

```python
freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2).float() / dim))
t = torch.arange(end, device=freqs.device).float()
angles = torch.outer(t, freqs)
cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
```

### 5.3 YaRN 风格的频率缩放

配置中 `inference_rope_scaling=True` 时，设计上会根据 `original_max_position_embeddings`、`factor`、`beta_fast` 与 `beta_slow` 对一部分频率进行插值或缩放，尝试延长模型使用的上下文长度。

直观理解：不同维度的旋转速度不同；延长上下文后，可以将不同频率区间采取不同程度的调整，而非对所有频率统一缩放。

**注意：**当前源码中的频率缩放只是 YaRN 风格的部分计算逻辑，不能仅凭存在 `rope_scaling` 配置就声称获得了可靠的长上下文能力；上下文扩展还涉及训练分布、缩放细节与效果验证。

## 6. GQA：分组查询注意力

### 6.1 为什么不对 Q、K、V 都使用 8 个 Heads？

标准 MHA（Multi-Head Attention）中，Q、K、V 通常各有 \(H_q\) 个 Heads。GQA 让若干 Query Heads 共享一组 Key/Value Heads，从而减少 K/V 投影量以及生成时的缓存占用。

当前配置：

```text
Q0 Q1 Q2 Q3  ──共享──> K0, V0
Q4 Q5 Q6 Q7  ──共享──> K1, V1

Hq = 8, Hkv = 2, n_rep = 8 / 2 = 4
```

可把 GQA 理解为 MHA 与 MQA（仅 1 组 KV Heads）之间的折中：相对 MHA 减少 KV 开销，同时保留多于一组的 K/V 表征。

### 6.2 投影与计算

给定 \(X\in\mathbb{R}^{B\times S\times D}\)：

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
\]

其中：

- \(W_Q\) 的输出宽度是 \(H_qd=512\)。
- \(W_K\)、\(W_V\) 的输出宽度各是 \(H_{kv}d=128\)。

应用 RoPE 后，对 K/V 进行重复映射：

```python
# [B, S, Hkv, d] -> [B, S, Hkv, n_rep, d] -> [B, S, Hq, d]
x = x[:, :, :, None, :]
x = x.expand(B, S, Hkv, n_rep, d)
x = x.reshape(B, S, Hkv * n_rep, d)
```

接着将 Q、K、V 组织为 `[B, Heads, Seq, HeadDim]`，计算：

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}+M\right)V
\]

\(M\) 是因果掩码（以及可选的 Padding Mask），禁止访问未来位置或无效位置。最后将多个 Heads 合并，通过 `o_proj` 输出到隐藏维度 \(D\)。

代码里的 `flash_attention` 并不等于一定运行某个特定的 FlashAttention 内核：它首先尝试使用 PyTorch 的 `scaled_dot_product_attention`（SDPA）；实际选用哪种内核受设备、数据类型、形状和 PyTorch 实现影响。

## 7. Causal Mask：只关注历史

自回归模型在训练第 \(t\) 个位置时，不能看到第 \(t+1\) 个及之后的 Token。对于没有历史缓存的 4 Token 序列，允许关注的位置如下（`1` 表示允许）：

```text
           Key 0  1  2  3
Query 0       1  0  0  0
Query 1       1  1  0  0
Query 2       1  1  1  0
Query 3       1  1  1  1
```

加法形式的 Mask 通常在不可见的位置加上 `-inf`，经过 Softmax 后权重变为 0。

当存在 KV Cache 时，Query 长度 \(S\) 与 Key 长度 \(T+S\) 可能不同。若 \(T\) 为历史长度，则当前局部 Query 索引 \(i\) 可以看到的 Key 索引满足：

\[
j\le T+i
\]

因此，缓存推理的掩码不能简单地始终构造为 `S×S` 并假设 Query 和 Key 起始位置一致。

## 8. KV Cache：自回归推理加速

### 8.1 没有缓存

逐 Token 生成时，若每生成一个新 Token 都重新处理整个上下文，就需要重复计算之前 Token 的 Key、Value 投影。

### 8.2 使用缓存

每一层保留已经计算好的 K、V：

```text
历史 K / V: [B, T, Hkv, d]
当前 K / V: [B, S, Hkv, d]
拼接后    : [B, T+S, Hkv, d]
```

Query 只针对当前的 \(S\) 个新 Token 计算；K/V 则包括历史和当前内容。

```mermaid
flowchart LR
    A[历史 K,V 缓存] --> C[按序列维度拼接]
    B[本次 Token 的 K,V] --> C
    C --> D[更新后的 K,V]
    D --> E[Attention 读取]
    D --> F[缓存供下次调用]
```

### 8.3 为什么每层都有自己的缓存？

每个 Transformer Block 的投影矩阵都不同，生成的 Key/Value 表征也不同。因此 `past_key_values` 是按层组织的集合：

```python
past_key_values = (
    (K_layer_0, V_layer_0),
    (K_layer_1, V_layer_1),
    # ...
    (K_layer_7, V_layer_7),
)
```

在 Model 层逐层遍历时，应解包为 `layer` 与**当前层**的 `past_key_value`，而不能把整个 `past_key_values` 传给单个 Block。

RoPE 也需要使用绝对位置偏移。若历史缓存长度为 \(T\)，本次输入长度为 \(S\)，使用的位置应该是 `[T, T+S)`，不是重新从 0 开始。

> KV Cache 通常用于自回归推理。训练时如果希望对整段输入计算梯度，不能简单地套用“缓存并重复利用历史张量”的推理假设。

## 9. SwiGLU：门控前馈网络

每个 Decoder Block 中，Attention 之后还有一层 FFN。当前项目采用 SwiGLU 风格的门控结构：

\[
\operatorname{FFN}(x)=W_{down}\left(\operatorname{SiLU}(xW_{gate})\odot(xW_{up})\right)
\]

其中 \(\odot\) 表示逐元素乘法，SiLU 是：

\[
\operatorname{SiLU}(z)=z\cdot\sigma(z)
\]

张量流向：

```text
x                       [B, S, 512]
├─ gate_proj → SiLU     [B, S, 1408]
└─ up_proj              [B, S, 1408]
          ↓ 逐元素乘法
       gated             [B, S, 1408]
          ↓ down_proj
       output            [B, S, 512]
```

对应实现：

```python
gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
output = self.dropout(self.down_proj(gated))
```

这里 `gate_proj` 与 `up_proj` 是**两条不同的线性分支**；不能把 `gate_proj(x)` 自乘当作 SwiGLU。

## 10. Transformer Block 与残差连接

当前模型采用 Pre-Norm 结构：

\[
H_1=H+\operatorname{Attention}(\operatorname{RMSNorm}(H))
\]

\[
H_2=H_1+\operatorname{FFN}(\operatorname{RMSNorm}(H_1))
\]

这解释了 Block 中两次残差相加的必要性：

```python
residual = hidden_states
attn_output, present_key_value = self.self_attn(
    self.input_layernorm(hidden_states), position_embeddings,
    past_key_value=past_key_value, use_cache=use_cache,
    attention_mask=attention_mask,
)
hidden_states = residual + attn_output

hidden_states = hidden_states + self.mlp(
    self.post_attention_layernorm(hidden_states)
)
return hidden_states, present_key_value
```

一个 Block 不会改变隐藏状态的最后一维，因而可以连续堆叠 `num_hidden_layers` 层。

## 11. 从 Token 到 Logits

Model 层与 `ForCausalLM` 层是两个不同的抽象层次。

**`MokioMindModel`：**

1. 接收 `input_ids`（Token ID）。
2. 通过 `Embedding` 形成 `[B,S,D]` 的隐藏状态。
3. 根据历史缓存长度取相应 RoPE 位置。
4. 依次执行多个 Transformer Block，并分别更新每层 KV Cache。
5. 用最终 RMSNorm 输出隐藏状态 `[B,S,D]`。

**`MokioMindForCausalLM`：**

1. 调用基础 Model。
2. 通过 `lm_head: Linear(D, V, bias=False)` 得到 logits `[B,S,V]`。
3. 在训练时可结合 labels 计算语言模型损失；在生成时只需要最新位置的 logits。

输出层权重可以与 Token Embedding 权重共享（Weight Tying）：

\[
W_{LM}=W_{embed}
\]

这样减少独立参数，并在输出空间与输入词向量之间建立一致的参数化。共享权重要求两者形状相容，此处均为 `[vocab_size, hidden_size]`。

> `logits` 是未经 Softmax 的分数，**不等于概率**。推理时可在选 Token 前施加温度、Top-k、Top-p 等策略；训练损失一般直接接受 logits。

## 12. 训练目标与生成过程

### 12.1 下一个 Token 预测

对序列 \(x_0,x_1,\ldots,x_{S-1}\)，自回归建模目标为：

\[
p(x_0,\ldots,x_{S-1})=\prod_{t=0}^{S-1}p(x_t\mid x_{<t})
\]

在已经输入的序列上，模型位置 \(t\) 的 logits 用来预测位置 \(t+1\) 的 Token。常见的训练方式是将预测和标签错位后计算交叉熵：

```python
# 示意：真实源码目前尚未实现此 loss
shift_logits = logits[:, :-1, :].contiguous()
shift_labels = input_ids[:, 1:].contiguous()
loss = F.cross_entropy(
    shift_logits.view(-1, shift_logits.size(-1)),
    shift_labels.reshape(-1),
)
```

如果有 Padding Token，还需要将对应目标位置设置为损失忽略值，例如 `-100`。

### 12.2 自回归生成

```text
输入 Prompt
    ↓
Model + LM Head 计算最后一个位置的 logits
    ↓
选择下一个 Token
    ↓
将新 Token 添加到输出
    ↓
携带各层 KV Cache 再执行一步
    ↓
遇到 EOS / 达到长度上限时停止
```

这里的生成循环是**设计说明**，不是对当前实现已经通过端到端验证的声明。

## 13. 参数量与缓存开销估算

以下估算基于默认配置、Dense 模式、无偏置线性层、共享 Embedding/LM Head 权重，暂不考虑额外实现细节：

### 13.1 参数量

| 部分 | 计算 | 参数量 |
| --- | --- | ---: |
| Token Embedding / 共享 LM Head | `6400 × 512` | 3,276,800 |
| 单层 QKV + O 投影 | `512×512 + 2×512×128 + 512×512` | 655,360 |
| 单层 SwiGLU FFN | `3 × 512 × 1408` | 2,162,688 |
| 单层两个 RMSNorm | `2 × 512` | 1,024 |
| 单层 Block 合计 | 上述三项之和 | 2,819,072 |
| 8 层 Block | `8 × 2,819,072` | 22,552,576 |
| 最终 RMSNorm | `512` | 512 |
| **模型总计（理论值）** | 共享输出权重 | **25,829,888（约 25.83M）** |

该数字是架构参数量估算，不代表已经成功实例化并验证权重数量。

### 13.2 KV Cache 内存

以 KV Cache 数据类型为 FP16/BF16（每元素 2 字节）时：

\[
\text{KV Cache Bytes}
=2\times L\times B\times T\times H_{kv}\times d\times \text{bytes_per_element}
\]

当 \(L=8,B=1,T=32768,H_{kv}=2,d=64\) 时，缓存约为 **128 MiB**。如果替换为 8 组 KV Heads 的同宽 MHA，理论值约为 **512 MiB**。

这说明 GQA 最直接的收益之一是降低长序列生成时的 KV Cache 内存开销，但实际推理峰值内存还包括模型权重、临时激活、计算工作区等。

## 14. 源码结构与当前进度

当前最新上传文件包含以下类或函数：

| 源码对象 | 设计职责 | 当前状态 |
| --- | --- | --- |
| `MokioMindConfig` | 模型超参数与 RoPE 配置 | 已定义；需要完善校验 |
| `RMSNorm` | 归一化 | 基本公式已修正 |
| `precompute_freqs_cis` | 生成 RoPE cos / sin 表 | **仍有实现错误** |
| `apply_rotary_pos_emb` | 对 Q/K 应用旋转 | **仍有索引错误** |
| `repeat_kv` | 扩展共享 K/V Heads | **仍有维度错误** |
| `Attention` | GQA、因果掩码、KV Cache | 主要结构存在；未通过完整验证 |
| `FeedForward` | SwiGLU | 公式与投影方向基本正确 |
| `MokioMindBlok` | Pre-Norm + Attention + FFN | **缺少返回语句** |
| `MikioMindModel` | Embedding、Block 堆叠、最终归一化 | **逐层缓存传参有误** |
| `MikioMindForCausalLM` | 词表投影、HF 输出结构 | **尚不可直接运行** |
| MoE | 专家路由、专家 FFN | 仅配置参数，尚未实现 |

以下问题已在当前源码中观察到，属于**代码现状**，不是模型原理本身的缺陷：

1. `from transformers import ... PreTrainedConfig` 可能导致导入失败；常用的配置基类为 `PretrainedConfig`，模型基类为 `PreTrainedModel`。
2. `precompute_freqs_cis()` 中 `torch.angle(end, ...)` 和 `torch.angle(dim//2, ...)` 应为构造位置索引的 `torch.arange(...)`；正弦表应拼接两次 `sin`。`end: int(32*1024)` 也不是设置默认值的正确写法。
3. `rotate_half()` 的当前索引有误；`repeat_kv()` 的插入维度位置及 `reshape` 输出维度有误。
4. `MokioMindBlok.forward()` 缺少 `return hidden_states, present_key_value`。
5. `MikioMindModel.forward()` 循环把单层缓存参数写成 `past_key_values=`，而 Block 接口名是 `past_key_value=`；此外循环内重用 `past_key_values` 变量名会覆盖整体缓存引用。
6. `MikioMindForCausalLM(PreTrainedModel, GeneratorExit)` 中 `GeneratorExit` 不应作为模型基类；`foward` 拼写应为 `forward`。
7. 当前复用 `self.OUT = CausalLMOutputWithPast()` 并赋值 `last_hidden_state` 的方式不符合常见的 CausalLM 输出数据契约，建议在每次 forward 中返回新的 `CausalLMOutputWithPast(logits=..., past_key_values=..., ...)`。
8. 对 Hugging Face Cache 对象的处理、Padding/因果 Mask 的结合、数值边界情况、`logits_to_keep` 切片与训练损失还需要完整核对。

## 15. 建议的验证顺序

模型开发应遵循“先数值正确，再功能完整，最后性能优化”的顺序。

1. **模块级**：检查 RMSNorm 对常量、零向量、随机张量的输出；验证 RoPE 输出形状、旋转范数不变性。
2. **GQA 维度**：断言 Q `[B,S,8,64]`、K/V `[B,S,2,64]`；`repeat_kv` 后的头数为 8。
3. **注意力结果**：关闭 Dropout，对比 SDPA 与手工 Attention 的数值结果；检查未来位置是否被遮挡。
4. **KV Cache 等价性**：比较一次性输入完整序列与“前缀 + 增量 Token”两种方式的最终 logits，允许小范围浮点误差。
5. **端到端**：验证 `Model.forward` 的隐藏状态输出、CausalLM logits 形状和梯度反向传播。
6. **训练**：确认 Shifted Cross-Entropy、labels 忽略位置、参数更新和 Loss 下降。
7. **优化**：在功能正确后，再测 CUDA SDPA、BF16、长上下文和缓存内存开销。

---

**学习主线：** Token → Embedding → RMSNorm → RoPE + GQA Attention → Residual → SwiGLU → Residual → Final RMSNorm → LM Head → Next Token。理解每一步的输入/输出形状与因果约束，比优先增加更多模型功能更重要。

## 致谢（Acknowledgements）

感谢 **[木乔_Mokio](https://space.bilibili.com/661890559)** 分享 MokioMind 的教学视频和开源代码，为理解 Transformer 基础模块、模型结构与实际实现提供了直接参考。特别感谢其在 RoPE / YaRN、GQA Attention、KV Cache 和模型搭建方面的讲解。

同时感谢 **[Wood-Q/MokioMind](https://github.com/Wood-Q/MokioMind)** 项目提供的学习素材，以及该项目注明参考的 **[jingyaogong/minimind](https://github.com/jingyaogong/minimind)** 开源工作。本仓库仅用于个人学习、原理梳理与代码实践；原始教学内容与上游代码的贡献归相应作者及贡献者所有。

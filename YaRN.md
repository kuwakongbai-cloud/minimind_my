## YaRN（Yet another RoPE extensioN method）

YaRN 是一种基于 RoPE 的上下文窗口扩展方法，
通过对不同频率的旋转角度采用不同的缩放策略，
使模型能够处理超出原始训练长度的序列。

### 1. 为什么需要 YaRN？

在 RoPE 中，第 $i$ 组二维向量的旋转频率为：

$$
\theta_i=10000^{-\frac{2i}{d}}
$$

位置 $m$ 对应的旋转角度为：

$$
\phi_{m,i}=m\theta_i
$$

假设原始上下文长度为 $L$，目标上下文长度为 $L'$，
定义扩展倍数：

$$
s=\frac{L'}{L}
$$

如果直接采用线性位置插值：

$$
m'= \frac{m}{s}
$$

等价于：

$$
\theta_i'=\frac{\theta_i}{s}
$$

但是，所有频率采用相同的缩放比例，
会降低高频分量对局部相对位置的区分能力。

### 2. YaRN 的分频处理机制

| 频率 | 处理方式 | 目的 |
| :--- | :--- | :--- |
| 高频 | 不缩放，保持原样 | 保留局部位置分辨率 |
| 中频 | 线性插值，平滑过渡 | 避免频率变化突兀 |
| 低频 | 线性缩放 | 扩展长距离位置表示 |

```mermaid
flowchart TD
    A["RoPE 原始旋转频率"] --> B["高频分量"]
    A --> C["中频分量"]
    A --> D["低频分量"]

    B --> E["保持原样"]
    C --> F["线性插值"]
    D --> G["线性缩放"]

    E --> H["保留局部位置分辨率"]
    F --> I["平滑过渡"]
    G --> J["扩展长距离表示"]

    H --> K["YaRN 旋转频率"]
    I --> K
    J --> K
```

### 3. 如何区分高频和低频？

第 $i$ 组向量的旋转周期为：

$$
\lambda_i=\frac{2\pi}{\theta_i}
$$

在原始上下文长度 $L$ 内的旋转圈数：

$$
r_i=\frac{L}{\lambda_i}
=\frac{L\theta_i}{2\pi}
$$

设置两个频率划分阈值：

$$
\alpha=1,\qquad\beta=32
$$

- $r_i\geq\beta$：高频
- $\alpha<r_i<\beta$：中频
- $r_i\leq\alpha$：低频

### 4. 线性过渡函数

定义 Ramp Function（斜坡函数）：

$$
\gamma(r_i)=\min\left(1,\max\left(0,
\frac{r_i-\alpha}{\beta-\alpha}
\right)\right)
$$

修正后的旋转频率为：

$$
\boxed{
\theta_i'=
(1-\gamma(r_i))\frac{\theta_i}{s}
+\gamma(r_i)\theta_i
}
$$

分别代入：

**高频：**

$$
\gamma=1
\Rightarrow
\theta_i'=\theta_i
$$

**中频：**

$$
0<\gamma<1
\Rightarrow
\frac{\theta_i}{s}<\theta_i'<\theta_i
$$

**低频：**

$$
\gamma=0
\Rightarrow
\theta_i'=\frac{\theta_i}{s}
$$

### 5. 数值示例

假设将上下文窗口从 4096 扩展到 32768：

$$
s=\frac{32768}{4096}=8
$$

不同频率的保留比例：

| 频率分量 | $\gamma$ | $\theta_i'/\theta_i$ |
| :--- | :---: | :---: |
| 高频 | 1.00 | 100% |
| 中高频 | 0.75 | 78.125% |
| 中频 | 0.50 | 56.250% |
| 中低频 | 0.25 | 34.375% |
| 低频 | 0.00 | 12.500% |

### 6. Attention Scaling（注意力缩放）

YaRN 不仅修改 RoPE 的旋转频率，
还通过温度系数调整 Attention 的分布。

原始 Attention：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$

引入温度系数 $t$：

$$
\operatorname{Attention}_{YaRN}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{t\sqrt{d_k}}
\right)V
$$

原论文给出的经验缩放系数为：

$$
\sqrt{\frac{1}{t}}
=1+0.1\ln(s)
$$

用于缓解上下文扩展后注意力分布过于分散的问题。

### 7. 总结

$$
\boxed{ \text{YaRN}=\text{NTK-by-parts} +\text{Attention Scaling}
}
$$

YaRN 的核心思想：

- 高频：保留短距离位置分辨率。
- 中频：在缩放与不缩放之间平滑过渡。
- 低频：扩大长距离位置表示范围。
- 注意力缩放：调整长上下文中的注意力分布。

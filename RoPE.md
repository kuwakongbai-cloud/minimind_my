## 向量旋转

设向量：

$$
q=[q_1,q_2],\quad k=[k_1,k_2]
$$

将 $q$ 旋转 $m\theta$：

$$
q_m=
\begin{bmatrix}
q_1\cos(m\theta)-q_2\sin(m\theta)\\
q_1\sin(m\theta)+q_2\cos(m\theta)
\end{bmatrix}
$$

将 $k$ 旋转 $n\theta$：

$$
k_n=
\begin{bmatrix}
k_1\cos(n\theta)-k_2\sin(n\theta)\\
k_1\sin(n\theta)+k_2\cos(n\theta)
\end{bmatrix}
$$

## 计算点积

$$
\begin{aligned}
q_m\cdot k_n
={}&(q_1\cos(m\theta)-q_2\sin(m\theta))
\\
&\cdot(k_1\cos(n\theta)-k_2\sin(n\theta))
\\
&+(q_1\sin(m\theta)+q_2\cos(m\theta))
\\
&\cdot(k_1\sin(n\theta)+k_2\cos(n\theta))
\end{aligned}
$$

## 展开并组合同类项

$$
\begin{aligned}
q_m\cdot k_n
={}&q_1k_1[
\cos(m\theta)\cos(n\theta)
+\sin(m\theta)\sin(n\theta)]
\\
&+q_2k_2[
\sin(m\theta)\sin(n\theta)
+\cos(m\theta)\cos(n\theta)]
\\
&+q_1k_2[
\sin(m\theta)\cos(n\theta)
-\cos(m\theta)\sin(n\theta)]
\\
&+q_2k_1[
\cos(m\theta)\sin(n\theta)
-\sin(m\theta)\cos(n\theta)]
\end{aligned}
$$

## 三角函数恒等式

$$
\cos(A-B)=\cos A\cos B+\sin A\sin B
$$

$$
\sin(A-B)=\sin A\cos B-\cos A\sin B
$$

## 代入并化简

$$
\begin{aligned}
q_m\cdot k_n
={}&q_1k_1\cos((m-n)\theta)
\\
&+q_2k_2\cos((m-n)\theta)
\\
&+q_1k_2\sin((m-n)\theta)
\\
&-q_2k_1\sin((m-n)\theta)
\end{aligned}
$$

最终得到：

$$
\boxed{
\begin{aligned}
q_m\cdot k_n
={}&(q_1k_1+q_2k_2)\cos((m-n)\theta)
\\
&+(q_1k_2-q_2k_1)\sin((m-n)\theta)
\end{aligned}
}
$$

## 而q与k是原始值，也就是说
## 位置信息只与 $cos((m-n)\theta)$ 与 $sin((m-n)\theta)$ 决定

# RoPE：用 `cat` 和 `sat` 理解“旋转、点积、相对位置信息”

设：

- `cat` 位于位置 $m$
- `sat` 位于位置 $n$

它们对应的向量分别为：

$$
q=[q_1,q_2],\quad k=[k_1,k_2]
$$

---

## 1. 整体流程图

```mermaid
flowchart LR
    A["Token 1: cat<br/>位置 m<br/>向量 q"] --> B["旋转 mθ<br/>得到 q_m"]
    C["Token 2: sat<br/>位置 n<br/>向量 k"] --> D["旋转 nθ<br/>得到 k_n"]
    B --> E["计算点积<br/>q_m · k_n"]
    D --> E
    E --> F["结果只依赖相对位置<br/>(m-n)θ"]

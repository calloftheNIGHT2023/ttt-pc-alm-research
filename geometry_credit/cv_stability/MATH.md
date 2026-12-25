# 从局部导数到百步外层梯度

## 1. 裁剪计数的含义

原日志的每个 grad 是一个训练批次 8 个任务、每任务 32 条链、每链 100 步之后，训练查询 NMSE 对全部 308 个外层标量的梯度二范数。旧阈值为 1。触发裁剪说明范数超过阈值，无法据此推出每个内步都不稳定，也无法证明撤销裁剪必然发散。原始日志中 Full 的 flat 和 pulse 范数中位数为 $3.26\times10^6$、59.55，Reset 为 0.174、0.208。需要区分前向状态发散、长程导数乘积与最终读出。

## 2. 固定训练参数时的精确状态微分

沿用同一求解器。每条链有状态 $(w,h,v)$，其中 v 是上一步残差加数值下限，第一步取支持均方加下限。令 $z=Kw,\ a=z-mh$，m 是历史开关，$r=\| |z|-y\|^2/n$，$\tau=cr+10^{-6}$，$\ell=(1+gr)^{-1}$，$s=S_\tau(a)$，$D=\partial_a S_\tau$ 为对角矩阵，$q=\partial_\tau S_\tau$ 为列向量。活动选择为原两个半轴极小点的 Gibbs 加权。$M=K^\top K+(p+\beta)I$。

$$
h^+=\ell(s-a),\qquad w^+=M^{-1}(K^\top(s+h^+)+p w),\qquad v^+=r+10^{-6}.
$$

在可微点处，给定状态扰动，

$$
\begin{aligned}
dr &= 2(|z|-y)^\top\operatorname{diag}(\operatorname{sign}z)K\,dw/n,\quad da=Kdw-m\,dh,\\
ds &= D\,da+cq\,dr,\quad d\ell=-g\ell^2dr,\\
dh^+ &= \ell(D-I)da + [\ell c q-g\ell^2(s-a)]dr,\\
dw^+ &= M^{-1}\{K^\top[(1+\ell)D-\ell I]da+p\,dw\\
 &\qquad+K^\top[(1+\ell)cq-g\ell^2(s-a)]dr-w^+d\beta\},\quad dv^+=dr .
\end{aligned}
$$

对于未饱和的调度，$d\beta=(\beta-\mu)[(d_t+f_t)dr/(r+10^{-6})-f_t\,dv/v]$，饱和区为零。这里 $d_t,f_t$ 是学习到的反馈系数。将这些式子组装为 $J_t=\partial x_{t+1}/\partial x_t$。若 $B_t=\partial_\theta x_{t+1}$ 是固定输入状态的直接参数偏导，则

$$
\nabla_\theta L=(\partial_\theta L)_{x_T}
+\sum_{t<T} B_t^\top J_{t+1}^\top\cdots J_{T-1}^\top\nabla_{x_T}L .
$$

最终支持权重导数包含 $1/r_{\min}$ 等因子。它决定末端伴随，是否随回传距离增长取决于状态乘积。沿一条给定轨迹比较不同的局部导数才能分开这些项。

## 3. 为什么同样的岭在 Full 中不能保证导数稳定

在 $|a_i|<2y_i$，

$$
D_i=\tfrac13+\frac{4y_i^2}{9\tau}\operatorname{sech}^2\!\left(\frac{2y_i a_i}{3\tau}\right).
$$

拟合一部分支持后，r 变小，而少量大幅度观测的中心仍可能接近零。此时 D 可很大。在同一状态下，旧 h 到新 h 的直接偏导为 $m\ell(I-D)$，局部模长超过 1 的充分必要条件在该内区是 $m=1$ 且 $D_i>1+1/\ell$。取 $a_i=0$ 可写作 $y_i^2/\tau>3/2+9/(4\ell)$。它是一个子块的条件，不足以判定整体迭代。

**可严格放大的方向。** 取 K 中两行完全相同，幅度相同、中心同为零。令 h 沿两行相反的单位差方向扰动，$dw=dv=0$。这个方向落入 $K^\top$ 零空间，$dr=d\beta=0$，两行导数相同，故 $dw^+=0$，$dh^+=\ell(1-D)dh$。取对应两行的键与 w 正交、其余行保持正交子空间，可让中心持续为零。此时即使任意调整标量岭，也没有直接阻尼该模态的通路。完全零空间模态本身也不会传到读出。近似零空间或随后 D 改变时，才可能将放大后的扰动送回 w。这一点必须实测。

**按几何区分模态。** 暂时固定 r 和 β 的反馈，设方向上 D 等于常数 d，K 的奇异值为 σ。在 $(dw,dh)$ 对应正交坐标上，记 $b=\sigma^2+p+\beta$，$A=(1+\ell)d-\ell$，则
$$
J_\sigma=\begin{pmatrix}
(p+\sigma^2 A)/b & -m\sigma A/b\\
\ell(d-1)\sigma & m\ell(1-d)
\end{pmatrix}.
$$
Full 的行列式为 $\ell(1-d)p/b$。其特征多项式在 1 处的值为 $[\sigma^2(1-d)+\beta(1-\ell(1-d))]/b$。故当 d 大于 1 且岭不足以补偿时，有实根大于 1。即使限制 h 子块，w 方向也可能扩张。Reset 的非零特征值为 $(p+\sigma^2 A)/b$，也可能大于 1。两种方法的轨迹分布和不同观测间的抵消均很重要，不能仅比较一个最大局部导数。

## 4. 可检验修复

对实际前向活动采用 $S^{(k)}_\tau(a)=\operatorname{sign}(a)\min(|S_\tau(a)|,k|a|)$，$k>1$。只在分支中心很模糊、反演却给出过大幅度时减小输出。内区 $S$ 在正半轴上单调且凹，从零出发，故未触及限制时 $D_i\le S(a_i)/a_i\le k$，触及时导数为 k。负半轴对称。外区 $u=(|a|+2y)^2/(6\tau)$，导数为 $[\sigma(u)+2u\sigma'(u)]/3\le(1+2/e)/3$，这里 σ 表示 sigmoid。因而几乎处处 $0\le D_i\le k$，且 $k\le2$ 时 $\|\partial_h h^+\|\le\ell$。边界使用实现选取的单侧导数。r 反馈和非正交耦合仍存在，此界不能推出全局收敛。

修复同时改变前向和真实梯度，无直通估计、无反向截断。若过强，弱初值可能难以脱离接近零的状态。先在训练侧测导数通路和这种偏差，再决定冻结哪一种干预。不能依赖测试曲线决定规则。

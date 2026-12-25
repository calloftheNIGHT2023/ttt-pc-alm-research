# 从基座几何到可用的局部信用

## 固定预测目标

冻结 ImageNet ResNet-50，取平均池化后的 2048 维特征。只在训练图像上拟合均值和前 64 个主轴。保留主谱的特征 x 由一个全局常数缩放，使训练协方差迹为 64。记其协方差为 $\Lambda$，白化坐标为 $x'=\Lambda^{-1/2}x$。每个任务的支持键 K 和查询键 Q 是不同真实图像的特征。固定从原图像特征定义的标量函数 f，观测带噪幅度，预测未见图像上的干净幅度。两坐标共享相同 f。若 $f=x^\top b$，则同一功能在白化坐标下的参数为 $\Lambda^{1/2}b$。两边信息相同。用同一数值的各向同性初始化时，原坐标的函数先验仍会不同，因此需要下文的等价性核验。直接把旧实验的高斯测量乘一个正交基不会改变键分布，不能按这种方式检验预训练表示的几何。

## 1. 有限步和反传

记 $G=K^\top K$，$\alpha=p+\mu+\gamma$，$p$ 为近端强度，$\mu$ 为基础岭，$\gamma$ 为动态项。联合修复后的 Full 更新为
$$
a=Kw-h,\quad s=\widetilde S(a),\quad h^+=\ell(s-a),\quad
w^+=(G+\alpha I)^{-1}\{K^\top(s+h^+)+(p+\gamma)w\}.
$$
Reset 每步先令 h=0。局部温度和上限由支持残差 r 决定。记 $D=\partial_a\widetilde S|_r$、$A=(1+\ell)D-\ell I$、$M=G+\alpha I$。冻结残差反馈的直接微分为
$$
J_0=\begin{pmatrix}M^{-1}(K^\top A K+(p+\gamma)I)&-M^{-1}K^\top A\\
\ell(D-I)K&\ell(I-D)\end{pmatrix}.
$$
完整导数还包括 $\partial_r\widetilde S$、$\ell'(r)$、动态系数及上一步残差路径，见[完整微分](../cv_stability/MATH.md)。动态近端的额外反馈是 $M^{-1}(w-w^+)d\gamma$，与零中心动态岭中的 $-M^{-1}w^+d\gamma$ 不同。任何只基于 $J_0$ 的局部结论都不足以证明 100 步梯度收缩。

令 K 的奇异值为 $\sigma_i$，$\lambda_i=\sigma_i^2$。将状态变化映回观测空间，目标向量的更新增益为
$$
H_\alpha=KM^{-1}K^\top,\qquad q_i=\lambda_i/(\lambda_i+\alpha).
$$
记忆保持系数为 $(p+\gamma)/(\lambda_i+\alpha)$。弱方向在有限步中主要保留旧记忆，强方向会更直接地吸收目标变化。若 D 在该模态上等于常数 d，直接子系统的行列式为 $\ell(1-d)(p+\gamma)/(\lambda_i+\alpha)$，在 1 处的特征多项式值为
$$
\frac{\lambda_i(1-d)+\mu[1-\ell(1-d)]}{\lambda_i+\alpha}.
$$
d>1 时，高能方向更易越过实根 1 的门槛。异质 D 下，给定放大位置集合 S，更直接的量是 $\|H_\alpha[:,S]\|_2$。高斜率落在低杠杆行时，最大局部导数会高估向其他观测传播的影响。另一方面 $M^{-1}K^\top$ 的最大增益是 $\max_i \sqrt{\lambda_i}/(\lambda_i+\alpha)$，在 $\lambda_i=\alpha$ 处达峰。因此谱变平也可能让更多活动扰动传到参数，不能据条件数单向预测梯度。

## 2. 可达信用与真正的查询收益

在相同状态及系数上，令 $\delta t=t_F-t_R$。由割线恒等式，$\delta t=[\ell I-(1+\ell)\bar D]h$。支持上的即时响应是 $H_\alpha\delta t$，查询线性响应为 $u=QM^{-1}K^\top\delta t$。若未来键协方差为 $\Sigma_Q$ 且与 G 共享右奇异方向 $v_i$，条件于支持与状态有
$$
\mathbb E_Q\|u\|^2/m=\sum_i (v_i^\top\Sigma_Q v_i)\frac{\lambda_i}{(\lambda_i+\alpha)^2}(U_i^\top\delta t)^2.
$$
这里 $U_i$ 为左奇异向量，m 为查询数。一般情形使用二次型 $\delta t^\top KM^{-1}\Sigma_Q M^{-1}K^\top\delta t$。无论能量多大，折叠读出、链加权和误差方向仍决定是否有效。对于真实最终预测，令 $\delta P=P_F-P_R$、$e_R=Y-P_R$，则
$$
\operatorname{NMSE}_R-\operatorname{NMSE}_F
=\frac{2\langle e_R,\delta P\rangle-\|\delta P\|^2}{m\max(\widehat{\rm Var}(Y),10^{-8})}.
$$
充分且必要的有限任务条件是修正方向与未消除误差的二倍内积大于修正代价。查询真值只用于事后计算，不能驱动推理。

## 3. 白化的可检验预测及反例

固定 $\operatorname{tr}G$ 和 $\alpha/\operatorname{tr}G$。由于 $f(\lambda)=\lambda/(\lambda+\alpha)$ 严格凹，均衡谱最大化 $\operatorname{tr}H_\alpha$，降低头部最大增益。对同一比例的谱，用 Jensen 的等号条件即可证明。样本白化只在训练总体上成立，单个任务不必改善。实际检验按每个任务的 $\alpha=\operatorname{tr}G/64$ 测有效自由度、头部增益和谱条件数，并测真实轨迹的梯度和最终预测。若信用修正集中在主方向，均衡化反而可能削弱其作用。稳定、信用收益和绝对预测风险是三个独立检验。

**坐标对照。** 对可逆 T，把 K,Q 换成 KT,QT，初值换成 $T^{-1}w_0$，每个岭或近端惩罚 $I$ 换成 $T^\top T$，保持原标量调度和原尺度，正规方程即为原方程左右乘 $T^\top,T$，归纳可知全部活动、状态预测和最终读出不变。故正式实验在各自坐标中用各向同性先验时，差异属于几何与适应器度量的耦合。初值采用配对数值，另做初始函数相同的冻结检验。不能把白化解释为增加标签或信息。

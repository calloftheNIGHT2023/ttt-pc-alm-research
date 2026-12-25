# 六条要求及 TTT × PC-ALM 的实现

先读[六条数学推导、已闭环证据与待补实验](REQUIREMENTS.zh-CN.md)。当前编号以报告 450 第 10 节为准。[机器复核](check_requirements.py)汇总[六条对应数据](requirements_checks.json)。下面先列出可迁移的观测、表示和读出对照，再给出 R2 的同岭证明。历史测距实验见页末。

[R1 和 R3 的方差与读出](observation_scale/RESULTS.md) · [R2 和 R4 的精确后验比较](posterior_credit/RESULTS.md) · [R5 和 R6 的真实属性对照](selection_geometry/RESULTS.md)

三组检验的推导、事前假设、代码、逐任务数据和配对区间分目录保存。可在各自目录运行 `python -B audit.py`。已保存结果时命令只读。方差与读出检查使用逐任务统计，原始预测和特征留在本机。后验检查重算快照选择与全部测试预测，属性检查从成对特征重放所有折与全量拟合。

### 附录 E 和交付文件的核对

|论文位置|证据目录|指标和对照|
|---|---|---|
|E.1，表 4|[observation_scale](observation_scale/RESULTS.md)|方差 MAE 与相对已知教师条件均值的超额风险。比较自由度校正、全行交叉和筛半交叉|
|E.2，表 5|[posterior_credit](posterior_credit/RESULTS.md)|相对精确后验预测的超额风险。在给定分支池中比较单支与后验混合，另报训练读出的单线程耗时|
|E.3，表 6|[selection_geometry](selection_geometry/RESULTS.md)|用支持观测均方归一的查询 MSE。比较支持均值、固定成员、四折选择、均分及凸组合|

从研究仓库根目录执行 `python -B geometry_credit/check_paper_sync.py "path/to/paper_claude"`。该项只读核对需 pypdf，本次使用 6.6.2。它检查表 1、4、5、6 中的 170 个数值，三组研究配套的 71 个文件，旧主表与图、PDF 的引用目标和页码。另需运行前述审计才能从逐任务数据重算分数。[本次构建记录](paper_sync.json)只对应当前 PDF 字节，重新编译时元数据时间戳可改变哈希。

## 任务与对照

- R1、R3 的噪声诊断与 R4 的候选池对照来自 q1、q2、q3，具体假设见[逐条核查](REQUIREMENTS.zh-CN.md)。
- R5 的词与分子留出对照用 [逐序列路由核查](audit_routes.py)，重建 GloVe 和 GINE 的 r19、r20 结果分别计分。
- R2、R6 在图像测量与冻结预训练基座上检查。以下保留原始训练和失败对照。

**预训练视觉基座。** [冻结 ResNet-50 的实验](cv_pretrained/RESULTS.md)与[几何推导](cv_pretrained/THEORY.md)覆盖真实图像键的幅度回归和 CIFAR-10 二元类别划分。原谱、白化下的 Full 均通过无裁剪稳定性门槛。幅度预测领先两种端到端动态岭，实际分类未超过零中心动态岭和线性头。白化扩大回归方法差距，但未确认提升 Full 的绝对精度。

**CV 外层训练稳定性。** [完整结果与配对区间](cv_stability/RESULTS.md)和[雅可比推导](cv_stability/MATH.md)记录了局部信用对软分支斜率的敏感性。限制低残差区的反演斜率，再将动态惩罚作用到记忆改变量，Full 在无梯度裁剪的 768 次更新中仅 10 次范数超过 1，原版为 754 次。新测量上 Full 的平均 NMSE 为 0.16916，同样修复的 Reset 为 0.25312。动态近端改变了正则中心，原始动态岭和只修反演的对照均单独保留。

**CV 端到端对照。** [同样 32 链下的实验](cv_e2e/RESULTS.md)在固定 PCA-64 的图像幅度回归上，让两边都学习 100 步动态岭、软反演与加权读出。两次训练的平均 NMSE 由清历史的 0.34475 降至完整信用的 0.17157。即使只在评分时允许对清历史模型的预测池做最优凸混合，平均误差仍更高。软反演帮助清历史模型更多，未支持正交互假设。详见[机制推导](cv_e2e/THEORY.md)和[可辨识的有限步例子](cv_e2e/IDENTIFIABLE.md)。

**CV 留出检验已完成。** [实验报告与标量正则可达条件](cv_matched/RESULTS.md) 和 [44 行明细](cv_matched/evidence/comparison.csv) 给出同表示、同起点、同求解次数的结果。128 条图像测量、32 链时，冻结软模型的 NMSE 为 0.1651，清除跨步历史为 0.4322，训练选出的动态岭为 0.3454。硬模型对动态岭的区间跨零，主检验通过 6/8 项。

**保留早期信用的查询读出。** [解析分离与反例](cv_retained/CLASS_BOUNDARY.md)和[ResNet-50 实验](cv_retained/RESULTS.md)区分了分数差与净纠错。联合训练后 Full 与直接动态岭均为 83.759%，配相同读出的闭式岭为 83.780%。Full 的信用增量不能由同温度固定核展开精确复现，但替换为近似后两次训练的净正确数只变 0 和 1。[复算入口](cv_retained/README.md)。

**有向局部信用。** [数学推导](cv_direction/GEOMETRY.md)给出同方向信息、同正则预算下标量动态岭的可达范围和严格分类例子。[ResNet-50 分类结果](cv_direction/RESULTS.md)中，原谱 Full 为 79.926%，端到端动态岭 79.965%，独立训练闭式头 79.898%。消去历史保留了全部分类决定。[实验与复核](cv_direction/README.md)包含配对区间与逐任务数据。

**DCT 多链集中与两个时点的概率混合。** [收缩条件](dct_mixture/THEORY.md)与[不重叠图像验证](dct_mixture/RESULTS.md)显示，同 Full 正则轨迹上第四步后共享各频率的局部修正，第 25 步集中比例从 71.90% 降至 58.18%。独立训练的共享修正和动态岭末步能量加权分别为 .65237 和 .65671 bit，混合第 4 步后为 .64977 和 .64210。单链优势未延续到最终读出。[复核入口](dct_mixture/README.md)。

**DCT 联合后验与选择性局部信用。** [数学推导](dct_joint/THEORY.md)和[实际标量反馈的分离](dct_joint/LOCAL.md)区分单步方向与最终收益。新留出图像上 Joint、Dynamic 两时点混合为 .67217、.67448 bit，直接融合工作后验后为 .65104、.64917 bit。同路径去掉非对角或全部历史均未见稳定最终差距。[实测结论](dct_joint/RESULTS.md) · [复核](dct_joint/README.md)。

**真实分支歧义与图像符号编码。** [双基证明](dct_sign/SOFT_PROOF.md)给出动态标量岭的不变区域。[真实图像测试](dct_sign/RESULTS.md)中，4,368 条低余量硬停滞链按预测翻转。端到端训练后，Full、32 起点闭式岭和 Dynamic 分别为 0.66794、0.70384、0.66416 bit/符号。固定同一正则轨迹，局部历史改善平均单链，能量加权后差距反转。[复核入口](dct_sign/README.md)。

**有限预算与真实二值去噪。** [数学推导](grid_budget/THEORY.md)与[两批图像验证](grid_budget/RESULTS.md)显示，四步、八链时，后验监督的 PC-ALM 相对动态岭在两批图上都降低约 11.8% 的工作后验均方差。真实像素训练下有小幅任务改善，但当步局部修正重新训练后接近，网格和积更强。[复核入口](grid_budget/README.md)。

**非网格新用户评分补全。** [四步分离条件](rating_credit/THEORY.md)和[动态岭的两种等价实现](rating_credit/EQUIVALENCE.md)确定何时能分清历史作用。MovieLens 100K 的 303 位留出用户上，四步 PC、当步修正、动态岭和连续偏好 ALS 的平均 MSE 为 .959416、.959491、.959566、.957603。固定路径移除历史后一次改善、一次近似持平。[实测分解](rating_credit/RESULTS.md) · [复核入口](rating_credit/README.md)。

## TTT 记忆中的局部信用

本文比较支持集幅度 $y_i>0$ 已知、符号未知的推理时适应。部署时只读 $K,y$ 和新查询键，查询答案只用于评分。外层可在独立训练任务上使用梯度。下面的代数检查完全不训练。

## 为什么固定岭系数仍有差异

写 $t_b=b\odot y$，$R_\alpha=(K^\top K+\alpha I)^{-1}K^\top$，$H_\alpha=KR_\alpha$。分支 $b$ 对样本 $i$ 的余量为 $m_i=b_i(H_\alpha t_b)_i/y_i$。普通重签名岭回归只需各余量严格为正即可停留在该分支。

对硬活动，令 $z=Kw$，$a=z-\lambda/\rho$，$b=\mathrm{sign}(a)$，零时选正。原始更新按顺序进行

$$
s=\frac{2t_b+\rho z-\lambda}{2+\rho},\qquad
\lambda^+=\frac{\lambda+\rho(s-z)}{1+\rho v},\qquad
w^+=(K^\top K+(\mu+p)I)^{-1}[K^\top(s+\lambda^+/\rho)+p w].
$$

固定点满足 $s-z=v\lambda$，$D\lambda=2(t_b-z)$，$\mu w=(v+1/\rho)K^\top\lambda$，其中 $D=1+(2+\rho)v$。消元得

$$
w=R_\alpha t_b,\quad
\alpha=\frac{\rho\mu D}{2(1+\rho v)},\quad
m_i\ge\eta_v=\frac{2}{(2+\rho)(1+\rho v)} .
$$

等号只允许正分支。代回原式同时给出充分性。匹配 $\alpha$ 后，候选解相同，哪些候选解可以停留仍依赖阈值。对 $K=XA^\top$，可逆 $A$ 在原坐标引入惩罚矩阵 $\alpha(A^\top A)^{-1}$。即使行空间和奇异值不变，旋转主轴也能使最小余量从 $1/4$ 变成 $3/4$，跨过 $1/2$。

## 每一步也匹配

取 $0<\rho\le2$，$v=(2-\rho)/\rho^2$，$p=0$，$\mu=\alpha$，$\gamma=\rho/(2+\rho)$，$h=\lambda/\rho$。因为 $1+\rho v=2/\rho$，所以 $s+h^+=t_b$。两种更新的回归算子完全相同。PC-ALM 等价于

$$
b=\mathrm{sign}(Kw-h),\qquad h^+=\gamma(h+t_b-Kw),\qquad w^+=R_\alpha t_b.
$$

从拟合态 $w_b$ 和零历史开始，若符号保持 $t$ 步，则 $h_t=c_t(t_b-Kw_b)$，$c_t=\gamma(1-\gamma^t)/(1-\gamma)$。阈值 $c_t/(1+c_t)$ 从零严格递增到 $\gamma$。因此 $0<\min_i m_i<\gamma$ 时，普通重签名永远停留，带历史的更新有限步内必改符号。符号改变本身没有保证查询改善。

## 软分支与实际部署

任意活动 $s$ 都可定义 $\tilde t=(s-\gamma a)/(1-\gamma)$。令 $\kappa=(1-\gamma)/(1+\rho v)$，则由原式逐步得到

$$h^+=\kappa(\tilde t-a),\quad s+h^+=\tilde t+(\kappa-\gamma)(\tilde t-a).$$

匹配族令 $\kappa=\gamma$。部署时 $\rho=1$，后一个系数为 $(1-v)/(3(1+v))$。当 $v<1$，回归目标沿 $a$ 到 $\tilde t$ 的方向外推，当 $v>1$ 则在二者之间。该恒等式允许逐步变化的泄漏与裁剪后的软活动，并不保证真实轨迹会跨过 $v=1$。去掉两处乘子会改变目标的缩放，因此冻结通路消融与同岭对照回答不同的问题。

## 严格查询风险比较

取 $K$ 的行 $(1,0),(0,-1),(1,1)$，$w^\star=(1,1)$，支持幅度 $(1,1,2)$，初值 $(1,-1/4)$，岭系数 $1/3$。共同第一步得到 $(27,-3)/20$。第二个样本拟合值为 $3/20$，历史为 $3\gamma/4$。故第二次求解恰在 $\gamma>1/5$ 时翻转该符号，得到 $(9,9)/10$。独立查询等概率取 $(1,-2),(2,1)$，绝对值预测的 MSE 从 $5/16$ 降至 $1/20$。

允许直接岭回归或普通重签名岭回归改选任意固定 $\beta\ge0$。令 $u=1/(1+\beta),c=2/(3+\beta)$。首次权重为 $(u+c,c-u)$，风险为 $5[(u-3/5)^2+(c-4/5)^2]\ge4/45$。当 $\beta\le1$ 时符号保持。当 $\beta>1$ 时第二步起风险为 $5\beta^2/(3+\beta)^2>5/16$。这个下界严格大于 $1/20$。

边界同样可复核。初值正确时两种求解打平。允许第一步 $\beta>1$、第二步 $\beta=0$ 或允许完整二次无正则插值，都能精确恢复。独立贡献的范围是固定回归算子下利用样本历史改变目标。无需声称实现 PC-ALM 是唯一途径。

## 复核入口

从研究仓库根目录运行。verify.py 可独立运行。路由和六条核查需要本地结果，collect.py 需要图像批次目录，build.py 需要现有论文附件。

```text
python geometry_credit/verify.py
python geometry_credit/audit_routes.py
python geometry_credit/collect.py "<local_chain_closure_20261009>"
python geometry_credit/check_requirements.py
python geometry_credit/build.py "<paper_claude>"
```

- verify.py 使用有理数直接比较两半轴活动代价，再解原始方程。覆盖 96 个固定点条件、50 个历史系数各 16 步、82 个固定惩罚值和反例。连续参数结论由推导给出。
- audit_routes.py 从留出分数给出成员选择计数区间。早期计数混合训练和测试。新运行分别计数，旧结果保持不变。
- collect.py 逐项校验源文件哈希并聚合 384 个批次。evidence.json 收录图像的全部三组均值和原配对区间，以及受限非线性对照。置信区间来自冻结分析，本脚本没有用批均值重新估计区间。
- check_requirements.py 读取 q1–q3 与词、分子和图像的存档。它按解析式重算幅度尺度和投影下界，读取逐任务分数，核对五项额外资料的哈希。DCT 使用每个种子与初值的汇总分数。
- build.py 默认在临时目录复核，核对原表 70 个数值、六条诊断、文件路径和 ZIP 完整性。另加 --install 才更新指定论文目录。历史实验保留。

## 证据边界

图像软求解器使用 ρ=1、自适应泄漏和近端项。冻结双通路实验复用旧任务，固定的是模型与读出规则，混合权重随轨迹重算。32 链在 128 条新测量下优于两种调整几何的二次头，计算开销也高得多。8 链对原生调整头的差异区间跨零。192 条测量下与 GD 的排序随种子变化。文本和图任务区分双成员选择与单独的 PC-ALM。没有把这些结果当作同岭硬分支定理的直接验证。

## 历史专题及负对照

以下为选择性记忆、压缩与测距任务的历史研究，保留实验条件、异常和反例。早期图解中的“现稿”指调整六条编号之前的版本。

**六条要求与信用保留。** [研究主线图解](uwb_uncertainty/PAPER_MAP.md)按报告 450 原本顺序对照现稿。新一轮 8 条完整轨迹、25,719 个未见查询中，风险尺度能区分曲率误差。两种子均支持在指定结构中选择性保留旧记忆，独立训练的本站慢均值替换仍然更准。[推导](uwb_uncertainty/THEORY.md) · [等步与等预算结果](uwb_uncertainty/RESULTS.md) · [复核](uwb_uncertainty/README.md)。

**支持观测与曲率补偿。** 两种子仅在末步清空历史，查询 MSE 都上升。补偿余项在低噪声局部例中由二阶降至三阶，但同八步下重训的当步补偿模型追平。4,614 个留出窗上，1.5 μs/窗预算内 Curve 为 21.29 / 21.48 cm，本站历史 Self 为 21.23 / 20.85 cm。[证明](uwb_curve/THEORY.md) · [任务结果](uwb_curve/RESULTS.md) · [误差分解](uwb_curve/POST.md) · [复算](uwb_curve/README.md)。

**跨站几何与额外历史。** 本轮重新划分本地日志，八条轨迹留出，所有对照端到端训练。1.5 μs/窗内 Carry 的 RMSE 为 21.53 / 21.01 cm，当步投影 Reset 为 21.28 / 21.13 cm。两组均超过原 Free、GN、LM，未证明新增历史有独立收益。55,960 个起点的五站一阶零空间均为二维，同时消去二阶曲率后为零维。[推导](uwb_carry/THEORY.md) · [结果](uwb_carry/RESULTS.md) · [曲率与可辨识性](uwb_carry/RANK.md) · [复核](uwb_carry/README.md)。

**逐站反馈的选择性保留。** 在四条与上一轮互斥的完整轨迹上，1 μs/窗内，逐站选择写入的查询 MSE 较原 Free 降低 12.37% / 11.07%。同权重下，错配和均分均使误差上升。单站残差或当步加权也能取得相近结果，尚不能把优势归给跨站内积或 PC 绑定。[推导](uwb_select/THEORY.md) · [对照与反事实](uwb_select/RESULTS.md) · [复核](uwb_select/README.md)。

**高阶误差与整轨迹留出。** 重新标定、从头训练，留出四条曾仅用于标定的完整轨迹。八步同权重下压缩降低扰动方差 2.6%–6.0%，高阶修正未显示一致收益。1 μs/窗内自由逐站反馈在四条轨迹上都更准，整体 RMSE 为 22.87 / 22.85 cm，压缩为 23.72 / 23.63 cm。[数学推导](uwb_orders/THEORY.md) · [实验与分解](uwb_orders/RESULTS.md) · [核验](uwb_orders/README.md)。

**压缩信用的时间与误差。** STAR-loc 标签 2 的 1,778 个窗口上，30 cm 目标下压缩版比自由逐站反馈和 GN 少用约 21%–24% 中位时间，未通过计时波动检验。1 μs/窗预算下对固定阻尼 LM 的误差改善得到两次训练支持，对自由反馈仍未确立优势。八步投影收益主要出现在支持弱而查询敏感的布局。[条件推导](uwb_frontier/THEORY.md) · [实测与交点](uwb_frontier/RESULTS.md) · [复核](uwb_frontier/README.md)。

**测距信用的几何压缩。** [有限步推导](uwb_budget/THEORY.md)给出只存位移并按站投影的等价一阶项。八条新轨迹上，四步 RMSE 从 27.48 变为 27.63 cm，八链跨步数学状态从 1,408 降至 704 字节。去掉投影再训练，两次 MSE 都更高。速度未达到 10% 加速门槛。[报告](uwb_budget/RESULTS.md) · [复核](uwb_budget/README.md)。

**真实超宽带测距中的跨步局部信用。** STAR-loc 四条留出轨迹上，固定五站支持、八链、四步，预测后三站距离的 RMSE 分别为逐站 PC 19.41 cm、汇总向量动态岭 22.02 cm、当步修正 24.50 cm。逐站向量动态岭可完全复现 PC。主要收益来自同侧窗口的大误差下降。固定阻尼 LM 为 19.29 cm。[推导](uwb_branch/THEORY.md) · [结果与边界](uwb_branch/RESULTS.md) · [复核](uwb_branch/README.md)。

# 固定预测的预算核算

以下是两个冻结队列都结束后的分析，不用于选择超参或模型。严格低温分离的假设在训练后不成立。为避免强行归因，以下直接核算每个训练模型在新图上的实际误差。令 $p_0$ 为同参数同 λ 清历史、保留当步读取的 ToLocal，p 为 PC，$\delta=p-p_0$，v 为工作后验或干净标签。则
$$
\mathcal E(p_0)-\mathcal E(p)=
2E[(v-p_0)\delta]-E[\delta^2].
$$
当 $\delta\ne0$，若 $E[(v-p_0)\delta]/E[\delta^2]>1/2$ 则历史降低均方误差。对真实像素负对数损失用 $s=\operatorname{logit}(p),s_0=\operatorname{logit}(p_0)$，同一裁剪界。减法可得精确恒等式
$$
L_v(p_0)-L_v(p)=E[(v-p_0)(s-s_0)]/\ln2-
E[\mathrm{KL}_2(\operatorname{Bern}(p_0)\Vert\operatorname{Bern}(p))] .
$$
同样可令 $p_0$ 为独立动态岭，比较沿预测偏差的改进和非负代价。只用固定 4 步及原 1、2、4、8、16 步曲线。工作后验取 P 模型，真实标签取 I 模型。实际命中率不能由超额后验风险保证。

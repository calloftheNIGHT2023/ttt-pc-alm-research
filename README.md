# What Does Test-Time Self-Iteration Require?
*Representation, Inference and Memory*

**[论文 PDF](paper_claude/main.pdf) · [下载匿名补充包](paper_claude/supplementary_code_anonymized.zip?raw=true) · [LaTeX 源码](paper_claude/main.tex) · [实验代码](geometry_credit/) · [论文构建说明](paper_claude/BUILD.md)**

**模型反复读同一批观测，什么时候能更准确地回答新问题？** 假设只知道 A 和 B 相差 2，B 和 C 相差 3。A 和 C 可能相差 1，也可能相差 5。如果两种解释等可能，预测 3 的平均平方误差为 4，选定任一解释则为 8。多做几次拟合也补不回缺失的方向。但当其他观测能排除错误解释时，保留上一步的残差就可能改变下一步的判断。

本文把这个问题分成[六条要求](geometry_credit/REQUIREMENTS.zh-CN.md)，用 **TTT × PC-ALM** 逐项检验。推理时只用支持观测更新任务记忆，未见查询的答案仅用于评分。论文、补充包和复现代码均在 `main`。

## 快速复核

在 Python 3.11–3.14 的独立环境中运行。以下命令只取复核所需目录，跳过大型历史档案。已有完整 `main` 工作区时，从安装依赖开始即可。

```bash
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/calloftheNIGHT2023/ttt-pc-alm-research.git
cd ttt-pc-alm-research
git sparse-checkout set paper_claude geometry_credit scripts work/lifted_credit results/lifted_credit
python -m pip install numpy==2.4.2 scipy==1.17.1 pypdf==6.6.2
python -B scripts/verify_paper.py
```

预期末行是 `PASS 8/8 | 21 pages | 170 table values | 714 ZIP entries`。

[复核脚本](scripts/verify_paper.py)在 CPU 上运行，不需要 GPU、PyTorch、原始图像或子模块。它核验同岭算例、逐序列选择、六条要求、附录 E 的三组实验和视觉对照，再对照论文表 1、4、5、6、PDF 内链及[发布哈希](geometry_credit/paper_sync.json)。请先核验仓库里的原始 PDF，重新编译可能改变时间戳和哈希。

只看数学机制可直接运行 `python -B geometry_credit/verify.py`，仅需 Python 标准库。相同岭正则的两步算例中，历史残差使查询 MSE 从 `5/16` 降至 `1/20`。可变岭日程也能解出这个例子。

## 从论文到实验

| 论文位置 | 检验的问题 | 实验结果与边界 |
| --- | --- | --- |
| [R1 观测一致性、R3 噪声估计](geometry_credit/observation_scale/RESULTS.md) · 表 4 | 噪声发生在取绝对值之前，如何估计方差并预测下一条观测？ | 192 条支持、噪声标准差 0.5 时，筛半交叉拟合优于自由度校正。72 条支持时，筛选反而增大方差估计误差。 |
| [R2 对偶松弛、R4 后验混合](geometry_credit/posterior_credit/RESULTS.md) · 表 5 | 改善来自搜索还是读出？ | 8 条支持下，固定同一批候选分支，去重后按后验加权使超额风险从 0.03162 降至 0.01911。自适应松弛对固定松弛和动态岭的联合优势未获支持。 |
| [R5 求解器选择、R6 表示](geometry_credit/selection_geometry/RESULTS.md) · 表 6 | 表示缩放会改变求解器选择吗？ | 在词、分子和图像三个属性任务中，校正两种度量后恢复全部 384 次选择。但三个任务上，支持均值的查询误差都低于选择器。 |

**任务边界**　在 [PCA-64 图像幅度预测](geometry_credit/cv_stability/RESULTS.md)中，固定 32 条链、100 步，各自重新训练后，保留历史使 NMSE 从 0.25312 降至 0.16916。在 [ResNet-50 的 CIFAR-10 五类对五类分类](geometry_credit/cv_pretrained/RESULTS.md)中，带截距的线性岭达到 75.79%，高于保留历史的 72.88%。[逐项证据与局限](paper_claude/claim-evidence-ledger.md)列出了每条结论的适用条件。

### 单独复核附录 E

下面三条命令依次用逐任务分数重算配对差、从训练快照重选验证最优解并重算精确后验风险、从配对特征重放折外选择和全量拟合。第一项使用归档的分数与读出互换记录，完整预测张量未随仓库发布。

```bash
python -B geometry_credit/observation_scale/audit.py
python -B geometry_credit/posterior_credit/audit.py
python -B geometry_credit/selection_geometry/audit.py
```

### 从头复现表 5 的训练与评分

这组高斯实验可在 CPU 上从头运行。沿用上面的环境并安装 PyTorch。下面只复制[冻结协议](geometry_credit/posterior_credit/PROTOCOL.md)和源码等非结果文件，在仓库旁新建 `ttt-e2-example`。若目录已存在，请换用新目录，避免混入旧结果。

```bash
python -m pip install torch==2.10.0
python -c "import shutil; shutil.copytree('geometry_credit/posterior_credit', '../ttt-e2-example', ignore=shutil.ignore_patterns('evidence', '__pycache__'))"
python -B ../ttt-e2-example/preflight.py
python -B ../ttt-e2-example/run.py
python -B ../ttt-e2-example/audit.py
```

预检脚本核对公式和梯度。训练脚本在两个固定种子、两种支持集大小上分别训练五个求解器，用验证集选择快照并封存测试预测。最后的审计脚本独立评分。将新目录中的 `evidence/audit.json` 与[论文归档](geometry_credit/posterior_credit/evidence/audit.json)的 `means` 和 `contrasts` 比较。硬件耗时和文件时间戳会变化。

## 更多材料

- [实验索引与推导](geometry_credit/README.md) · [原始任务代码](work/lifted_credit/) · [已归档结果](results/lifted_credit/) · [图表与指标定义](paper_claude/story-and-exhibits.md)
- 只下载补充包时，解压后进入 `supplementary_code/`，按[独立复核与重绘步骤](paper_claude/BUILD.md)运行。重新训练真实基座实验还需相应数据与模型权重。
- [历史阶段快照](https://github.com/calloftheNIGHT2023/ttt-pc-alm-research/blob/641af15889d49ee19d267fc5d5327e2c8e739fe6/README.md) · [上游代码及许可证](release/UPSTREAM.md)。需要全部历史目录时，在上述稀疏工作区执行 `git sparse-checkout disable`。

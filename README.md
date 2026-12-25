# 推理时自迭代需要什么样的基座和内循环

[论文 PDF](https://github.com/calloftheNIGHT2023/ttt-pc-alm-research/blob/c3ce7073703160829dd8d474a8b898a754bf3c8c/paper_claude/main.pdf) · [LaTeX](https://github.com/calloftheNIGHT2023/ttt-pc-alm-research/blob/c3ce7073703160829dd8d474a8b898a754bf3c8c/paper_claude/main.tex) · [补充包](https://github.com/calloftheNIGHT2023/ttt-pc-alm-research/blob/c3ce7073703160829dd8d474a8b898a754bf3c8c/paper_claude/supplementary_code_anonymized.zip) · [论文构建与核对说明](https://github.com/calloftheNIGHT2023/ttt-pc-alm-research/blob/c3ce7073703160829dd8d474a8b898a754bf3c8c/paper_claude/BUILD.md)

**核心问题**　给定同一批支持观测，模型什么时候能靠反复更新记忆，更准确地回答后续问题？本文从存在方向歧义的观测出发，研究观测一致性、对偶松弛、噪声估计、后验混合、区间选择与表示。六条按报告 450 第 10 节排序。TTT × PC-ALM 提供一个能逐步拆开的具体实现。

[六条推导、实验与缺口](geometry_credit/REQUIREMENTS.zh-CN.md) · [同岭证明与实验索引](geometry_credit/README.md) · [复核数值及来源哈希](geometry_credit/requirements_checks.json)

[R1 和 R3 的方差与读出](geometry_credit/observation_scale/RESULTS.md) · [R2 和 R4 的精确后验比较](geometry_credit/posterior_credit/RESULTS.md) · [R5 和 R6 的真实属性对照](geometry_credit/selection_geometry/RESULTS.md)

新增三组实验只支持有条件的结论。在 192 条支持、标准差 0.5 的折叠观测上，交叉拟合相对自由度校正改善噪声估计和后续预测。在 8 条支持的高斯任务上，固定自适应求解器找到的同一批分支时，去重加权使后验超额风险从 0.03162 降到 0.01911。三项真实属性上，校正坐标变换后 384 次求解器选择全部恢复。自适应松弛、跨域选择均未通过各自的强基线标准。

论文附录 E 的表 4、5、6 依次对应上述三组实验。[论文与补充包同步记录](geometry_credit/paper_sync.json)保存本次构建哈希。[核对脚本](geometry_credit/check_paper_sync.py)逐行比较实验记录、TeX 和导出的 PDF，并检查补充包内容与链接。

论文与实验代码分别位于 `paper-claude` 和 `lifted-credit-mainline` 分支。论文链接固定到配套提交 `c3ce707`。在本分支仓库根目录，使用下列命令核验同一版本，需额外安装 pypdf。

```powershell
git fetch origin paper-claude
git worktree add --detach ../ttt-paper-check c3ce7073703160829dd8d474a8b898a754bf3c8c
python -B geometry_credit/check_paper_sync.py ../ttt-paper-check/paper_claude
```

|证据层次|已复核的结果|结论范围|
|---|---|---|
|数学判据|同一岭算子下，两步例子的查询 MSE 从 5/16 到 1/20|历史可以改变方向。可变岭日程也可以解出该例|
|求解器机制|PCA-64 相同链步的跨步记忆 0.16916，当步修正 0.25312|两边独立训练，比较限于该控制器和幅度预测|
|NLP 与 Graph|分子属性 2d 时选择器 0.809，8d 时 GD-soft 0.613 优于选择器 0.617|四折和重拟合合计十次成员运行。各成员投影单独训练|
|预训练视觉基座|ResNet-50 受控幅度任务中历史受益，五对五分类时线性岭 75.79% 高于 Full 72.88%|同一表示上的任务变化|
|多解读出|DCT 符号任务上动态岭 0.64210 bit，跨链共享 0.64977 bit|冻结模型内干预的改善没有转化为独立重训练优势|

在含本地结果的工作区或解压补充材料后执行。第一项仅依赖标准库和脚本本身，其余检查需要对应实验记录，完整复核需 NumPy 与 SciPy。下列命令不会启动模型训练。

```text
python -B geometry_credit/verify.py
python -B geometry_credit/audit_routes.py
python -B geometry_credit/check_requirements.py
python -B geometry_credit/observation_scale/audit.py
python -B geometry_credit/posterior_credit/audit.py
python -B geometry_credit/selection_geometry/audit.py
```

本文所说的自迭代指作答前在支持集上反复更新任务记忆。梯度对照是相应的任务内更新，完整官方 TTT-MLP 与全网络适应仍在结论范围之外。下方保留原始时间线。

## 2026-09-23 历史快照

阶段性研究快照，2026-09-23。目标是在相同观察、先验和完整资源预算下，找到局部乘子相对强回归与同参数优化器的独立任务收益。

**目前已得到精确的机制见证；尚未确认新任务分布上的独立平均优势。** 这不是已完成的 LLM/VLM 方法，也不是官方 TTT 或 PC-ALM 的完整效果复现。

## 最重要的阶段结果

同一个四参数非线性模型、相同初始参数和活动、零初始化乘子：无乘子方法处于精确块不动点，真实参数目标的梯度因共享参数信用抵消而为零。累积乘子改变跨分支能量，能够离开该状态。

对固定原始状态和一个合法竞争点，

\[
u_t=t\eta r_0,\qquad E_t(z')-E_t(z_0)=\Delta-t\eta\kappa.
\]

若 \(\kappa>0\)，超过 \(\Delta/(\eta\kappa)\) 次累积后，旧点不能继续保持块最优。具体支持侧选定见证在第 7 轮发生真实参数分支改变，第 62 轮进入观察噪声带；独立查询的精确积分风险由 **0.1879342658 降至 0.1214341867，下降 35.38%**。

这是条件性存在见证，不代表所有 BP、回归或浅层头都无法解决任务。共同准备成本不能免费，也不能将该单例当作总体提升。

![精确停滞与乘子逃逸](results/multiplier_fixed_point/analysis/multiplier_fixed_point.png)

- [完整数学、控制与成功/失败边界：报告 246](outputs/ttt-pc-alm-research/246_multiplier_fixed_point_escape_results.md)
- [全部精确证书](results/multiplier_fixed_point/exact/certificates.json)、[独立核验](results/multiplier_fixed_point/audit/summary.json)、[精确风险积分](results/multiplier_fixed_point/witness/query_risk.json)

## 冷启动与强基线

后续候选使用支持侧分支试探与局部 ALM 续接，再通过共同几何/多解释读出预测。候选内部不使用全局 BP 或 BP 信用初始化；部分强对照和外层元训练使用 BP，明确分列。

在重复使用的 64 个开发任务上，候选查询 MSE 为 0.0501401。对增强预算后的 PC、强 Adam 等控制，**查询误差差异尚未获得确认**。全部控制及费用保留，不能从更有利的条件风险指标替代查询结论。

![强预算开发比较](results/probe_credit_budget/figures/286_probe_credit_budget_development.png)

- [报告 286](outputs/ttt-pc-alm-research/286_probe_credit_budget_results.md)：77 种方法、完整描述性比较与边界。
- [全部方法表](results/probe_credit_budget/figures/all_methods.md)、[资源表](results/probe_credit_resources/figures/resource_table.md)：包含计算、求解器状态和额外费用。
- [冻结确认协议 287](outputs/ttt-pc-alm-research/287_probe_credit_confirmation_protocol.md)：8192 个新任务 × 27 方法；先封存全部 221184 份预测，再审计和开放查询答案。

确认预测在首次上传时仍在本地运行。本快照不包含在途新任务预测，不提供其质量结论。后续审计/统计脚本已准备但尚未通过数值前检，不能把“代码存在”当作验证完成。

## 仓库内容与复核

|位置|内容|
|---|---|
|`work/experiments/`|研究源码及历史实验脚本；包括明确标记的未验证后续脚本|
|`outputs/ttt-pc-alm-research/`|按编号保留的机制推导、实验协议和阶段报告|
|`results/multiplier_fixed_point/`|246 阶段全部原始数据、证书、轨迹与图文|
|其他已跟踪 `results/`|选定汇总、协议和图表；不是所有历史原始档案|
|`release/`|发布范围、环境记录、SHA-256 文件清单|
|`work/third_party/`|两个官方仓库的固定提交子模块，保留上游许可证|

```bash
git clone --recurse-submodules https://github.com/calloftheNIGHT2023/ttt-pc-alm-research.git
cd ttt-pc-alm-research
python scripts/snapshot.py verify
```

上面的检查只验证快照字节、Python 语法和冻结源哈希，不运行研究算法、不等于数值重现。具体说明见 [复核指南](release/REPRODUCIBILITY.md) 和 [发布范围](release/SCOPE.md)。历史报告指向未打包档案的链接可能不完整；不要在已有封存输出上直接重跑带写入的原实验脚本。

## 来源与定位

原始工作：[TTT 论文](https://arxiv.org/abs/2407.04620)、[PC-ALM 论文](https://arxiv.org/abs/2605.31022)、[R2-D2](https://www.robots.ox.ac.uk/~vgg/publications/2019/bertinetto19/bertinetto19.pdf)、[Test-time regression](https://www.jmlr.org/papers/v27/25-0903.html)。官方代码提交与许可证见 [来源记录](release/UPSTREAM.md)。

本仓库不把“无 backward”“开放更多参数”或“信用等于 BP”作为贡献。研究正在检验：未满足的层间约束如何产生可用的跨分支动力学，以及这能否转化为强基线之外的查询风险收益。

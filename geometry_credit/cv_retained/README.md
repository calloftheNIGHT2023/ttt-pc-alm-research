# 保存局部信用与查询条件读取

[结果与结论](RESULTS.md) · [数学推导](THEORY.md) · [条件分类分离](CLASS_BOUNDARY.md) · [查询对数比](ODDS.md) · [联合训练](JOINT.md)

## 轻量复核

在本目录运行下列命令。依赖 Python、NumPy 和 SciPy。保持仓库中的相对路径和文件内容，哈希按原始字节检查。第一行检查解析例子，第二行复核证据包。无需训练模型或读图像。

~~~powershell
python -B boundary.py
python -B bundle_ret.py
~~~

| 阶段 | 方案 | 核验 | 数据 |
|---|---|---|---|
| 早期快照 | [主协议](PROTOCOL.md) | [独立复算](evidence/side/audit/summary.json) | [任务](evidence/side/audit/tasks.csv) · [分离](evidence/side/audit/certificate.csv) |
| 同号核系数 | [检验定义](SIGN_TEST.md) | [逐任务构造汇总](evidence/side/sign/summary.json) | [A](evidence/side/sign/Full_1218501.csv) · [B](evidence/side/sign/Full_1218502.csv) |
| 冻结适应器 | [第二轮方案](ODDS.md) | [评分](evidence/odds/audit/summary.json) | [任务](evidence/odds/audit/tasks.csv) |
| 联合训练 | [核对方案](JOINT.md) | [评分](evidence/joint/audit/summary.json) | [任务](evidence/joint/audit/tasks.csv) |
| 固定核投影 | [诊断说明](REAL_PROBE.md) | [冻结版](evidence/odds/image_audit/summary.json) · [联合版](evidence/joint/image_audit/summary.json) | [联合版证书](evidence/joint/images_rank/cert.csv) |

轻量包有 258 个索引文件，含配置、训练日志、选择、诊断和逐任务指标。大矩阵和模型原件保存在本地 results。核对包括验证赢家、训练输入、配对区间、SHA-256、每个训练流头部批次的数值核验记录。两次训练共享任务，统计时不能合并为两倍独立样本。全量脚本另用 NumPy 对主训练和联合训练每个测试流首任务从头重放所有链，评分前独立检查第二轮读出。

## 全量复现

使用[上一轮的特征提取](../cv_pretrained/README.md)与本仓库的 cv_direction、cv_matched、cv_e2e、cv_stability 代码。依赖 CPU PyTorch、psutil、NumPy、SciPy。已有 features 与 test_features 须置于 results/cv_pretrained_20261218_fp32。正式输出目录为 results 下的 cv_retained_20261218_rays、cv_retained_20261218_odds 和 cv_retained_20261218_joint。重放需使用全新路径并先设定下列三个变量。每行成功后再执行下一行，测试、评分与各对照各写一次。主阶段最多 6 个单线程 CPU 进程，队列会检查可用内存。

~~~powershell
$env:RETAINED_ROOT = Join-Path (Get-Location).Path '..\..\results\side_replay'
$env:ODDS_ROOT = Join-Path (Get-Location).Path '..\..\results\odds_replay'
$env:JOINT_ROOT = Join-Path (Get-Location).Path '..\..\results\joint_replay'
python -B fit_ret.py
python -B -u queue_ret.py
python -B -u phases.py dev
python -B eval_ret.py lock
python -B eval_ret.py data
python -B -u phases.py test
python -B audit_ret.py
python -B sign_ret.py
python -B -u odds_queue.py
python -B odds_score.py
python -B real_probe.py probe
python -B real_probe.py score
python -B -u joint_queue.py
python -B joint_score.py
python -B joint_probe.py probe
python -B joint_probe.py score
~~~

## 异常和范围

1. 初次预检的直接解对照把单位阵默认建立为 FP32，导致与双精度参考相差约 1.06e−8。改为显式 FP64，未改训练算法。初次目录 results/cv_retained_20261218/preflight 保留。
2. 第二次构造例子只检查原支持点，发现局部系数不在目标空间中，但分数可以匹配。保留 results/cv_retained_20261218_fp64/preflight，在新目录对完全相同的支持加径向探针。正式预检同时要求前一个反例和后一个分离成立。正式梯度中心差分最大偏差低于 9e−11。
3. 第一次真实图投影把全一列与行归一化核同时放入矩阵，因列相关停止。原目录 cv_retained_20261218_odds/images 保留。改用完全等价的删常数列表达，在 images_rank 完成满列秩复算。
4. 主试验在验证前冻结。第二轮是第一轮后提出的新读取实验。联合训练为相同任务上的事后范围核对，未修改第二轮预测、加入新种子或采用测试选模。真实图投影及解析分类构造是诊断。它们不参与原始训练和验证。

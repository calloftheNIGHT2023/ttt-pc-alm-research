# 冻结 ResNet-50 上的上下文适应

[结果与适用边界](RESULTS.md) · [数学推导](THEORY.md) · [冻结主协议](PROTOCOL.md) · [自然类别补充协议](SEMANTIC.md) · [训练侧重放](PROBE.md) · [读出](READOUT.md) · [事后交叉干预](CROSS.md) · [事后尾部统计](TAIL.md)

## 轻量核验

公开副本的 `evidence/readout/freeze.json` 用相对目录 `audit` 和 `semantic/audit` 标记输入。原始记录保存在本机。两份输入的 SHA-256、实验配置和读出结果未变，公开副本的清单与索引按导出字节同步更新。

在本目录执行下列命令，只需本地 Python、NumPy、SciPy。核对证据文件、训练输入哈希、验证选择、梯度统计、逐任务分数及配对差。不会重新训练。

~~~powershell
python -B bundle.py
~~~

- [提取配置及哈希](evidence/features/freeze.json) · [主模型选择](evidence/validation/lock.json) · [类别模型选择](evidence/semantic/validation/lock.json)
- [幅度和直接迁移](evidence/audit/summary.json) · [逐任务评分](evidence/audit/tasks.csv) · [类别模型](evidence/semantic/audit/summary.json) · [逐任务准确率](evidence/semantic/audit/tasks.csv)
- [训练侧重放](evidence/probe/replay.json) · [读出检查](evidence/readout/summary.json) · [交叉干预](evidence/cross_audit/summary.json) · [异常任务](evidence/tail/summary.json)

## 全量重放

实验实际目录为 results/cv_pretrained_20261218_fp32。另有 results/cv_pretrained_20261218/features/freeze.json 记录初次未通过 GPU 精度门槛的配置，未生成训练特征。训练与测试图像来自本机 CIFAR-10 Arrow 文件，原始权重为 torchvision 官方 [ResNet-50 V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) 文件。本地路径见 base.py 的 CK 和 DATA。项目依赖相邻 cv_stability、cv_e2e 和 cv_matched。Python 3.14.2、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128，另需 Pillow、pyarrow、psutil、NumPy、SciPy。

以下命令在本目录执行，使用尚不存在的输出路径。每阶段成功后再执行下一行。图像提取使用一条本地 GPU 队列，须核对其他任务占用。所有内循环训练均走 CPU。真实类别方案在主训练期间单独冻结，两个任务均先选模再提取测试图像。不要把已有生成结果目录设为重放目录。

~~~powershell
$env:PC_VISION_ROOT = Join-Path (Get-Location) '..\..\results\cv_pretrained_fresh'
python -B features.py train cuda
python -B fit_vision.py
python -B queue_local.py train
python -B semantic.py check
python -B semantic.py batch run
python -B queue_local.py validate
python -B vision_eval.py lock
python -B semantic.py batch dev
python -B semantic.py lock
python -B probe.py
python -B features.py test cuda
python -B queue_local.py predict
python -B semantic.py batch predict
python -B audit_vision.py
python -B audit_semantic.py
python -B readout.py
python -B cross.py batch
python -B audit_cross.py
python -B tail.py
~~~

probe.py 的 seq 按内步存平均残差、活动斜率峰值、投影比例、历史直接子块模长大于一的比例、峰值、w 与 h 伴随范数。audit/summary 的 geometry 列顺序为条件数、有效自由度、最大增益、最小和最大特征值。cross_audit 的 history_anchor 代表采用动态近端时开启历史的准确率变化，center_nohist 表示关闭历史时改成动态近端的变化。每个模型标识的末尾是训练流 1218301 或 1218302。

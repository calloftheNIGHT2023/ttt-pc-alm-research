# 有限计算预算下的二值图像恢复

[报告](RESULTS.md) · [数学推导](THEORY.md) · [主协议](PROTOCOL.md) · [单次复核](CONFIRM.md) · [事后分解](ACCOUNT.md)

## 快速核对

在本目录运行 python -B verify.py。依赖 NumPy、SciPy 和上一级 dct_sign/blocks.py。核验字节哈希、原始批次一致性、锁定时序、训练日志、逐图分数和两个独立留出集全套配对区间。

| 内容 | 数据 |
|---|---|
| 合成例子、梯度和直接求解 | [预检记录](evidence/pre/checks.json) |
| 512 图各预算 | [曲线及耗时](evidence/audit/metrics.csv) · [配对区间](evidence/audit/pairs.csv) · [逐图](evidence/audit/rows.npz) |
| 独立复核 1,024 图 | [结果及区间](evidence/confirm/audit/summary.json) · [逐图](evidence/confirm/audit/rows.npz) · [延迟与重放](evidence/confirm/pred/info.json) |
| 信用与代价 | [四步分解及原始曲线](evidence/account/credit.csv) |

主实验逐图数组为 5×512×4，复核为 1024×4。末维依次为后验均方差、真实 bit、像素错误率与 Brier。复核 pairs 末尾 /0 表示后验误差，/1 表示真实 bit。ToLocal 和 ToReset 由同一 PC 参数重放原生 λ，用于估计跨步贡献，不能独立部署。网络名 LearnedBP 对应和积消息传递。

## 原始重放

本机原始文件位于仓库 results/grid_budget_20261219。需要既有 dct_sign/blocks.py 中配置及校验的 CIFAR-10 Arrow 缓存，以及前三批 DCT 运行的 queries/input.npz 图像索引。单线程 CPU、Python 3.14.2、PyTorch 2.10.0、SciPy 1.17.1、NumPy 2.4.2、PyArrow 23.0.1 和 Pillow 12.0.0。

~~~powershell
$env:GRID_DIR = Join-Path (Get-Location).Path '..\..\results\grid_budget_replay'
function Invoke-GridStage {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) { throw 'Grid stage failed' }
}
Invoke-GridStage check.py
Invoke-GridStage grid.py
foreach ($a in 'PC','Dynamic','Reset','Closed','MultiClosed') {
    Invoke-GridStage train.py $a
}
Invoke-GridStage evaluate.py
Invoke-GridStage reference.py
Invoke-GridStage score.py
Invoke-GridStage confirm.py
Invoke-GridStage account.py
~~~

训练 FP32。原 512 图推理时观测和拉普拉斯基为 FP64、标量参数为 FP32，独立求解器首图误差 ≤2.85e−8。复核全程 FP64 推理，最大差 ≤2.45e−15。精确参考另沿正交方向对全部图重算，差小于 9e−15。首次理论例子在固定 T 和 λ 的限定族证明错误区间不变。它没有给出对任意读取与任意初值的下界。完整原始重放后，仅在没有 evidence 的副本中运行 python -B verify.py collect 收集独立核对包。

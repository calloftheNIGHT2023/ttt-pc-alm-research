# DCT 符号预测与局部信用

[结果和证据边界](RESULTS.md) · [硬分支推导](THEORY.md) · [软分支证明](SOFT_PROOF.md) · [读出分解](POOLING.md)

## 快速复核

在本目录执行。第一条用 mpmath 区间验证数学例子。第二条用 NumPy 和 SciPy 检查 117 个文件、训练批次一致性、已保存验证分数的选择、主测试每图汇总、配对码长区间、14 份编码流、补充诊断和哈希。保持文件原始换行。轻量包不重训或重算原图特征，隐藏位真值仅用于复核编码。

~~~powershell
python -B interval_proof.py
python -B bundle.py
~~~

| 检验 | 设计 | 证据 |
|---|---|---|
| 输入和梯度 | [主协议](PROTOCOL.md) | [双基、直接解和有限差分](evidence/preflight/checks.json) |
| 模型选择 | [训练代码](fit_dct.py) | [验证分数与锁定记录](evidence/lock/selection.json) |
| 符号码长 | [评分方案](SCORE.md) | [汇总](evidence/audit/summary.json) · [每图明细](evidence/audit/tasks.csv) |
| 硬判号 | [单独干预](MECHANISM.md) | [停滞链和纠错](evidence/hard_audit/summary.json) |
| 软化 | [后续交叉干预](SOFT_BRIDGE.md) | [两种反演和历史开关](evidence/bridge_audit/summary.json) |
| 多链读出 | [码长恒等式](POOLING.md) | [分解结果](evidence/pool_audit/summary.json) |
| 相同外层初值 | [固定步数](MATCHED.md) | [四组对照](evidence/matched_audit/summary.json) |

## 从本地原图重放

原始运行保存在仓库 results/dct_sign_20261218。用新的空路径重放，不覆盖原件。环境为 Python 3.14.2、PyTorch 2.10.0、NumPy 2.4.2、SciPy 1.17.1、Pillow 12.0.0、PyArrow 23.0.1、psutil 7.2.2、mpmath 1.3.0。数据位置与 SHA-256 在 [blocks.py](blocks.py)，需要该版 CIFAR-10 Arrow 本地缓存。全程 CPU，最多三个单线程实验进程。以下 PowerShell 在任一步失败时停止。

~~~powershell
$env:DCT_ROOT = Join-Path (Get-Location).Path '..\..\results\dct_sign_replay'
function Invoke-DctStage {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) { throw 'DCT stage failed' }
}
Invoke-DctStage blocks.py train
Invoke-DctStage preflight.py
Invoke-DctStage run_dct.py train
Invoke-DctStage run_dct.py dev
Invoke-DctStage eval_dct.py lock
Invoke-DctStage blocks.py test
Invoke-DctStage run_dct.py test
Invoke-DctStage audit_run.py
foreach ($file in 'mechanism.py','bridge.py','pooling.py','matched.py') {
    Invoke-DctStage $file predict
    Invoke-DctStage $file score
}
~~~

审计器最初缺少 math 导入，首次执行在核对梯度时退出。为保留锁定源码，入口 [audit_run.py](audit_run.py) 只补该导入。未重新选模、训练或变更预测。完整审计在每个测试流首图用独立 NumPy 直接求解和 SciPy 逆变换重放各方法，最大概率差约 1.51e−14。全体测试图按保存概率重算。硬对照、锁定路径、码长分解和第 96 步各自分开预测与记分。原始运行的时间开销与时间戳不要求逐字节重现。证据包收集命令只可在无 evidence 目录的新副本运行，使用 python -B bundle.py collect。

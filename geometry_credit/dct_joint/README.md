# DCT 符号预测与联合后验

[推导](THEORY.md) · [实际动态岭响应的补充证明](LOCAL.md) · [预定计划](PROTOCOL.md) · [结果](RESULTS.md)

## 轻量复核

在本目录使用 Python、NumPy、SciPy 运行以下命令。需要保留同级 dct_sign 和 dct_mixture 的原生源文件、字节及相对路径，不需要图像和 PyTorch。

~~~powershell
python -B local_check.py
python -B verify.py
~~~

第一条重放非对角响应的双基例子。第二条校验哈希、训练批次和初值、选模、评分记录、编码流、独立配对区间。全部指标按图存于 [逐图统计](evidence/audit/rows.npz)，列顺序见 [评分清单](evidence/audit/summary.json) 的 fields。可直接读取 [各方法结果](evidence/audit/metrics.csv)、[各初始化结果](evidence/audit/initializations.csv)、[成对区间](evidence/audit/intervals.csv)、[验证选模和实际码流](evidence/audit/selected.csv)。标签只用于训练外层、验证选择及独立计分。

## 原始重放

代码依赖相邻项目的 blocks.py、solver_dct.py、common.py、model.py 和 audit_dct.py，及原始 dct_sign_20261218 的训练数据缓存、训练清单和两轮原 queries 的图片编号。检查本地 Arrow 的 SHA-256，需保留原 CACHE 路径。原运行结果在仓库 results/dct_joint_20261218_r1。最初检查报告中二维例子的变量被九维矩阵重名覆盖，导致写报告时退出，旧目录 results/dct_joint_20261218/pre 保留冻结记录，未训练。修复只提前保存例子的二维解。

环境沿用前轮 Python 3.14.2、PyTorch 2.10.0、NumPy 2.4.2、SciPy 1.17.1、PyArrow 23.0.1、Pillow 12.0.0、psutil 7.2.2。本机 CPU，至多两个单线程进程。使用未占用的输出目录。

~~~powershell
$env:JOINT_DIR = Join-Path (Get-Location).Path '..\..\results\dct_joint_replay'
function Invoke-JointStage {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) { throw 'DCT joint stage failed' }
}
Invoke-JointStage checks.py
Invoke-JointStage batch.py train
Invoke-JointStage evaluate.py lock
Invoke-JointStage evaluate.py query
Invoke-JointStage batch.py test
Invoke-JointStage audit.py
Invoke-JointStage score.py
Invoke-JointStage account.py
~~~

轻量包只可在没有 evidence 的新副本中用 python -B verify.py collect 收集。测试数据封存后，所有模型的概率先生成，audit.py 比对每个流的首图和独立实现，score.py 才使用真实符号计算指标。JointToFull、JointToDiag、JointToReset 是固定同一逐链岭路径的因果干预，不能按最低测试损失选择模型。Posterior 只有单后验预测，表中仅 n、bits、err、mse、post 生效。Closed 的链由一个精确解构成，MultiClosed 使用同一组 32 个随机起点。

# DCT 符号预测的多链收缩实验

[理论推导](THEORY.md) · [冻结方案](PROTOCOL.md) · [实现](model.py) · [完整结果](RESULTS.md)

## 原始运行

程序依赖同级 dct_sign 目录的原生代码和上轮 results/dct_sign_20261218 原件，校验锁定源码、图像缓存、批次和已训练检查点。新运行默认写到 results/dct_mixture_20261218。替换运行路径须指定新的 MIX_ROOT。使用 CPU、Python 3.14.2、PyTorch 2.10.0、NumPy 2.4.2、SciPy 1.17.1、PyArrow 23.0.1、Pillow 12.0.0 和 psutil 7.2.2。不要重用现存输出目录。

~~~powershell
$env:MIX_ROOT = Join-Path (Get-Location).Path '..\..\results\dct_mixture_replay'
function Invoke-MixtureStage {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) { throw 'DCT mixture stage failed' }
}
Invoke-MixtureStage prepare.py
Invoke-MixtureStage dispatch.py fit
Invoke-MixtureStage infer.py dev
Invoke-MixtureStage infer.py query
Invoke-MixtureStage serial.py
Invoke-MixtureStage replay.py
Invoke-MixtureStage metrics.py
Invoke-MixtureStage summarize.py
~~~

原始训练最多三个单线程 CPU 进程。初次调用 dispatch.py test 时可用内存低于调度器门槛，未启动任何测试进程。随后 serial.py 一次一个进程，调用已锁定的 infer.py，完成全部七种主方法。因剩余内存不足，队列在首个 Old 模型前等待四分钟后退出。三个 Old 模型改以 python -B lean.py test 运行。在 768 张验证图的 12 个检查点上，低内存 NumPy 重放与原生 PyTorch 最大概率差不超过 3.17e−13。资源充足时上列 serial.py 可直接完成所有臂。需要复现原路径时在七个主臂完成且串行队列退出后调用 lean.py test，再执行 replay.py。Old 的计时来自另一实现，不能作等时对照。

训练梯度和墙钟记录见各方法目录，测试耗时另计。输出的逐图统计位于 audit/rows.npz，列名见 audit/summary.json，维数为 2048 × 列数。各个后缀 _Reset、_Full 和 _Shared 只改变当前方法的历史开关，重放相同的逐链 λ。Old 前缀表示旧实验的终点读出训练权重。Shared 的终点读出与无时间门独立训练的 OldFull 是两个不同的干预。查看无标签的集中程度后、计分前另写了 [条件诊断](CONTRAST.md)，重放用 python -B contrast.py。

## 轻量核对

在本目录运行 python -B bundle.py。仅需要 NumPy、SciPy 和相邻 dct_sign 目录的源文件。检查训练批次、文件哈希和模型选择，重算独立配对主区间、逐图符号分数、每条算术编码流及解码一致性。完整重放还包括原始图像和直接求解器。只可在没有 evidence 的副本中用 python -B bundle.py collect 新建核对包。

- [所有方法与初始化](evidence/reports/metrics.csv)
- [配对区间](evidence/reports/pair.csv)
- [验证选择与编码位数](evidence/reports/selected.csv)
- [计算与稳定性](evidence/reports/budget.csv)
- [逐图结果](evidence/audit/rows.npz)
- [诊断摘要](evidence/audit/summary.json)
- [直接求解复核](evidence/replay/checks.json)
- [时点分解](evidence/time_account/terms.csv)
- [追加的同轨迹对比](additional/summary.csv)

完整原始结果生成后运行 python -B time_account.py 计算事后的时点分解。在含有轻量包的副本里，python -B history.py 可从 evidence/audit/rows.npz 重算额外的配对检验，使用新的 MIX_ROOT 避免覆盖 results。additional 单独封存，未改动先前封存的 116 个文件。

# 端到端局部信用的稳定性

[完整结果](RESULTS.md) · [状态微分及谱分析](MATH.md) · [机制诊断](DIAGNOSIS.md) · [主协议](PROTOCOL.md) · [补充试验](ANCHOR.md)

## 查看和核验

在本目录用 Python、NumPy、SciPy 执行下列命令，无需原始图像、GPU 或重新训练。

~~~powershell
python -B package.py
~~~

[主结果及区间](evidence/audit/summary.json) · [4096 行任务评分](evidence/audit/tasks.csv) · [验证锁定](evidence/validation/lock.json) · [训练诊断](evidence/diagnostic/trace.jsonl) · [补救筛查](evidence/screen/records.json) · [梯度重放](evidence/replay/trace.jsonl) · [正则中心](evidence/replay/centers.jsonl) · [事后精度复核](evidence/sensitivity/summary.json)

原版训练日志为 [original.jsonl](evidence/original.jsonl)，新训练日志分为 [只修反演](evidence/train/train.jsonl)、[联合修复 A](evidence/anchor1218101/train.jsonl)、[联合修复 B](evidence/anchor1218102/train.jsonl)。诊断文件按内步记录最大活动斜率、假设传递历史时直接子块模长超过 1 的比例及其最大值、最大记忆和历史绝对坐标、平均残差和温度、记忆和历史伴随范数。replay/trace 中每步分别为平均支持残差、最大斜率、投影触发比例、实际历史子块模长超过 1 的比例及其最大值、记忆和历史伴随范数。centers 中为更新前后平均残差、平均相对步长、平均归一化动态正则和相对残差超过 0.25 的比例。

## 完整本机重放

实际原始输出位于仓库 results/cv_stability_20261218，保留原始模型、支持输入、逐链预测与标签分开的文件。需要此前的 results/cv_e2e_20261218、相邻 cv_e2e 和 cv_matched 实现、本机原生模型及图像存档。使用 Python 3.14.2、PyTorch 2.10.0、NumPy 2.4.2、SciPy 1.17.1。用新的输出目录逐步运行。已有阶段禁止覆盖。两个训练流在同一机器上执行，CPU 单数学线程。下面按依赖顺序列出命令。

~~~powershell
$cache = Join-Path $HOME 'Documents\ChatGPT\TTT&PCALM\local_chain_closure_20261009'
$out = '..\..\results\cv_stability_new'
python -B diag.py $cache "$out\diagnostic"
python -B gate.py $cache "$out\screen"
python -B fit.py $cache "$out\train"
python -B anchored.py $cache $out 1218101
python -B anchored.py $cache $out 1218102
python -B validate.py $cache $out
python -B predict.py $cache $out
python -B replay.py $cache $out
python -B score.py $out
python -B precision.py $out
~~~

diag.py 和 gate.py 只访问训练图像。fit.py 训练两组共享 r2 的模型，anchored.py 执行在第一组周期训练失败后冻结的补充实验。validate.py 先选定全部 16 个模型，predict.py 核验锁定后生成所有新任务预测。replay.py 只访问训练输入。score.py 独立复算权重和误差，precision.py 额外使用 SVD 重放全部原 Full 和联合修复 Full。package.py 不带参数只核验本地保存的证据。完整复现需要保留精确的原始文件字节。旧方法对数值扰动敏感。

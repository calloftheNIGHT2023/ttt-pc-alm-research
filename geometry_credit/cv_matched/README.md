# CV 同岭正则与动态基线

[中文报告与数学推导](RESULTS.md) · [完整表格](evidence/comparison.csv) · [预注册](PROTOCOL.md)

快速复核只需 Python 3.10+ 和 NumPy，在本目录运行 `python -B check_evidence.py`。附带的文件含逐序列配对差值、模型汇总、训练选择和审计摘要，不含图像、原始逐链预测或模型权重。主报告的误差按值保留，真实训练与原始轨迹的重放需要本地数据。研究仓库原运行目录是 `results/cv_matched_20261217`。

## 本地复跑

原环境为 Windows、Python 3.14、torch 2.10.0+cu128（只用 CPU）、NumPy 2.4.2、SciPy 1.17.1。需要既有 local_chain_closure_20261009 文件夹，输入位置见 run.py 的 paths 函数。既有 PCA、图像张量、两份快照、原生源码用 SHA256 校验。以下用未使用过的目录，任一命令失败应保留输出并检查异常。不要将已有选择、确认或审计文件替换成新结果。

```powershell
$cache = Join-Path $HOME 'Documents\ChatGPT\TTT&PCALM\local_chain_closure_20261009'
$out = '..\..\results\cv_matched_local_replay'
python -B run.py preflight $cache $out
python -B run.py select $cache $out
python -B audit.py select $cache $out
python -B run.py confirm $cache $out
python -B audit.py confirm $cache $out
python -B verify_stats.py $out
python -B precision.py $cache $out
python -B readout.py $out
```

[precision.py](precision.py) 是预检触发的数值诊断。[readout.py](readout.py) 是主结果出来后冻结的解释性分析。所有阶段都不重新训练，不访问网络。export.py 将完整结果的摘要导出到首次创建的 evidence 目录，有写入保护。已有 evidence 可直接检查，无需再次导出。

每个文件的 SHA256 见 [清单](evidence/sha256.json)。路径中 full-mu 指原模型，reset-mu 只清除跨步历史，off-mu 两端均不用，reset-period_10 等指无跨步历史但系数可变。表中 R1 和 R8 为共享链池的前缀，均使用原主试验的 100 步，时间字段是整个 32 链核的中位值。

# CV 端到端动态岭与局部信用

[100 步分离定理](HORIZON.md) · [8820 条动态岭轨迹核验](horizon.json) · [70 位精度复核](precision.json)

[实验结论](RESULTS.md) · [数学推导](THEORY.md) · [可辨识实例](IDENTIFIABLE.md) · [主协议](PROTOCOL.md) · [额外下界](HULL.md) · [事后分析边界](POOL_PROTOCOL.md)

完整模型和动态岭都学习全部内循环与读出参数，图像表示固定。两次训练在相同 256 个图像任务上的 32 链 NMSE 分别为 Full 0.1718 / 0.1714，Reset 0.3501 / 0.3394。历史的收益在同岭回放中仍存在。软化分支更有利于缺少历史的一方。

## 轻量核验

从当前目录用 Python、NumPy 和 SciPy 运行。第一行只需 NumPy。核验逐任务记录、配对区间、输出集合界及确定性构造。不会启动训练。

~~~powershell
python -B evidence.py
python -B check_example.py
python -B check_horizon.py
python -B high_precision.py
~~~

最后一行使用 mpmath 1.3.0。极小向量网格的浮点运行在对数尺度小于 −80 时采用缩放，保持方向并累计对数模长。另以高精度直接验算代表点。

- [选择锁](evidence/validation/lock.json) 和 [训练前核验](evidence/training/replay.json)
- [主结果和成本](evidence/audit/summary.json) 和 [逐任务评分](evidence/audit/tasks.csv)
- [输出集合界](evidence/hull/summary.json) 和 [事后诊断](evidence/pool/summary.json)
- [证据哈希](evidence/index.json) 和 [确定性例子](example.json)

## 完整本地复现

原始输出在仓库下 results/cv_e2e_20261218。原始缓存和实际模型单独保留。该目录包含全部 32 个训练快照、测试输入、标签和逐链原始预测。为防止覆盖，新运行须给出新的空闲路径。以下在本机归档环境执行，需相邻的 cv_matched 代码、原生 work/lifted_credit/exp_pr_ttt.py 和 local_chain_closure_20261009 中的 cv_credit_paths.py、原始图像与 PCA 缓存。完整输入哈希见 [freeze.json](evidence/training/freeze.json)。已运行环境为 Python 3.14.2、PyTorch 2.10.0+cu128 的 CPU 路径、NumPy 2.4.2、SciPy 1.17.1。其他版本可能改变非凸迭代结果。

~~~powershell
$cache = Join-Path $HOME 'Documents\ChatGPT\TTT&PCALM\local_chain_closure_20261009'
$out = '..\..\results\cv_e2e_new_run'
python -B train.py $cache "$out\training"
python -B hull.py $out freeze
python -B evaluate.py $cache $out validation
python -B evaluate.py $cache $out prediction
python -B audit.py $out "$out\audit"
python -B hull.py $out "$out\hull"
python -B pool.py $out
~~~

本次披露的顺序为主方案冻结、训练前重放、训练中追加凸包评分并在验证前冻结、验证锁定、预测、独立评分、凸包检验、事后池内分解。可辨识的三观测构造随后补充。复现时也可在训练完成后且验证前冻结凸包检验。所有重算阶段核验上游哈希。保留现有结果，任何已有输出目录都会阻止同名写入。

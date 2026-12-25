# 有向间隔与逐样本局部信用

[结论与分析](RESULTS.md) · [近端更新与可达性](THEORY.md) · [分类几何](GEOMETRY.md) · [100 步分离](SEPARATION.md) · [消去乘子](FIXED_POINT.md) · [冻结方案](PROTOCOL.md)

## 轻量复核

在本目录用 Python、NumPy、SciPy 执行以下命令。读取已打包的结果即可，无需权重、图像或重新训练。校验原始文件与脚本哈希、训练配对、梯度、验证选择、逐任务分数和分层配对区间。包含校验所需的相邻实现文件，运行时保持仓库结构。

~~~powershell
python -B bundle.py
~~~

- [选择记录](evidence/lock/lock.json) · [数值预检](evidence/preflight/checks.json) · [有理数分离复核](evidence/separation/checks.json)
- [主结果和配对区间](evidence/audit/summary.json) · [主结果逐任务 CSV](evidence/audit/tasks.csv)
- [固定权重对照说明](MECHANISM.md) · [结果](evidence/audit_attr/summary.json) · [逐任务 CSV](evidence/audit_attr/tasks.csv)
- [训练闭式岭补充方案](CLOSED_CONTROL.md) · [结果](evidence/audit_closed/summary.json) · [逐任务 CSV](evidence/audit_closed/tasks.csv)
- [轻量文件索引](evidence/index.json)仅打包统计、验证候选、哈希和梯度日志。大矩阵、模型与预测原件留在本机 results/cv_direction_20261218。哈希核对使用原始字节，文件换行变化会影响校验。

## 重放

依赖上一轮[ResNet-50 特征与旧分类模型](../cv_pretrained/README.md)及相同环境，另需 psutil。data.py 读取仓库内 results/cv_pretrained_20261218_fp32 的 features、test_features、semantic 目录，按 manifest 和代码校验。重放时指定一个新的、尚不存在的 SIGNED_ROOT，使用绝对路径。每一步成功后再执行下一步。全部适应实验运行在 CPU 上，不启动 GPU。直接运行主测试和归因时不能重用已有输出目录。

~~~powershell
$env:SIGNED_ROOT = Join-Path (Get-Location).Path '..\..\results\cv_direction_replay'
python -B fit.py
python -B -u queue_signed.py train
python -B -u queue_signed.py dev
python -B evaluate.py lock
python -B -u queue_signed.py test
python -B score_signed.py
python -B attribute.py
python -B score_attr.py
python -B closed_control.py
python -B score_closed.py
python -B separation.py
~~~

评分脚本独立于训练代码，不会改写已封存的预测。重放的输出以 SIGNED_ROOT 为准，bundle.py 默认仅复核本目录的历史证据。主结果有效范围为两种固定表示、二元带标签支持、两次外层训练及所列控制器族。

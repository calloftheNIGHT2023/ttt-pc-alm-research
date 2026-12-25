# 逐站向量反馈的状态压缩

[报告](RESULTS.md) · [数学推导](THEORY.md) · [冻结方案](PROTOCOL.md) · [完整表](evidence/table.csv) · [区间](evidence/pairs.csv)

采用 Dümbgen 等的 [STAR-loc 数据](https://github.com/utiasASRL/starloc) 与[论文](https://arxiv.org/abs/2309.05518)。本轮只对本机技术报告和程序做更新。原始数据、动态库、权重、逐窗口结果在 Git 忽略的 ../../results/uwb_budget_20261221/。上轮训练和模型位于 ../../results/uwb_branch_20261219/，只读复用。所有文件哈希见[实验清单](evidence/freeze.json)和[阶段清单](evidence/chain.json)。

### 核验原结果

在本目录执行。使用系统 Python、NumPy、CPU PyTorch 和已编译的本机 C++ 库，校验所有阶段、八条轨迹窗口、原生与框架前向、用户误差与分块区间。现有结果只读比对。

```powershell
python -B verify.py
python -B export.py
```

[公式、梯度和预检](evidence/checks.json) · [各轨迹和时延](evidence/curves.csv) · [原始计时](evidence/bench.json) · [配对结果和等时比较](evidence/results.json) · [核验结果](evidence/review.json)

### 重新运行

依赖相邻 uwb_branch 的封存训练数据和对照权重、dct_sign/blocks.py 的单线程及独占写入工具、MSYS2 MinGW GCC 15.2。设置 BUDGET_DIR 为新的空目录。复制原始 source 子目录或使用上轮 [fetch.ps1](../uwb_branch/fetch.ps1) 下载相同文件。若编译器位置不同，须先在新副本中调整 native.py 的编译器位置。先前原始训练集和旧基线不是仓库内分发的文件，缺少时需按[上轮说明](../uwb_branch/README.md)另行恢复。重新训练的封装与清单可能变化，原有哈希锁针对本机原始封存版本。

```powershell
$env:UWB_DIR=$env:BUDGET_DIR
..\uwb_branch\fetch.ps1 -Names 'loop-3d_s1','loop-3d_s2','loop-2d_s4','loop-2d_s1','loop-2d-fast_s1','loop-2d_s2','loop-2d-fast_s2','eight_s2','zigzag_s2','grid_s3','zigzag_s4'
python -B pre.py
python -B train.py
python -B bench.py
python -B predict.py
python -B score.py
python -B verify.py
```

每步成功后再运行下一条。独立运行时比较新目录 scores/results.json 的数值。计时和文件时间会不同，保留原 evidence 不变。

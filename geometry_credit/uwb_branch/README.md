# 逐站向量信用与真实超宽带预测

[结果报告](RESULTS.md) · [事前机制](THEORY.md) · [主协议](PROTOCOL.md) · [事后误差分解](ACCOUNT.md) · [几何展开](SPECTRUM.md) · [两步下界](BOUND.md) · [分数总表](evidence/table.csv)

采用 Dümbgen, Shalaby, Holmes, Cossette, Forbes, Le Ny 与 Barfoot 的 [STAR-loc 数据](https://github.com/utiasASRL/starloc)，原文 [STAR-loc: Dataset for STereo And Range-based Localization](https://arxiv.org/abs/2309.05518)，2023。只下载官方 CSV，按 GitHub 树与文件对象校验。数据、逐窗口预测、训练权重和日志只在本机 ../../results/uwb_branch_20261219/。仓库代码目录仅汇出汇总数据和校验记录。

## 本机核验

在本目录内以 PowerShell 执行。系统 Python、NumPy、CPU PyTorch，使用相邻 dct_sign/blocks.py 的单线程、时间及独占写入函数。已有结果保持只读。复核脚本重建原始索引和标签，逐窗口核对所有方法的误差与分块区间，按每轨迹首中尾抽查前向。前向用独立 NumPy 实现，无需从头训练。

```powershell
python -B audit.py
python -B account.py
python -B bound.py
python -B export.py
```

- [协议及源码冻结](evidence/freeze.json) · [CSV SHA-256](evidence/archive.json) · [预检](evidence/checks.json)
- [所有前缀](evidence/curves.csv) · [每轨迹结果](evidence/measures.json) · [测距几何](evidence/geometry.json)
- [训练后独立复算](evidence/audit.json) · [计时](evidence/times.json) · [两步公式核验](evidence/account.json) · [方向下界](evidence/bound.json)
- [本机各阶段哈希](evidence/chain.json) · [汇总校验](evidence/manifest.json)

## 从头重复

设置 UWB_DIR 为全新的空目录。原数据在本机时可把原始 source 子目录复制到新目录以代替下载。每行执行后确认成功再继续。fetch.ps1 锁定官方树 d3ad541c9c9d9c7f7cbfa5064a13fc81aebeb9e2，若上游版本变化应使用本机已核对的副本。各阶段均独占创建。首次输入预检发现五个时间窗口重叠，已在训练前按行号去重并更新预检对空目录的处理。

```powershell
.\fetch.ps1 -Names 'loop-3d_s3','eight_s3','ell_s3','loop-2d_s3','apriltag_s3','loop-2d-fast_s3','loop-3d-z_s3','zigzag_s3'
python -B pre.py
python -B fit.py
python -B predict.py
python -B measure.py
python -B score.py
python -B audit.py
python -B account.py
python -B bound.py
```

先训练，封存权重，再生成测试支持并封存预测，最后才读取测试真值。独立复现时用新目录 scores/measures.json 对照分数，计时与文件时间戳不会相同，保留原 evidence。主实验没有用新机器独立复训。

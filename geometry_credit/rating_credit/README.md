# MovieLens 非网格少样本适应

[结果与判定](RESULTS.md) · [事前推导](THEORY.md) · [冻结方案](PROTOCOL.md) · [等价公式](EQUIVALENCE.md) · [核空间分解](DIAGNOSIS.md) · [末步系数范围](SPAN.md)

## 核查现有本机结果

在本目录的 PowerShell，使用系统 Python、NumPy、PyTorch，另用相邻 dct_sign/blocks.py 的单线程设置、哈希与独占写入函数。默认本机结果目录为 ../../results/rating_credit_20261219。不要跨轮覆盖已有目录。

```powershell
python -B verify.py
python -B span.py
python -B two.py
python -B identity.py
python -B export.py
```

上述核验包括 303 用户的全部查询、配对重采样、首中末三个上下文的所有 15 个方法和两个训练种子的独立前向重放。核验程序只在首次复核时写入专属目录。后续运行只做比对。跨机重算可能有浮点和环境差异。原始数据、用户级记录、权重与预测均保留在 git 忽略的本机目录。仓库工作树只包含汇总与程序。

| 证据 | 内容 |
|---|---|
| [冻结](evidence/freeze.json) · [预检](evidence/checks.json) | 源码、协议、数据校验、活动乘子、梯度、树和积 |
| [曲线](evidence/curves.csv) · [分解](evidence/risk.csv) | 分种子、完整预算、用户配对区间、干预 |
| [状态](evidence/state.csv) · [计时](evidence/times.json) | 温度、饱和率、岭系数、时间原始样本 |
| [审计](evidence/audit.json) · [末步](evidence/span.json) | 独立重放、几何、分解、误差 |
| [各阶段哈希](evidence/chain.json) · [汇总哈希](evidence/manifest.json) | 本机状态和导出校验 |

## 独立复现

设置环境变量 RATING_DIR 指向新的空结果目录。按下列顺序逐条执行并检查退出码。fetch.py 默认验证 HTTPS 证书，也可把自行从 [GroupLens](https://grouplens.org/datasets/movielens/100k/) 下载的文件原样放入该目录的 source/ml-100k.zip，跳过下载脚本。程序强制比对 [TFDS 的 SHA-256](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/movielens.txt)。本机首次请求受 DNS 限制，随后官方域名证书链不受信任。对这一次公开下载使用 --pinned-file-only，独立核定长度与 SHA-256 一致后才解析、保存，系统网络和证书设置未更改。数据使用遵守 [研究许可](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt)。引用 F. M. Harper & J. A. Konstan, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), 2015。无明尼苏达大学或 GroupLens 背书。

```powershell
python -B fetch.py
python -B pre.py
python -B train.py
python -B predict.py
python -B measure.py
python -B score.py
python -B verify.py
python -B span.py
python -B two.py
python -B identity.py
```

export.py 用于对照原目录的汇总哈希。新复现的时间、训练文件的封装和清单会变化，应从新目录的 analysis/scores.json 与原曲线比数值，保留原 evidence 不变。

# STAR-loc 局部信用的时间与误差

[结果与边界](RESULTS.md) · [理论](THEORY.md) · [冻结计划](PROTOCOL.md) · [事后分析定义](POST.md) · [核验结果](evidence/verify_checks.json)

本目录保留脚本、冻结记录、时间和精度汇总。输入、编译产物、逐窗预测及权重保留在本机研究仓库的 results/uwb_frontier_20261221/。训练与标定依赖 [uwb_branch](../uwb_branch/README.md) 和 [uwb_budget](../uwb_budget/README.md) 及相应 results/uwb_branch_20261219/、results/uwb_budget_20261221/。数据来源见 [STAR-loc](https://github.com/utiasASRL/starloc)。

## 读表

- [score_deployed.csv](evidence/score_deployed.csv) 的 choice 在标签 1 开发集选定，feasible 是在标签 2 上是否实际达标。空选择表示开发集无可行项。target 是 RMSE 上限，单位 cm。budget 是整批平均每窗时间上限，单位 μs。
- [curves.csv](evidence/curves.csv) 按方法、种子、步数分行。group 为 all、high 或 low。rmse、lo、hi 和各轨迹误差单位为 cm，us、p10、p90 均为 μs。simd 记录训练集选择的入口。闭式方法的两个入口共用一次求解的实现。
- [score_contrasts.csv](evidence/score_contrasts.csv) 的 net 是 reference 减 selected 的 MSE，单位平方米。lo 和 hi 为轨迹内分块重采样区间，us_ratio 是后者耗时除以前者耗时。
- [score_oracle.csv](evidence/score_oracle.csv) 是看过留出误差后可达到的经验前沿，不用于选模型。[summary.json](evidence/summary.json) 中 main 指三个主对照，all 指全部对照，True 指压缩 P90 对其他 P10 的计时压力检查。time 区间单位 μs，error 区间单位 cm，均为左闭右开。spectral 是局部模型中方差比的开区间。interaction 是高低布局的投影增益及其差，依次为点估计、下界、上界和有效重采样次数，误差单位平方米。
- [开发选择](evidence/plan_plan.json)、[计时样本](evidence/pred_times.json)、[谱系数](evidence/pred_spectral.json)、[导出清单](evidence/manifest.json) 可追溯到各阶段哈希。

## 在本机复核

在本目录新开 PowerShell 会话，保持 FRONTIER_DIR 未设置或指向原结果目录。脚本需要上面列出的本地数据与封存权重。验证已有的计算结果时不会重新计时。命令均成功后，第二条会逐一检查现有证据文件与重算值。

```powershell
python -B verify.py
if ($LASTEXITCODE -ne 0) { throw 'verify failed' }
python -B post.py
```

运行环境为 Windows x64、Ryzen 7 9700X、Python 3.14.2、NumPy 2.4.2、PyTorch 2.10.0+cu128 的 CPU 后端、MSYS2 MinGW g++ 15.2.0。编译器位置为 C:/msys64/mingw64/bin/g++.exe，内核依赖 AVX-512F。原始哈希包含源码字节，变更换行符也会触发核验错误。

## 在另一目录从预检开始运行

先保留上两轮封存资料。新运行设置 FRONTIER_DIR 为未使用的空目录。代码会验证旧输入、源码和权重哈希，在新目录构建动态库，并依次写入各阶段。不要将新目录设为已有结果路径。

```powershell
$dest = Join-Path (Resolve-Path '../../results').Path ('uwb_frontier_check_' + [guid]::NewGuid().ToString('N'))
$env:FRONTIER_DIR = (New-Item -ItemType Directory -Path $dest -ErrorAction Stop).FullName
foreach ($stage in 'pre.py','fit.py','timeit_front.py','score.py','verify.py') {
    python -B $stage
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
```

检查新目录的 score/deployed.csv、score/contrasts.csv 和 verify/checks.json。计时波动可能改变实现、开发选择和误差。post.py 与本次 evidence 绑定，另跑的结果不应覆盖它。代码仓库不含完整训练资料和原始 CSV，仅持有汇总文件时可以查表，无法独立重建所有预测。

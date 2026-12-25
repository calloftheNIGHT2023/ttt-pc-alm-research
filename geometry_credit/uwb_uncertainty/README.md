# 选择性保留逐站信用

[论文主线图解](PAPER_MAP.md) · [数学推导](THEORY.md) · [冻结计划](PROTOCOL.md) · [结果](RESULTS.md) · [复算记录](evidence/audit_check.json)

本机沿用 [STAR-loc](https://github.com/utiasASRL/starloc) CSV。文件互斥名单和源文件哈希见 [freeze_record.json](evidence/freeze_record.json)。训练集三个日志，开发集、标定集各四个，测试集八个。历史研究已使用这 19 个日志。留出日志与上轮测试不重叠，历史项目和本轮存在文件复用，不能声称全新数据。全部采用标签 1。

**重现**　在本目录运行以下命令可只读核验已有阶段与本目录导出文件。

```powershell
python -B archive.py
```

原始运行目录为 results/uwb_uncertainty_20261222，包含阶段清单、训练权重、预测和计时。重现需要相邻 uwb_curve、uwb_carry、uwb_select、uwb_orders、uwb_frontier 等依赖的实现和本机构建文件。只复用历史代码及内核，不移植参数。Windows、Python 3.14、NumPy 2.4.2、PyTorch 2.10、GCC 15.2、AVX-512，训练和计时均用 CPU，单线程。要重跑请用 UNC_DIR 指向未使用的绝对路径，依次启动以下独立进程。新目录不会覆盖原始归档。

```powershell
foreach ($item in 'train.py','timing.py','score.py','attribution.py','audit_full.py','summarize.py') {
    python -B -u $item
    if ($LASTEXITCODE -ne 0) { throw $item }
}
```

**核验路径**　[可微前向](unc.py)与 [C++ 前向](unc.cpp)包含三个方向的岭估计、曲率、逐站写入和保留，后者通过三阶对称矩阵的余子式计算逆矩阵的迹和线性解。用 [SVD 独立重放](attribution.py)另外复算主模型的全部预测；其中真实位置只进入[离线审计](ATTRIBUTION.md)。[独立 CSV 重建与计分](audit_full.py)校验坐标、窗口、真值、预测和重采样。各模型全量计算所有已冻结整数前缀，仅按[开发集排序](evidence/plan_dev.json)和[无标签计时](evidence/times_lock.json)选预算内点。原始时间是整批吞吐，包含求解器、初始化与最终读出，排除文件和 Python 调用。无单请求时延承诺。

[预算选择](evidence/score_deployed.csv) · [同一步数](evidence/summary_steps.csv) · [重采样区间](evidence/score_paired.csv) · [逐步诊断](evidence/diagnostic_parts.csv) · [选择写入和保留](evidence/summary_criteria.csv) · [证据清单](evidence/chain.json)

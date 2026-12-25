# 高阶误差和整轨迹泛化

[结论与逐轨迹表](RESULTS.md) · [推导](THEORY.md) · [事前协议](PROTOCOL.md) · [事后核算](ACCOUNT.md) · [复算记录](evidence/verify_checks.json)

本机运行目录为研究仓库下的 results/uwb_orders_20261221/。保留阶段哈希、原始逐窗输出、扰动预测和训练权重。evidence 下提供可独立查阅的汇总、训练参数和时间样本。导出清单在 [manifest.json](evidence/manifest.json)，补充分析分开写入 [account.json](account.json)。

## 查表

- [预算选择](evidence/score_deployed.csv) 的 dev 表示仅按开发选择，median 与 tail 按无标签留出计时的中位值和 P90 分别剔除超限项。cm 是按轨迹等权的查询 RMSE，us 是批耗时折算的每窗微秒。空选择表示没有符合预算的配置。
- [逐配置表](evidence/score_curves.csv) 覆盖两次训练、22 个配置名称，共 324 个实际前缀。编号为种子、模型和步数。SC 和 SV 是静态日程的压缩和绑定逐站。VC 是在 SC 权重上运行逐站，CV 是在 SV 权重上运行压缩。SF 是静态日程的自由逐站。F0 和 C0 将动态岭控制器冻结到零残差极限。GN、SG 和 Robust 分别表示可训练动态阻尼、静态日程和稳健 GN。LM 是固定阻尼。
- [对照差](evidence/score_contrasts.csv) 的 mean 为 reference 减 candidate。单位是平方米。lo 和 hi 是 95% 分块区间。四个同名轨迹列为该轨迹上的差，omit 列为删除对应轨迹后对其余轨迹等权平均。squared 和 cross 是同一差的能量与对齐分量。
- [扰动表](evidence/score_probes.csv) 的 clean 指原始测量，risk 指测试扰动后的误差。var、even、energy、align 分别为扰动方差、偶响应能量、总响应能量、偏差交叉项。linear 为两倍半幅奇响应的能量，higher 为 var 减 linear。half 前缀指每站 2 cm，其余扰动幅度为 4 cm。
- [冻结输入与哈希](evidence/freeze_plan.json) · [开发计时与排序](evidence/plan_dev.json) · [留出计时与无标签锁定](evidence/times_lock.json) · [训练记录](evidence/train_history.json)

## 本机核验

从本目录执行，使用 Windows x64、Python 3.14、NumPy 2.4、CPU PyTorch 2.10、[上一轮的同一原生内核](../uwb_frontier/README.md)。核验需要本机 results 中的完整输出、uwb_frontier_20261221/build 和 [STAR-loc](https://github.com/utiasASRL/starloc) 原始 CSV。check_order.py 复算已有预测与选择，不重新计时。export_order.py 与 account.py 对已有文件执行只读验证。

```powershell
foreach ($script in 'check_order.py','export_order.py','account.py') {
    python -B $script
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
```

## 另跑一次

要求本地原始 CSV 位于先前两轮 results/uwb_branch_20261219/source 和 results/uwb_budget_20261221/source，文件不可重复。只复用上一轮编译内核，不读取旧训练参数。新建 ORDERS_DIR 后运行以下脚本。新目录的计时会不同，开发选择可能随之变化。已封存的 evidence、account.json 不要用重跑结果覆盖。

```powershell
$target = Join-Path (Resolve-Path '../../results').Path ('uwb_orders_check_' + [guid]::NewGuid().ToString('N'))
$env:ORDERS_DIR = (New-Item -ItemType Directory -Path $target -ErrorAction Stop).FullName
foreach ($script in 'pretrain.py','bench_order.py','score_order.py','check_order.py') {
    python -B $script
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
```

训练、部署和评估分别封存。check_order.py 使用独立的 [CSV 重建与重采样实现](audit_rows.py)。只有汇总表的环境可以查阅各项结果，完整重建还需要上述本地数据和动态库。

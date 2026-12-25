# 从支持观测补偿测距曲率

[实验结果](RESULTS.md) · [证明和反例](THEORY.md) · [预定实验](PROTOCOL.md) · [逐步诊断](ATTRIBUTION.md) · [哈希清单](evidence/chain.json)

本轮使用已有 [STAR-loc](https://github.com/utiasASRL/starloc) 八站日志。文件分配见 [freeze_record.json](evidence/freeze_record.json)。tag 2 只在 s1、s2 独立标定与评估，训练和开发来自 s3 的 tag 1。两标签没有共用日志。s4 只用于标定和留出。旧项目都接触过这些文件。本次不宣称外部盲测。

## 运行和复核

在本目录运行以下命令，原始阶段清单与导出文件均已存在时只读验证。

```powershell
python -B archive.py
```

本机主目录为 results/uwb_curve_20261221_r1，保留预测、运行清单、构建产物和权重。Windows、Python 3.14、PyTorch 2.10、NumPy 2.4.2、MSYS2 GCC 15.2、AVX-512F，单线程 CPU 双精度。依赖相邻 uwb_carry、uwb_select、uwb_orders、uwb_frontier、uwb_budget 的实现、原始 CSV、校验清单和内核，沿用上次已核验的 LM 标量实现修复。旧参数不移植。若需要全量重现，在另一个未使用的绝对目录设置环境变量 CURVE_DIR 并执行下列独立进程。计时取决于负载，新的结果在该目录内，不覆盖已归档的结果。

```powershell
foreach ($item in 'train.py','measure.py','score.py','attribution.py','audit_full.py','summarize.py') {
    python -B -u $item
    if ($LASTEXITCODE -ne 0) { throw $item }
}
```

初次启动 results/uwb_curve_20261221 止于零门控等价检查。PyTorch 将反馈标量与曲率数组用了相同变量名，前 64 个训练窗最大误差 0.14549 m。该目录保留 freeze 和 build，没有训练和评分。修正标量变量名后另开 r1，从头执行，未修改方法、样本、种子、预算和判据。

## 检查入口

[主结果后的误差来源分解](POST.md)由 post.py 离线执行，独立清单在 [evidence/post](evidence/post/manifest.json)。首次执行时零误差检查发现使用了下一步反馈，已改为保存本步工作点的反馈，重新核对所有主诊断及原生预测后才记录结果。该检查未改动主实验。

- [原生实现](curve.cpp)和[可微实现](curve.py)以同样的八初值和原始残差链权读出。C++ 标量和 SIMD 对照在训练子集选较快的实现，新增模型使用 SIMD。计入全部方程求解及计算读出，每次 CPU 批量吞吐换算到每窗。包括实际运行的中间计算，不以理论 FLOPs 代替实测。
- [原始计时](evidence/times_lock.json)、[开发集前缀排序](evidence/plan_dev.json)和[最终选择](evidence/score_deployed.csv)区分开发初选、留出中位时间筛选及留出 P90 筛选。预热和正式计时交错顺序固定。所有前缀共用一套训练好的参数，非训练步温度按相邻对数温度插值。
- [逐窗复核](evidence/audit_check.json)从 CSV 独立生成窗口、坐标和目标，重算模型、各轨迹风险及统计区间。[NumPy 曲率复算](evidence/diagnostic_verify.json)独立求 SVD、构造八起点与读出。[主判据](evidence/summary_criteria.csv)逐项列出。

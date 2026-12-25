# 五站跨步局部信用实验

[结果和限制](RESULTS.md) · [理论](THEORY.md) · [冻结计划](PROTOCOL.md) · [误差来源](ATTRIBUTION.md) · [二阶几何](RANK.md) · [证据摘要](evidence/chain.json)

主运行目录为研究仓库 results/uwb_carry_20261221。原始 CSV、逐窗预测、计时输入、模型参数和 DLL 均保留在本地。evidence 中另存 13 个阶段的哈希和 20 份小文件。源数据为本机已有的 [STAR-loc](https://github.com/utiasASRL/starloc) 轨迹。历史工作已使用这些日志，正常训练、标定、开发与打分严格按本轮整文件划分。此次未获得新外部盲测数据。

**只读检查现有结果**。在本目录运行以下命令，核对原始阶段清单、导出包和实现。当前结果无需重跑。

```powershell
python -B archive.py
```

[复算记录](evidence/audit_check.json)覆盖 6,995 窗、20,985 个查询、340 组原生前缀、340 项预算选择及 370 行配对。独立 CSV 解析和标定重建的查询误差为零，位置和输入误差上限小于 6e−14 m。全部训练后 PyTorch 对原生留出前缀最大误差为 1.85e−13 m。另用 NumPy SVD 投影和独立的初值及读出实现验证 Carry，最大误差小于 4.47e−14 m。

**重现实验**。需要本机 19 份 CSV、uwb_select、uwb_orders、uwb_frontier 既有实现及其依赖的冻结清单和原生构建产物。运行采用 Python 3.14、PyTorch 2.10 CPU 运算、NumPy 2.4.2、MSYS2 GCC 15.2、AVX-512。通过环境变量 CARRY_DIR 指向未使用的新绝对目录，依次在此目录启动下列独立进程。不要复用旧目录。时间会随机器负载改变。

```powershell
foreach ($script in 'train.py','lm_repair.py','score.py','attribution.py','audit_carry.py','rank_check.py') {
    python -B -u $script
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

**运行记录**。训练前验证通过。原生训练后重放发现上轮固定阻尼 LM 的标量内核特判跳过了残差历史，动态 LM 与 PyTorch 差 0.19445596 m。SIMD 误差 3.55e−15 m。正式计时前仅在新目录构建去掉特判的标量实现，详见 [lm_repair.py](lm_repair.py) 和 [修复记录](evidence/scalar_repair.json)。保持冻结脚本、训练参数及 SIMD 实现不变。重放通过后才开启正式计时。预测封存后首次启动计分时 Python 同名 bench 模块遮蔽导致导入中止，已调整导入顺序，未改预测、预算或评分规则。两次故障均未产生中间测试分数。

**信息边界**。额外误差分解计划在主方案冻结后、查看本轮测试分数前记录，仅作解释。二阶几何秩与 Reset 的补充比较来自主结果后的诊断。[逐步历史](evidence/score_state.csv)使用窗口汇总的均方量，[分量报告](evidence/diagnostic_parts.csv)按整条轨迹等权。先后顺序由各阶段文件和运行日志记录，哈希用于核对文件内容，不能证明外部盲测。

# 逐站反馈的选择性保留

[结论、精度与实际时间](RESULTS.md) · [推导](THEORY.md) · [协议](PROTOCOL.md) · [补充符号诊断](SIGN.md) · [核验](evidence/verify_checks.json)

训练输入与基线权重来自相邻 [uwb_orders](../uwb_orders/README.md)。原始测距 CSV 来源见 [STAR-loc](https://github.com/utiasASRL/starloc)。本机输出位于研究仓库 results/uwb_select_20261221_r1/，首轮启动问题见 [RUNLOG.md](RUNLOG.md)。原始数据、动态库、每窗预测和干预记录保留在本机。evidence 下为哈希、各阶段控制记录及汇总表。

- [预算选择](evidence/score_deployed.csv) 中的 dev、median、tail 为开发集初选、按无标签测试批中位时间筛选、按 P90 筛选。cm 是轨迹等权 MSE 开方后的厘米数，us 是批次平均每窗微秒。空白表示没有可行选择。
- [全部实测前缀](evidence/score_curves.csv) 与 [计时记录](evidence/times_lock.json) 包含训练种子、方法和步数。simd 记录向量化入口，两种闭式方法的入口均调用同一实现。
- [配对差值](evidence/score_contrasts.csv) 的 mean 取 reference 减 candidate 的 MSE，单位平方米，正数表示候选更准。lo、hi 为边际区间。pct 相对于 reference。align 和 energy 分别为对齐项和代价。omit 列按删除指定日志后重新平均。
- [站级反事实](evidence/score_station.csv) 中 up 与 down 依据该站八链平均系数的改变量分类。按每窗五站归一化，helps、hurts 和 any 分别给正、负和全部贡献。各组的 mean 是对全体的贡献，不能直接读作组内均值。
- [写入分布](evidence/score_gates.csv)、[训练参数](evidence/train_history.json)、[开发选择](evidence/plan_dev.json)、[哈希](evidence/chain.json) 和 [补充分组](sign.json) 单独保存。

## 复核已有结果

从本目录启动 Windows PowerShell，使用原运行目录或保持 SELECT_DIR 未设置。需要本机的 19 条 CSV、uwb_orders_20261221 的 freeze/pre/train、uwb_frontier_20261221/build 和当前运行阶段文件。旧的测试结果和真值不作为训练或开发输入。使用 Python 3.14、NumPy 2.4、PyTorch 2.10 CPU 及 MSYS2 MinGW GCC 15.2，原生内核依赖 AVX-512F，实验机器为 Ryzen 7 9700X。脚本逐个校验并只读对比已有汇总。

```powershell
python -B verify_select.py
if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
python -B sign.py
```

## 新目录独立运行

须已有上述原始资料与封存基线。独立运行会重新编译动态库、训练选择器、复训静态自由反馈、重测全部配置。保留原 evidence。verify_select.py 中的 export 与本次导出字节绑定，独立运行只复算到写出新目录的 verify/checks.json，跳过导出。计时及开发选择可能不同。

```powershell
$target = Join-Path (Resolve-Path '../../results').Path ('uwb_select_check_' + [guid]::NewGuid().ToString('N'))
$env:SELECT_DIR = (New-Item -ItemType Directory -Path $target -ErrorAction Stop).FullName
foreach ($script in 'train_select.py','bench_select.py','score_select.py') {
    python -B $script
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
python -B -c "import verify_select as v; v.export = lambda: None; v.run()"
```

独立复核时对比新目录的 score 及 verify 数据。脚本使用原实验源文件哈希，换行符变化也会导致预检失败。

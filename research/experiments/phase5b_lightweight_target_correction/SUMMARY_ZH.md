# Phase 5B 中文总结

核心实验与最终评估已完成，新增计费 30.4234/40 GPU 小时。未启动 Phase 6 或改写旧稿。可选教师扩展状态：TEACHER_AND_PAIRED_STUDENTS_COMPLETE，详情见 teacher_extension.json；不得解释为只改变教师 NLL 的纯因果实验。当前学生目标修正的公式与自适应 CE/KD 加权等价，独立 CE 参考不再作为不可替代性主张。

current 对 CE 的 test NLL 配对收益：+0.005196 ± 0.000253; positive 3/3。直接在 Qwen 上筛选出的现代基线为 atkd、λ=0.25；current 对它的 test NLL 收益均值 +0.003270，sample SD 0.000185，正向 3/3。对 matched weighted-CE 的 seed42 收益 +0.007544。负值必须解释为 current 更差，不能淡化成成功。

| Method | Dev gain vs CE | Test gain vs CE | ROUGE-L gain vs CE |
|---|---|---|---|
| kd | -0.000577 ± 0.000117; positive 0/3 | -0.000658 ± 0.000062; positive 0/3 | +0.001358 ± 0.002774; positive 2/3 |
| A | +0.005999 ± 0.000205; positive 3/3 | +0.005643 ± 0.000253; positive 3/3 | +0.003717 ± 0.004367; positive 2/3 |
| current | +0.005628 ± 0.000231; positive 3/3 | +0.005196 ± 0.000253; positive 3/3 | +0.005693 ± 0.004086; positive 3/3 |
| literature | +0.002310 ± 0.000179; positive 3/3 | +0.001926 ± 0.000356; positive 3/3 | +0.004905 ± 0.003121; positive 3/3 |
| weighted_ce | -0.002783 (single seed); positive 0/1 | -0.002500 (single seed); positive 0/1 | +0.000789 (single seed); positive 1/1 |

同卡同日志的短程成本为 current 2.6328 秒/步，A 加独立 CE 参考 4.6888 秒/步。该比值属于稳态短测，不能冒充同卡完整训练总时间。保留 CLIP_SATURATION_WARNING；逐方法梯度、实际更新和 clipping 见 optimization_audit.csv。旧 current seed42 是否复用：False。

生成指标采用冻结的 512 篇相同测试文档和 greedy128 协议；文档 bootstrap 不等于训练种子不确定性。教师 dev NLL 较弱、有限调参网格、seed42 参与开发选择、weighted-CE 只有一个种子，均是结论边界。WT2 不胜调优 KD 与 TinyStories A 失败保持不变。完整逐 seed 数值、成本和溯源见本目录 CSV 与 REPORT.md。

补充核验：本轮在北京时间 2026-12-01 09:50 完成，包含 14 次正式训练/筛选和 18 个模型端点的最终评估；52 条计费记录还包括 smoke，不代表 52 个独立实验。所有最终端点均有完整的 3322 篇 NLL 评估和 512 篇生成评估。

可选教师适配也已完成：dev NLL 从 0.677779 降至 0.640548，但仍弱于 CE 学生。新教师下 seed42 的普通 KD test gain 为 −0.001337，current 为 +0.005941，只有一个种子，不能扩大为普遍因果结论。current 对 ATKD 的 NLL 优势为 3/3，但 ROUGE-L 优势只有 1/3；对 CE 的 ROUGE-L 改善则为 3/3。

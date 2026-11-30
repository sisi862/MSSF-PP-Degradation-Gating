# 在稳定基线上修改

先运行 README 的单帧预测和三帧评测，再读 `configs/tj4d_mssf_pp.py`。正式对照应使用同一数据划分、点特征、图像预训练权重、训练周期和评测器；记录随机种子。改变 batch、学习率或训练轮数应明确标注。

推荐分工：算法成员修改 `mssf_pp/models/`；实验成员负责配置、运行与结果核对；展示成员对接 `mssf_pp.inference` 的单帧输入与 JSON 输出。底层依赖归档固定后无需队友逐个阅读。

新增模块时，定义独立的注册名，例如 `CourseMyFusion`，在 `mssf_pp/models/__init__.py` 导入，在配置或调用处改为该名字。保持调用方传入的字段、坐标、张量形状及返回值约定。不要给整个检测器额外套一层 `self.model`，否则参数名会增加前缀，已有权重不能严格加载。

若替换整个backbone，注意detector.py用 `isinstance(self.backbone, SECONDFuse)` 决定调用参数、返回值解包及辅助损失路径。继承现有SECONDFuse可保留该分支；使用全新基类时需同步调整检测器中的这几处判断，不能仅更换配置中的type。

第一项修改练习应先追踪参数是否实际参与计算。例如，当前从原实现保留的 `backbone.py:620` 和 `scatter.py:557` 中，`* self.loss_seg_weight` 被注释，因此仅在配置里修改 `loss_seg_weight` 不会改变辅助损失。若设计语义监督消融，需要在实际被调用的损失路径中接入该权重，再用同一批数据检查返回损失和梯度。当前检测器在使用 SECONDFuse 时调用 backbone 的 aux_loss；不能只修改 scatter 的同名函数就认定消融生效。降低损失权重本身不能被描述成已提高精度。

每个实验使用独立的 `--out-dir`，保存代码提交、effective_config.py、权重、完整验证集指标和代表性图像。训练 smoke 改用了迭代训练且关闭调度和验证，只证明梯度和保存恢复可用；它不复现原40轮训练成绩。

新旧模型一致性可运行：

```bash
python -B scripts/validate_migration.py --data-root "$DATA" --checkpoint "$WEIGHT" \
  --out-dir "$COURSE_RUNS/compare"
```

它比较封装快照中原始类和课程类，固定种子为7，核对权重键及验证索引0/680/1360的预测。这里索引不是原始帧号。浮点或随机差异必须先定位再解释，不能靠放宽容差掩盖结构错误。完成算法创新后不应再要求与基线预测完全相同，而应保留未改动基线作为对照。

后续网页 demo 可调用 `prepare_frame` 和 `prediction_json`，在后端常驻加载模型。当前 `predict()` 是可重复运行的单帧函数，每次调用都会加载权重；还没有做在线服务或吞吐优化。框坐标、类别列表和显示过滤规则均已在 JSON 中明确，前端可以据此绘制相机投影和雷达 BEV。

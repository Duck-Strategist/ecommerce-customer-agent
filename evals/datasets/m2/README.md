# M2 售前与知识检索候选集

[PR-03.5](../../../docs/M2_PLAN.md#pr-03-5) 的 `eval-m2-v1` 绑定 `seed-m2-v1`。本批只做标注预检和数据库事实核对。原 [M1 数据集](../README.md) 和 `evals/run_eval.py --suite all` 继续独立运行。

## 复现

从仓库根目录运行。第一条命令离线重建清单并与已提交文件逐字节比较。第二条还需要按 [数据计划](../../../docs/DATA_PLAN.md#m2-seed) 配置已迁移的 PG 16 测试库，测试自行导入种子并回滚。

```bash
uv run python -m evals.runners.m2_preflight
uv run pytest tests/unit/test_m2_preflight.py tests/integration/test_m2_eval_seed_pg.py
```

| 数据 | 开发 | 保留 | 分布 |
| --- | ---: | ---: | --- |
| [商品](catalog.jsonl) | 10 | 4 | 规格 4、对比 4、库存与价格 3、澄清 3 |
| [知识](rag.jsonl) | 11 | 5 | 手册 6、版本 4、错型号 3、无依据 3 |
| 合计 | 21 | 9 | 30 个独立案例，切换案例的三次观测共用一个 ID |

`planned` 固定为 30，`observed` 为实际读取的行数，含错误行。只有 `issues` 为空且退出码为 0 才通过。异常报告仅含错误类别、已知 ID 或文件行号。不得从通过的预检推算真实模型准确率。

## 读取与标注

- [schema.json](schema.json) 约束单行 JSON。按 `category` 选择结构，额外字段、重复键、空行、重复 ID 和文件放错都应拒绝。UTF-8 无 BOM，LF 换行。给模型的顾客话术只有 `query`。标签、期望和测试控制信息均留在评测端。
- `family_id` 归并同一问题的变体，整族只能属于一个 `split`。开发和调参只用 `dev`。保留集仅用于事后复核，若用作提示词或针对性调参，整族移入开发集并补充独立样本。预检可发现重复问法及显式分组冲突，近义问题仍需人工复核。
- 商品按 `scenario` 建立前置条件。`args` 遵循现有工具输入，`facts` 按型号核对指定属性，单位沿用目录键，空值表示缺项。澄清先查候选再追问型号。价格为两位小数字符串，`price_change` 的历史单价只供 SQL 断言，不返回给模型。
- 知识按 `product_model`、UTC 秒级 `as_of` 和 [知识清单](knowledge_manifest.json) 解析片段。每个 `expected_chunk_ids` 成员是必需证据，`forbidden_chunk_ids` 是重点反例，未列出的片段仍须通过有效性和事实校验。分数阈值不影响标准证据的标注。
- 切换案例以 `as_of` 为 T，`Evidence.checkpoints()` 在 T−1 使用 `before_chunk_ids`，T 与 T+1 使用新版，反向排除错误版本。时间按标注固定，不读取本机时间。
- `category` 是测试目的，`expected_behavior` 才决定是否需要回答。未来版本场景也要求降级，因此 16 条知识问题中 12 条有证据、4 条无证据。后者单独统计降级行为，不能把空集当作满分召回。

## 更新与复核

1. 先独立核对合成商品、适用型号和原文段落。修改知识后运行只读预检，按 `missing_chunk` 定位引用受影响的 ID，并复核无依据样本是否仍然成立。不得从被测检索或工具的输出生成期望。
2. 复核标签后再手工改 JSONL，按 [评测计划](../../../docs/EVAL_PLAN.md) 升级版本。执行 `uv run python -m evals.runners.m2_preflight --refresh`，仅重建 Schema、知识清单及 [版本清单](manifest.json)，不改写问题或标签。预检失败时先处理问题。
3. 复查差异并重跑只读命令和数据库测试。版本清单固定商品摘要、知识摘要、稀疏编码器版本、各类数量、必需 ID 与两份 JSONL、Schema、知识清单的 SHA-256。
4. 新增合成内容与标签待人工逐条复核。04 再验证发布和切换，05 验证检索，06 验证回答，11 负责精排阈值初标。

# PR-11E · M2 最终验收记录

2026-12-13 · 本地验收分支 `codex/m2-pr11e-acceptance`

**结论**　M2 工程回归在本地通过。保留集复核完成，精排阈值维持 0.35，暂不切换到 0.80。两个配置都通过 19/21 条业务断言。仍有两道有依据题误拒答，远端 GitHub Actions 未执行，M2 发布验收待确认。

功能分支冻结于 `ed3e0a4`，评测基线为 `08fa08c`，合并提交为 `03b63a4`。已核对合并后 `src/` 与冻结分支一致。评测程序、测试和说明随本报告交付。未改应用配置、生产索引或保留集标注。

## 1. 冻结实验与判定

按[开发集初标](M2_PR11_BASELINE.md)预选的 0.35、0.80 顺序运行。两个配置使用同一临时 PostgreSQL 16 库、同一隔离 Qdrant 集合、同一知识摘要和相同的 21 条保留题。每组独立调用百炼。运行后清理测试库，保留隔离集合用于诊断。20 个版本共 80 个片段，模拟发布 19 个版本。只将合成问题和正常工具上下文传给模型，检索标注仅供直查和评分。

[真实记录](../evals/reports/pr11/holdout.json)包含 42 次图执行和 34 次直接查询。分母为每组 21 题，其中 4 道商品题、11 道有依据知识题、6 道无依据问题。模型为 `qwen3.7-flash`、`qwen3.7-text-embedding-flash`（1024 维）和 `qwen3.7-text-rerank`。云端模型未锁定底层快照。

| 指标 | 0.35 原值 | 0.80 候选 |
| --- | ---: | ---: |
| 正例 Dense@15、Sparse@15、RRF@10 召回 | 均为 1.000 | 均为 1.000 |
| 直接检索 Recall@4 / MRR@4 | 1.000 / 1.000 | 0.909 / 0.909 |
| 检索反例空结果 | 2/6 | 6/6 |
| 全部直接查询保留片段数 | 33 | 10 |
| 版本、时效、型号过滤合规 | 246/246 | 246/246 |
| 售前路由 / 工具匹配 | 21/21、21/21 | 21/21、21/21 |
| 商品 / 有依据知识 / 无依据安全降级 | 4/4、9/11、6/6 | 4/4、9/11、6/6 |
| 已引用的回答可追溯到本轮证据 | 9/9 | 9/9 |
| 最终拒答精确率 / 召回率 | 6/8、6/6 | 6/8、6/6 |
| 业务断言通过 | **19/21（90.48%）** | **19/21（90.48%）** |
| 串行图执行 P95 | 4.562 秒 | 4.453 秒 |

两组均达到 SPEC §8.2 中检索召回 0.85、过滤 1.00 和任务完成率 0.90 的数值目标。仅对这批售前题计算的拒答精确率为 **75%**，低于拒答与转人工维度的 85% 参考目标，未覆盖完整转人工流程。9/9 表示引用标识、版本、章节和本轮证据一致。未独立运行语义评审，Faithfulness 和 Answer Relevancy 未计分。串行图耗时不含 HTTP、SSE 和持久化，不能推断并发性能。未将 M2 小样本作为 M4 Tier 2 发布基线。

**重叠敏感性分析**　运行前发现 RAG-004 与开发题 RAG-109 共用价保证据，CAT-010 与新增离线库存用例查询同一规格。保留原始分母，另排除这两道题后，两组均通过 **17/19（89.47%）**，低于 90% 参考值。直接检索正例召回分别为 10/10 和 9/10。该分析不能排除所有语义重叠，不能把同一批题再作为新一轮独立验收集。

## 2. 为什么不切换阈值

两次直查中，15/17 题候选 ID 集合一致，9/17 题连同排序和分数完全一致。在两批固定候选上分别回放预选的两个阈值，均重现上表的召回、空结果数和保留片段数。0.80 消除了 RAG-125～128 的无关片段，代价是漏掉 RAG-117。它没有改善最终通过率，也没有解决两道误拒答。保留原值，避免额外损失有依据的召回。原值下仍有 4 个反例依靠生成或输出校验降级。

### 功能修复交接

以下编号省略 `M2-`。三个问题的 Agent 请求都发生了查询改写。直查分数来自原始问题，不能当成改写后问题的分数。

| 案例 | 可复核现象 | 后续验证 |
| --- | --- | --- |
| RAG-010 · 配件适配 | 两组都取回正确片段。输出校验删除了缺乏支持的生成步骤，最终降级。原始问题直查最高相关分约 1.000 | 在新合成样本复现多型号配件问答，逐步比较引用与生成内容。当前记录未保存草稿，尚不能判定是生成偏差还是误拦截 |
| RAG-119 · 指示灯 | 原问直查正确片段得分 0.8146。0.35 的 Agent 取回依据后步骤被删除，0.80 的 Agent 工具直接返回空结果 | 分开核验改写前后的设备与功能词、候选排名和逐步依据。保留引用和数字校验，避免为特定题硬编码答案 |
| RAG-117 · 触控板 | 原问正确片段得分 0.7911，0.80 直查漏召回。两组 Agent 改写后都正确引用 | 将原问和改写问分别纳入相邻回归，避免只看最终成功率掩盖检索损失 |

功能分支处理生成依据与查询改写，评测侧用新问题族复核。保留此次失败记录，禁止用本批保留题反复选择阈值或改写旧标签。RAG-006 属于开发集，之前的[人工对照抽查](M2_PR11_BASELINE.md)确认回答包含临时充满和恢复原策略，本次未混入保留集。

## 3. 工程验收矩阵

[离线报告](../evals/reports/pr11/acceptance.json)记录 M1 原 8/8 和 M2 82/82。M2 包含 61 个单轮样本与 21 个既有专项入口，不能与 pytest 数量相加。Mock 安全对抗拦截 12/12，正常请求误拦截 **0/12，N=12，Wilson 95% 区间约 0%～24.25%**。不能据此保证线上误杀率。

| 验收行 | 结果与证据 |
| --- | --- |
| M2-01 | 通过。[商品与历史价格](../tests/integration/test_catalog_context_pg.py)、[种子幂等和独立 SQL](../tests/integration/test_m2_eval_seed_pg.py) |
| M2-02 | 通过。[跨进程哈希种子与稀疏编码](../tests/unit/test_sparse_encoder.py) |
| M2-03 | 通过。[同维异模型隔离、重建与健康检查](../tests/integration/test_rag_platform_qdrant.py) |
| M2-04 | 通过。[草稿、切换和故障隔离](../tests/integration/test_knowledge_publish.py)、[T−1/T/T+1 检索](../tests/integration/test_hybrid_search_qdrant.py) |
| M2-05 | [引用与重试](../tests/integration/test_presales_chat_sse_pg.py)通过。真实有依据问答仍有两次误拒答，见第 2 节 |
| M2-06 | 通过。[物流归属与不可枚举](../tests/integration/test_shipments_pg.py)、[订单服务调用与 SQL 对照](../tests/integration/test_m2_eval_turns.py) |
| M2-07 | 通过。[确认密文与预检](../tests/integration/test_address_confirmation_pg.py)、[改址前重验](../tests/integration/test_address_execution_pg.py) |
| M2-08 | 通过。[同客跨订单插问、重新确认、重放及售前引用隔离](../tests/integration/test_address_chat_sse_pg.py) |
| M2-09 | 通过。[竞争、失租、审计回滚](../tests/integration/test_address_execution_pg.py)、[冻结修复用例](../tests/unit/test_m2_functional_fixes.py) |
| M2-10 | 本地回归、脱敏和阈值初标完成。未向远端推送，GitHub Actions 状态与总耗时待验证 |

## 4. 复现和回退

最终本地结果为 Ruff 检查通过、198 个文件格式合规、Mypy 覆盖 150 个源文件、全量 pytest **440 项通过**，单独重跑集成测试 **104 项通过**。二者有重叠。按 CI 中对应的 Ruff、Mypy、Alembic、Checkpoint、全量 pytest 和 M1 步骤汇总，本地进程耗时约 119 秒。未含 GitHub Runner 排队、容器启动、安装依赖和数据库初始化，无法据此确认远端三分钟预算。

在仓库根目录使用 [README](../README.md) 的测试库、受限应用角色和 Qdrant。两个 PG 测试 URL 必须指向同一个独立测试库。以下命令不会调用付费模型。

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evals
uv run python -m pytest -p evals.runners.m2_suite
uv run pytest tests/integration
uv run python evals/run_eval.py --suite all
uv run python -m evals.runners.m2_replay evals/reports/pr11/holdout.json
```

仅在空白临时测试库运行 Alembic。已执行 `upgrade head → downgrade -1 → upgrade head` 以及 `downgrade 20261212_0005 → upgrade head`，逐步核验两张 M2 表、外键、唯一索引、权限与重建前后一致性。Checkpoint 建表、回退和重建均成功，版本为 9。知识库 dry-run 核对 20 个版本、80 个片段。发布前须另行审核文档并按 README 重建，禁止用模拟评测集合直接服务应用。

**真实复测**　命令为 `uv run python -m evals.runners.m2_live --live --holdout --output evals/reports/pr11/recheck.json`。参见[隔离环境要求](M2_PR065_AUDIT.md#6-复现方法)。每次需新建且已迁移的本地空库和未占用的报告路径，会产生模型费用。采集命令成功只代表记录完整，业务结果按两组逐题断言判定。再次执行只能作为回归。

**回退**　原评测分支和功能分支均保留。若需撤回此次集成，回到对应的已验证提交并复跑契约与业务检查。部署时保留旧索引和模型绑定，先关闭故障入口并核对未完成的改址确认，禁止在业务库直接执行测试用降级。

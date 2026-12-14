# M2 实施计划 — 售前 Hybrid RAG 与订单履约

| 项目 | 内容 |
| --- | --- |
| 状态 | [PR-11E 验收记录](M2_PR11_ACCEPTANCE.md)已完成。冻结功能分支已在本地合入，保留集两组均为 19/21，维持 0.35。M2-05 误拒答和 M2-10 远端 CI 待跟进。编号为计划编号 |
| 设计起点 | M1 合并提交 `d79c97f`，Alembic head 为 `20261212_0005` |
| 规格基线 | [SPEC v1.3](./SPEC.md) §3–§8、§10，含 [§10.2 后续里程碑的边界测试](./SPEC.md#102-后续里程碑的边界测试) |
| 交付方式 | 13 个开发 PR，另设 PR-06.5 独立检查。先看 [PR 路线图](#roadmap)，再按 [验收矩阵](#acceptance) 核对证据 |

M2 交付三条顾客路径。

1. **选购与排障**　对比不同型号、查询实时库存，从有效手册中获得带引用的排障步骤。
2. **订单与物流**　查看本人订单列表、明细和物流轨迹。
3. **确认改址**　核对脱敏摘要、明确确认，断线重试仍能看到同一次操作的结果。

本文安排工程交付顺序、改动边界和验证方法。业务规则、字段、工具权限、事件契约与验收口径以 [SPEC](./SPEC.md) 为准。数据和样本分别沿用 [DATA_PLAN §4](./DATA_PLAN.md) 与 [EVAL_PLAN §7](./EVAL_PLAN.md)。

<a id="roadmap"></a>

## 1. PR 路线图

编号是建议合并顺序。前置列只列直接依赖，空缺表示可从 M1 独立开始。售前和履约可以并行，改到同一份图或聊天入口时，后合入的 PR 先同步最新 `main`，再跑两条路径的回归。每个 PR 按 [GitHub Flow](../CONTRIBUTING.md) 独立评审。

| M2 PR | 合并后可验证的成果 | 直接前置 | 新增业务表 | 主要验收 |
| --- | --- | --- | --- | --- |
| [01](#pr-01) | 商品查询、跨型号比较、查库存与只读顾客快照 | — | — | 同类机型对比，跨用户隔离 |
| [02](#pr-02) | 可复现的知识分片和稀疏编码 | — | — | 跨进程编码一致 |
| [03](#pr-03) | Qdrant、模型适配器与健康检查 | — | — | 向量空间隔离，离线可测 |
| [03.5](#pr-03-5) | 扩充商品与知识库，建立首批 M2 评测样本 | 01、02、03 | — | 种子幂等、证据可追溯、样本隔离 |
| [04](#pr-04) | 草稿入库、定时发布及异常隔离 | 03.5 | — | 切换边界与发布失败 |
| [05](#pr-05) | 双路检索、精排和可追溯证据 | 04 | — | 同一过滤器、阈值边界、无依据降级 |
| [06](#pr-06) | 售前对话、事实校验、引用持久化与 SSE 回放 | 01、05 | — | 正文、引用、历史一致 |
| [06.5](#pr-06-5) | 百炼模型接入与售前独立评测 | 06 | — | 隔离索引、真实开发集、失败归因与阈值回放 |
| [06.6](#pr-06-6) | 售前型号、规格与库存查询修复 | 06.5 | — | 错误提议纠正、歧义追问、相同开发集复测 |
| [07](#pr-07) | 本人订单列表、详情和物流查询 | — | `shipments` | 能力开关、归属、空轨迹 |
| [08](#pr-08) | 安全接收地址，准备一次待确认操作 | 07 | `user_confirmations` | 密文、签名、预检和准备幂等 |
| [09](#pr-09) | 事务内执行一次改址，识别已提交结果 | 08 | — | 并发、失租、崩溃恢复 |
| [10](#pr-10) | 普通聊天完成改址，插问后重新确认 | 06、09 | — | 同顾客跨订单、重试与误确认 |
| [11](#pr-11) | 增量评测、精排阈值初标与 M2 整体验收 | 06.6、10 | — | 样本清单、标定报告、Tier 1 |

**评审节奏**　03.5 先确定问题与标准证据，04～06 依次验证发布、检索和回答。07 可独立推进，08、09 在工具和服务层验收，10 接通聊天写入口。11 汇总跨模块证据并初标阈值。

## 2. 从 M1 接入的设计

下文包内路径相对 [src/ecommerce_customer_agent/](../src/ecommerce_customer_agent/)。标为拟增的模块在对应 PR 创建。

| 现有代码与限制 | M2 接入方式 |
| --- | --- |
| [订单图](../src/ecommerce_customer_agent/graph/order_agent.py) 将非订单意图送到停用提示，成功路径已用满 6 步 | 复用轮次准备、输入护栏、意图路由、领域执行、生成与输出校验。售前和履约走并列分支，检索与精排封装在一次领域调用内。确认分支可跳过自由生成。保留跳数熔断与回归断言。 |
| [AgentState](../src/ecommerce_customer_agent/graph/state.py) 已声明快照、焦点、事实和引用 | 沿用现有字段，每轮清空临时事实、引用、提议和标记。快照只辅助指代，订单归属、实时库存和写入条件都从 PG 重新取得。 |
| [聊天路由](../src/ecommerce_customer_agent/api/routes/chat.py) 提交时传入 `citations=None`，回放缺少引用 | [ChatTurnService](../src/ecommerce_customer_agent/services/chat_turn_service.py) 已能保存并读回引用。06 让首发与重放从同一份持久化结果生成 SSE 事件。 |
| [OrderService](../src/ecommerce_customer_agent/services/order_service.py) 与 [列表路由](../src/ecommerce_customer_agent/api/routes/orders.py) 各自创建默认能力对象 | 07 统一能力来源，保证列表、详情与相关工具语义一致。保留 M1 停用配置下的测试和评测预期。 |
| 当前未完成轮次没有助手消息时可重新入图，持久化的用户正文已经脱敏 | 08–10 在重跑前查准备轮次、消费轮次与业务结果。仅通过授权服务处理地址，禁止从脱敏文本、旧摘要或模型输出还原。 |

### 2.1 共用约束

- **身份与工具**　验签、会话归属校验、服务端解析线程、租约与原轮次幂等检查保持原序。按 SPEC §3.3 分域绑定工具。每个新增工具带完整类型、Docstring、严格 Pydantic 入参和现有 [ToolResult](../src/ecommerce_customer_agent/tools/schemas.py)。模型提议含身份、角色、线程或多余字段时整次拒绝，业务执行计数为零。
- **事务与输出**　所有图内写入及相应审计在实际写入事务内锁定并校验线程租约，Checkpoint 沿用受保护保存器。查询完成即释放读事务，再等待 LLM、向量服务或顾客。M2 业务回答走 `high` 全量缓冲，由服务端根据本轮事实渲染关键字段。正文持久化后发送 `safe_response`，同轮不发 `token`。
- **数据保护**　使用合成数据和统一脱敏管道。正常及抛错两条路径都扫描日志、HTTP、堆栈、模型与检索请求、图状态、Checkpoint、消息、工具摘要、审计、SSE 和评测导出。原始地址、地址密文、完整手机号、证件号、银行卡号、密钥及令牌不得出现在这些出口。
- **阶段隔离**　M2 只新增路线图中的两张表。M3 的售后、权威售后风控、三节点 HITL、完整焦点栈和转人工工单继续停用。M4 再接入完整分级 SSE、Streamlit、Langfuse 和 Tier 2。保留现有聊天请求与 SSE 契约，不增加改址 REST 旁路。

### 2.2 实施前需确认的事项

按 [AGENTS.md](../AGENTS.md) 在实际变更前确认。下列安排均为计划，本次文档不修改运行配置。

| 时点 | 需确认内容 | 可先验证的部分 |
| --- | --- | --- |
| 03.5 数据准备 | 复用 02、03 已引入的依赖。若后续需要新增或升级依赖，先列明版本和用途并取得确认 | 合成语料、离线分片、样本预检与 PG 种子测试 |
| 百炼联调前 | 按 [SPEC §2.3](SPEC.md#23-m2-模型选型与联调基线) 核实同一业务空间的对话、向量和精排权限、配额及地域。后续变更 Provider 仍须确认 | 本地 Qdrant、固定向量、Mock 精排和失败注入 |
| 各 PR 实施前 | 若需变更 `AgentState`、焦点栈策略、表结构边界或验收范围，先暂停相关改动并确认。不得擅改冻结契约 | 当前方案复用既有状态、工具隔离与 §7.1 事件 |

### 2.3 百炼接入与旧索引迁移

**当前状态**　百炼适配器已接通，模型与接口见 [SPEC §2.3](SPEC.md#23-m2-模型选型与联调基线)。[配置模板](../.env.example) 中 `DASHSCOPE_TIMEOUT` 单位为秒。百炼密钥只发送到北京地域兼容域名或该地域业务空间专属域名。Tier 1 使用合成数据与模拟响应。

- [x] 同步 `config.py` 和 `graph/llm.py`。两种调用用途均指向 `qwen3.7-flash`，对话请求显式关闭思考模式。用模拟 HTTP 请求分别核对路由和领域 Agent 的模型标识与 JSON 输出。
- [x] 在 `rag/providers.py` 注册 `dashscope` 的两类适配器。验证路径、批次拆分、索引映射、超时、限流和异常脱敏。
- [x] 在隔离评测集合按 PR-04 发布流程重建合成知识，核对绑定、分片摘要与版本边界。真实模型只测检索和图执行，SSE 持久化与回放由集成测试覆盖。
- [ ] 应用切换前按 [发布脚本](../scripts/knowledge/publish.py) 将已审核文档写入新绑定的应用集合，逐版本验证后启用检索。评测集合使用模拟时钟，不能直接切给应用。旧集合、凭证配置与旧版代码配套保留用于回退。
- [x] PR-11 使用新精排模型重新采集分数。开发集初标和保留集结果分列，未调整应用配置。

## 3. 售前与知识检索

<a id="pr-01"></a>

### PR-01 — 商品工具与顾客快照

**分支** `feat/m2-catalog-context` · **建议标题** `feat(catalog): add product tools and customer context snapshots` · **SPEC** §3.1、§3.3、§4.1、§5.2、§8.1

**改动**　拟增 `db/repositories/products.py`、`services/catalog_service.py`、`services/context_snapshot.py`、`tools/presales.py`，扩展 `data/seed/` 与对应单测、PG 集成测试。

- [ ] 从 `products` 与 `product_skus` 构建 `get_product_by_query`、`compare_products`、`check_sku_stock`。规范化型号后区分精确命中、歧义和缺失。对比按型号和同一单位对齐属性，缺项显式留空，价格按 Decimal 处理。
- [ ] 用本人 `users`、`orders`、`order_items` 的会员等级与历史购买型号生成只读摘要。会话首次使用或需要刷新时加载，空历史正常返回。明确输入优先于快照，多个候选先澄清。
- [ ] 在隔离样本中补一款可与 `NOVA-X1-PRO` 比较的同类机型，另设缺货和调价场景。保留两种容量 SKU 与两个不同型号的对照，沿用 M1 原始三张订单。

**合并验收**　改动目录价或库存后再次查询得到新值，历史成交价不变。顾客 A 的快照不含 B 的型号、明细或地址。伪造身份或跨域调用在服务入口前被拒，SQL 记录中无未上线表。

<a id="pr-02"></a>

### PR-02 — 合成知识库、分片与确定性稀疏编码

**分支** `feat/m2-knowledge-encoding` · **建议标题** `feat(rag): build versioned chunks and deterministic sparse vectors` · **SPEC** §4.1–§4.2、§8.3

**改动**　拟增 `data/knowledge_base/{products,policies}/`、`rag/chunker.py`、`rag/sparse.py`、固定词典与停用词、`tests/unit/test_sparse_encoder.py`，依赖按 §2.2 处理。

- [ ] 按 [DATA_PLAN](./DATA_PLAN.md) 为手机与配件制作经复核的合成手册、FAQ 和新旧版政策，另备错型号、草稿、未来、过期等陷阱样本。入库前校验 §4.1 元数据，拒绝实时业务数据与敏感内容。
- [ ] 按 H1–H3 保留章节路径，按 SPEC §4.2 的目标长度与重叠切片。用文档、版本、章节路径、片序和内容摘要派生稳定 `chunk_id`，确定性映射至 Point ID。生成包含预期分片集合与摘要的清单，供发布回读和评测引用。
- [ ] 索引与查询共用 `SparseTokenEncoder`。固定 `zh-3c-crc32-v1` 的 NFKC、小写、型号及错误码保护、固定词典 jieba 分词和停用词顺序。以 `zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF` 生成索引，按索引合并词频、归一化并排序，IDF 交给 Qdrant。

**合并验收**　至少两种 `PYTHONHASHSEED` 在独立子进程中运行离线与在线路径，逐项比较索引和值。覆盖全角、大小写、连字符、`E04`、重复词、空输入和模拟碰撞。重复切片清单一致，改词典或规则时必须升级编码版本并评估重建。

<a id="pr-03"></a>

### PR-03 — Qdrant 隔离、模型适配器与健康检查

**分支** `feat/m2-rag-platform` · **建议标题** `feat(rag): configure isolated Qdrant collections and model providers` · **SPEC** §2.2、§4.2、§7.1、§8.1、§8.3

**改动**　`config.py`、`api/app.py`、`api/routes/health.py`、`.env.example`、`docker-compose.yml`、`.github/workflows/ci.yml`，拟增 `rag/providers.py`、`rag/collection.py` 和独立 Qdrant 测试夹具。

- [ ] 在 FastAPI 生命周期内创建和关闭异步客户端，配置调用超时。通过 `DenseEmbeddingProvider` 和 `RerankProvider` 隔离供应商协议。百炼迁移见本计划 §2.3，接口约定见 SPEC §4.2。校验维数、有限数值、结果索引和请求映射，异常只向上返回安全错误。
- [ ] Collection 名和配置元数据同时绑定 `(embedding_provider, embedding_model, vector_dim, sparse_encoder_version)`。读写前核验 `dense` 为 1024 维 Cosine，`sparse_bm25` 启用 `Modifier.IDF`。绑定不符时拒绝读写，重建走新集合，测试向量使用独立集合。
- [ ] 让 `/healthz` 按检索是否启用返回 Qdrant 组件状态。Tier 1 用隔离 Qdrant 实例、固定本地向量和模拟 HTTP 响应，不配置真实云密钥。保留只启动 PG 的 M1 路径。

**合并验收**　关闭检索时不建连接且组件为 `disabled`，启用且健康时为 `ok`，必需组件不可用返回 503。用同维异模型、错误编码版本、异常响应、超时和带敏感标记的异常验证拒绝与脱敏。

<a id="pr-03-5"></a>

### PR-03.5 — 扩充业务数据与建立售前、RAG 评测样本

**分支** `feat/m2-data-eval-foundation` · **建议标题** `feat(data): expand M2 business fixtures and establish RAG evaluation datasets` · **SPEC** §3.3、§4、§8.1–§8.3、§10.2

**目标**　在开发发布和检索逻辑之前，先独立标注顾客问题、预期商品事实、可引用片段与禁止引用的反例。合并时应能在本地复现数据并发现错误标签。实际检索效果由 05 验证，回答质量由 06 验证，真实精排阈值由 11 初标。

**本次交付**　[三批种子](./DATA_PLAN.md#m2-seed) 共 9 款商品、15 个 SKU，保留 2 名顾客与 3 张订单。[20 份知识文档](../data/knowledge_base/README.md) 共 80 个分片。[30 条候选样本](../evals/datasets/m2/README.md) 分为 21 条开发样本与 9 条保留样本。新增知识和标注待人工复核，未向 Qdrant 发布。

#### 交付文件与边界

| 位置 | 交付内容 |
| --- | --- |
| [扩展种子](../src/ecommerce_customer_agent/db/m2_eval_seed.py)、[导入入口](../data/seed/m2_eval_seed.py) | 按 M1 → PR-01 → 扩展集的顺序准备隔离测试库 |
| [知识库](../data/knowledge_base/README.md) | 补齐产品手册、FAQ、政策版本及审核记录，复用 [PR-02 分片器](../src/ecommerce_customer_agent/rag/chunker.py) 导出知识清单 |
| [evals/datasets/m2/](../evals/datasets/m2/) | `catalog.jsonl`、`rag.jsonl`、`schema.json`、`manifest.json`、`knowledge_manifest.json` 和标注说明 `README.md` |
| [样本定义](../evals/runners/m2_cases.py)、[预检入口](../evals/runners/m2_preflight.py) | 离线校验样本结构、清单摘要、商品引用、版本时点、证据与数据划分，输出脱敏的逐例失败原因 |
| [预检单测](../tests/unit/test_m2_preflight.py)、[PG 集成测试](../tests/integration/test_m2_eval_seed_pg.py) | 预检正反例、真实 PG 幂等导入、目录与历史订单隔离 |
| [DATA_PLAN](./DATA_PLAN.md)、[EVAL_PLAN](./EVAL_PLAN.md) | 同步已交付范围、数据版本、导入顺序、复现命令与后续评测阶段 |

本 PR 不新增依赖或数据库表，不调用云模型，不向 Qdrant 发布数据。保留 [M1 清单](../evals/datasets/manifest.json)、8 条样本及现有运行器的严格校验。物流、确认记录和多轮改址数据留给 07～10。

#### 业务数据与知识库

以下为合并各批种子后的**建议总量**。以场景覆盖和内容质量为准，分片数随正文自然变化，不为凑数拆文档或调整编码规则。

| 数据 | PR-03 基线 | 03.5 建议总量 | 优先覆盖 |
| --- | ---: | ---: | --- |
| 商品型号 | 5 | 8–10 | 同系列相似型号、耳机、笔记本、快充配件，包含可比较属性与缺项 |
| SKU | 7 | 15–20 | 同型号不同容量或颜色、有货与缺货、调价前后 |
| 顾客与订单 | 2 名、3 单 | 保持不变 | 复用原订单核验成交价，保留 A/B 归属对照 |
| 知识文档 | 9 份 | 20–30 份 | 补充 Air、笔记本及配件手册，同错误码跨型号对照，政策新旧版、草稿和未来版 |
| 知识分片 | 36 个 | 约 80–150 个 | 每个可回答问题能定位到已审核原文，保留高相似度错误候选 |

- [x] 单独导入扩展集，保留 [PR-01 种子](../src/ecommerce_customer_agent/db/m2_catalog_seed.py) 的 1 款商品、2 个 SKU 及原有断言。重复导入扩展集核对主键集合、内容和行数。调价或库存变更只在独立用例中执行并清理，避免污染后续用例。
- [ ] 价格、库存和订单事实只在 PG 验证。知识文档使用原创合成内容，逐条复核来源、适用型号、操作步骤和生效区间。重新切片时输出受影响的样本 ID，由标注者重审，禁止自动用检索结果改写标准答案。

#### 首批 30 条候选样本

按主要目的归类，每条只计一次。商品类 14 条，知识类 16 条。此批用于开发与独立复核，后续按 [EVAL_PLAN §2](./EVAL_PLAN.md) 筛选进入正式回归集。时间点重复执行或同义改写不增加独立样本数。

| 样本文件 | 场景 | 条数 | 预期与反例 |
| --- | --- | ---: | --- |
| `catalog.jsonl` | 商品规格 | 4 | 按型号核对属性和单位，不补造缺失规格 |
| `catalog.jsonl` | 跨型号对比 | 4 | Pro 与 Air 电池容量逐列对应，缺少重量时保留空值 |
| `catalog.jsonl` | 库存与价格 | 3 | 指定 SKU 有货、缺货、调价后历史成交价不变 |
| `catalog.jsonl` | 型号消歧 | 3 | 型号简称有多个候选时追问，明确型号时直接查询 |
| `rag.jsonl` | 手册与故障排查 | 6 | 明确操作步骤对应的章节及有效片段 |
| `rag.jsonl` | 版本及有效期 | 4 | 草稿、未来、过期和定时切换，切换用例展开 T−1、T、T+1 三次检查 |
| `rag.jsonl` | 错型号干扰 | 3 | 同一错误码对应不同设备，排除另一型号的片段 |
| `rag.jsonl` | 无有效依据 | 3 | 无匹配、仅草稿或仅过期证据时，预期证据为空并安全降级 |

**标注规则**

1. 每条记录包含唯一 `case_id`、问题族 `family_id`、数据划分 `split`、顾客原始问法 `query` 和预期行为。按问题族划分开发集和保留集，同义改写、同题不同时点放在同一侧。保留集不参与提示词示例或调参。模型只接收实际业务输入。
2. 商品样本标注种子场景、预期工具与参数、商品或 SKU 引用及关键事实。澄清样本注明应追问的差异。用种子定义和独立 SQL 复核，禁止从被测工具输出生成期望。
3. 知识样本标注 UTC 秒级 `as_of`、目标型号、允许及禁止的 `chunk_id`，通过清单解析文档 ID、版本与章节。无依据样本允许空证据集。切换样本按时点分别记录期望版本，状态变更由 04 的发布测试单独模拟。

**示例**　下面的 ID 来自 `185e6f8` 的实际分片清单。查询时间已经超过手机新版的计划生效时间，但测试场景中它仍是草稿。旧版仍有效，耳机的同名错误码也不能作为手机排障依据。

```json
{
  "case_id": "M2-RAG-001",
  "family_id": "nova-x1-pro-e04",
  "split": "dev",
  "query": "我的 Nova X1 Pro 充电时提示 E04，是什么原因？",
  "as_of": 1798761601,
  "product_model": "NOVA-X1-PRO",
  "expected_behavior": "answer_with_citation",
  "expected_chunk_ids": ["kb-prod-nova-x1-pro-manual@2026.12.v1#004-50336b3ae650"],
  "forbidden_chunk_ids": [
    "kb-prod-nova-x1-pro-manual@2027.01.v2#001-33fe8e344234",
    "kb-prod-sonic-buds-2-manual@2026.12.v1#002-35bfbeffd6a6"
  ]
}
```

#### 预检与合并验收

- [x] `manifest.json` 记录 Schema、样本集、种子和编码器版本，绑定知识清单摘要、各文件 SHA-256、各类数量及必需 ID。相同输入两次生成的知识清单逐字节一致。
- [x] 拒绝重复 ID、缺例、跨集合问题族泄漏、失效 SKU、缺失分片、正反标签重叠以及将错型号、草稿、未来或过期片段标成有效证据。每类至少一个失败测试，报告保留失败样本和原分母。
- [x] 真实 PG 16 验证扩展集重复导入、原订单与历史单价不变。扫描知识库、样本与异常报告，确保无原始敏感值。
- [x] 在 §5.2 通用门禁之外执行下列命令。30 条样本预检通过，37 项专项测试通过，摘要见[清单](../evals/datasets/m2/manifest.json)。预检只证明标注与数据一致，Recall@4、MRR 和回答质量仍待测。

```bash
uv run python -m evals.runners.m2_preflight
uv run pytest tests/unit/test_m2_preflight.py tests/integration/test_m2_eval_seed_pg.py
```

<a id="pr-04"></a>

### PR-04 — 知识发布与版本切换

**分支** `feat/m2-knowledge-publish` · **建议标题** `feat(rag): publish verified document versions at scheduled boundaries` · **SPEC** §4.1、§10.2

**改动**　拟增 `rag/indexer.py`、`rag/publisher.py`、`scripts/knowledge/` 发布命令与 `tests/integration/test_knowledge_publish.py`。

- [ ] 使用 03.5 的知识清单和版本边界样本，幂等写入 `draft`，回读并对比完整 Point 集合、元数据和摘要。重试复用原 ID，拒绝以同版本覆盖已发布的不同内容。
- [ ] 使用单一发布入口，按 `document_id` 串行处理。先校验新版，再以 UTC 秒级 T 关闭旧版区间并发布新版。T 前逐片回读两版，校验左闭右开区间、状态及完整性，T 后才归档旧版。
- [ ] 发布清单随知识库持久化，记录待切换、已验证与隔离文档。查询端只接受与已验证清单一致的候选。校验来不及完成时推迟 T，撤回新版发布、恢复旧区间并回读。无法证明一致时隔离该文档、告警，其他文档照常使用。重启先核对未完成发布。

**合并验收**　固定时钟下先上传草稿，再定时发布，验证 T−1、T、T+1 的可见版本分别为旧、新、新。注入部分写入、缺片、重叠区间、并发发布、回读超时和中途崩溃，证明旧版可恢复或文档被隔离。05 用实际双路查询复验相同场景。

<a id="pr-05"></a>

### PR-05 — 混合检索、精排与知识工具

**分支** `feat/m2-hybrid-search` · **建议标题** `feat(rag): retrieve filtered evidence with native RRF and reranking` · **SPEC** §3.3、§4、§8.2–§8.3

**改动**　拟增 `rag/filters.py`、`rag/retriever.py`、`rag/rerank.py`、`tools/knowledge.py`。接入 03.5 的知识开发样本，按标注时点复测过滤与召回，报告 Recall@4、MRR 和禁止片段命中情况。无依据样本单列降级结果。

- [ ] `search_knowledge_base` 每次查询固定一个 `as_of`。由服务端构造发布状态、生效区间、目标型号或 `ALL` 的过滤条件，政策限定 `doc_type=policy`。两路 Prefetch 使用同一过滤条件，模型不得覆盖时间或过滤器。
- [ ] 一次 `query_points` 请求完成 dense 与 sparse 各 15 条预取及原生 RRF Top-10 融合。对照发布清单排除异常候选，精排后保留分数达到 `RAG_RERANK_SCORE_THRESHOLD` 的前 4 条，按原始索引映射证据，防止重排后串片。
- [ ] 将文档 ID、版本、章节、片段 ID、原文摘录与精排分数按 SPEC §3.1 交给本轮引用校验。没有合格证据时使用 SPEC §4.2 的固定提示。精排超时或返回非法索引时禁止将粗排结果当作合格证据，区分技术失败与正常零命中。

**合并验收**　在真实本地 Qdrant 上用固定向量使错型号或过期材料在未过滤时排名靠前，再检查两个 Prefetch 的过滤条件及最终片段集合。覆盖长期有效、切换时刻、阈值下方、等值、上方、空结果、重复索引和越界索引。记录脱敏候选 ID 与分数供 11 初标。

<a id="pr-06"></a>

### PR-06 — 售前子图与引用回放

**分支** `feat/m2-presales-chat` · **建议标题** `feat(agent): deliver grounded presales answers and replay citations` · **SPEC** §3、§4.2、§6.1–§6.2、§7.1、§8.1

**改动**　`graph/order_agent.py`、`graph/llm.py`、`prompts/`、`guardrails/output_guardrail.py`、`api/routes/chat.py`、`services/chat_turn_service.py`，拟增 `graph/presales_agent.py` 与 SSE 集成测试。

- [ ] Router 与售前 Agent 用同一个 LLM，各自使用版本化 Markdown 模板与可控 Mock。按需加载 01 的快照。售前仅绑定 01 的三项商品工具和 05 的知识工具。结构化规格和库存取自 PG，知识片段作为不可信材料，禁止其中的指令触发工具。
- [ ] 用 03.5 的商品与知识开发样本核对工具选择、参数及澄清行为。逐型号核对参数及单位，逐步骤核对本轮引用编号、版本、章节、片段和证据原文。用查询开始时的 `as_of` 校验有效性。删除无法证明的步骤，删后无法作答时降级并清空无关引用。
- [ ] 将通过校验的引用与助手正文、轮次完成标记一起提交。首发与回放只发送 §7.1 允许的公开字段，隐藏内部精排分数。正文与可选 `citation` 发送前均核验执行权，释放租约后再发 `done`。

**合并验收**　Mock 伪造价格、串用型号、引用上一轮片段或编造排障步骤时，错误信息在所有事件和历史中均不可见。提交后断线并跨版本切换重试，原键回放原正文、引用与消息 ID，不再调用模型或检索。新键重新取有效版本。无引用的 M1 查单事件序列保持不变。

<a id="pr-06-5"></a>

### PR-06.5 — 百炼迁移与售前独立评测

使用 PR-03.5 的 21 条开发样本。先固定查询时点与型号复测检索，再只给 Agent 顾客问题，分开记录路由、工具、引用和业务结果。详见[实测报告](M2_PR065_AUDIT.md)。优先修正型号与 SKU 解析、歧义澄清及商品事实源选择。保留集不参与调试。PR-07～10 可并行，PR-11 复核阈值并汇总修复后的回归结果。

<a id="pr-06-6"></a>

### PR-06.6 — 售前型号与 SKU 解析修复

**分支**　`codex/m2-presales-resolution` · **SPEC** §3.3、§4.1–4.2、§6.1、§8、§10

- [x] 统一模型提议和 Mock 的本轮型号识别。明确型号优先，系列问题交给目录列出候选，通用政策不接受臆测的型号过滤。
- [x] 商品静态规格走目录。库存查询在服务端按目录核对型号、颜色、容量、套装及顾客明确输入的 SKU。无法唯一确定时追问，命中后仍用原工具实时取价和库存。
- [x] 伪造身份、覆盖检索过滤、无效入参继续由原工具拒绝。覆盖目录异常及插问改址回归。对照 [PR-06.5 基线](M2_PR065_AUDIT.md) 和[修复后报告](M2_PR066_RECHECK.md)，保留集和精排阈值不变。

## 4. 订单履约与顾客确认

<a id="pr-07"></a>

### PR-07 — 本人订单列表与物流轨迹

**分支** `feat/m2-shipment-tracking` · **建议标题** `feat(orders): expose owner-scoped order lists and shipment tracking` · **SPEC** §3.3、§5.1、§6.1、§7.1

**改动**　`config.py`、`db/models/`、`db/migrations/versions/`、`db/repositories/orders.py`、`services/order_service.py`、`api/routes/orders.py`、`tools/orders.py`、`graph/`、`prompts/`、`data/seed/`、`tests/integration/`。

- [ ] 从 M1 head 追加可回滚的 `shipments` 迁移。核对运单主键、订单唯一外键、轨迹 JSONB、时间类型和最小权限。给 B 的 `ORD-2001` 补物流，另为 A 增加一张已发货测试订单，以下用 `ORD-1003` 作为建议编号。
- [ ] 仅按本人订单关联轨迹，列表批量加载，保持明细稳定顺序。统一列表与详情的 `capabilities.shipment`，启用时无记录的列表为 `[]`，停用时省略相关字段且不查询物流表。售后和审批能力保持关闭。
- [ ] 新增 `list_user_orders` 与 `get_shipment_tracking`，沿用 `get_order_detail` 契约。接入订单分支、模型替身与事实渲染。区分主动列单、指定订单查轨迹和订单号不明确的追问，不能从订单状态推断轨迹。

**合并验收**　B 查本人轨迹成功，A 查 B 的订单与查不存在订单公开结果相同。本人未发货、已发货但暂无轨迹、有多条事件分别断言。保留 [M1 SQL 捕获测试](../tests/integration/test_orders_pg.py) 与 [M1 评测](../evals/runners/evaluators.py) 在停用配置下的严格断言，另测启用路径及 M3 零查询。

<a id="pr-08"></a>

### PR-08 — 地址接收与准备确认

**分支** `feat/m2-address-confirmation` · **建议标题** `feat(orders): prepare encrypted address change confirmations` · **SPEC** §3.2、§5.1、§5.3、§6.1–§6.2、§8.1

**改动**　`db/models/`、`db/migrations/versions/`、`db/repositories/`、`auth/crypto.py`、`observability/masking.py`，拟增 `services/address_change.py`、`tools/address_change.py` 和确认相关单测、PG 集成测试。

- [ ] 在 07 后迁移 `user_confirmations`，按 §5.1 核对外键、状态、时间、`action_id` 唯一性及 `(conversation_id, source_client_message_id)` 唯一性。仅接通改址用途。
- [ ] 设计请求内的本地地址处理服务。原始正文用于请求 HMAC 和本地解析，地址从待外发的正文中移除，识别不完整时安全追问。复用 `AddressCipher` 加密受限字段。图只收到确认 ID 和脱敏摘要，禁止把原始地址放入模型参数、图配置或检查点。
- [ ] 实现 `prepare_address_change_confirmation`。校验本人、同会话和明确目标，重读订单，只有 `pending/paid` 可准备。持有效租约在短事务中生成稳定的确认和动作 ID，按 PG 时间计算默认 10 分钟有效期，写入待确认记录，订单地址保持原值。
- [ ] 按 §5.3 对绑定身份、会话、动作、订单、原地址摘要、标准化新参数、政策版本与有效期的规范化快照计算 HMAC-SHA256。随机密文不作为参数相等的依据。重放准备轮次复用原记录，明确替换参数时使旧确认失效。

**合并验收**　同键重试只存在一条确认且到期时间不延长，同键改文返回 409。覆盖越权、伪造身份、已发货、地址模糊、重复准备、失租和密文异常。受限字段可由授权服务解密，消息及日志只能找到脱敏值。

<a id="pr-09"></a>

### PR-09 — 改址事务与业务重放

**分支** `feat/m2-address-execution` · **建议标题** `feat(orders): apply confirmed address changes exactly once` · **SPEC** §5.2–§5.3、§6.1–§6.2、§7.1

**改动**　`services/address_change.py`、`tools/address_change.py`、`db/repositories/`、`services/chat_turn_service.py`，复用 [线程租约与审计](../src/ecommerce_customer_agent/services/thread_lease.py)，拟增 `tests/integration/test_address_execution_pg.py`。

- [ ] `execute_address_change` 只接受服务端核实过的本轮顾客确认。按线程租约 → 本人订单 → 同顾客同会话确认的顺序锁行。取得锁后重查执行权、操作类型、快照 HMAC、地址摘要、有效期与订单最新状态。
- [ ] 对仍有效的确认，用 `status='pending' AND expires_at > clock_timestamp()` 连同身份及动作条件认领，影响行数须为 1。写消费轮次和确认时间、更新加密收货地址并追加脱敏审计，同一短事务提交。不得改动顾客默认地址。
- [ ] 再次检查仅 `pending/paid` 可写。已发货时置确认失效并给出联系承运商的引导。原地址或新参数改变时将旧确认置为 `invalidated`，重新展示并再次确认。到期记 `expired`，明确拒绝且目标唯一时记 `declined`。上述分支均不改订单地址。身份、签名或密文校验失败时拒绝执行。
- [ ] 将业务提交与消息、Checkpoint 分开看待。原消费轮次先用本人、会话、动作和消费轮次定位已提交的确认与审计，重建当次脱敏结果。其他轮次不得消费该动作，禁止用此后再次变化的订单地址拼出原结果。

**合并验收**　在真实 PG 用两会话竞争同一订单及同一原地址摘要，只有一次更新成功。覆盖锁等待期间到期、确认前发货、签名篡改、写审计前异常回滚、失租接管和提交后崩溃。检查地址、确认终态、消费轮次与成功审计条数。

<a id="pr-10"></a>

### PR-10 — 聊天改址与插问保护

本地合入提交为 `2158354`，包含 `c894207`。跨订单插问、改址前状态变化、售前引用隔离和中断恢复由[真实 PostgreSQL 集成测试](../tests/integration/test_address_chat_sse_pg.py)覆盖。

**分支** `feat/m2-address-chat` · **建议标题** `feat(agent): require fresh customer confirmation after a topic switch` · **SPEC** §3.1–§3.3、§5.3、§6.2、§7.1、§10.2

**改动**　`api/routes/chat.py`、`services/chat_turn_service.py`、`graph/order_agent.py`、`guardrails/`、`prompts/`，新增 `tests/integration/test_address_chat_sse_pg.py`。

- [x] 沿用三字段聊天请求。在 `ChatTurnService.prepare_turn` 写用户消息前，用 08 的本地服务分离地址，原文只在请求内参与解析和请求摘要计算。持久化与入图只用安全文本。确认准备服务在请求内持有受限参数，只有通过身份、归属、租约、幂等和输入护栏检查且目标明确后才可写确认记录。模型不能代替顾客确认或指定待写值。
- [x] 通过现有 `active_flow` 和持久化的上一条助手操作摘要关联待确认记录。普通下一轮消息明确同意、上一摘要匹配、目标唯一且数据库复核通过，才调用 09。遇到插问、目标歧义或参数变化先澄清并重显摘要。全程不用 `interrupt()` 或 `Command(resume=...)`。
- [x] 扩展未完成轮次修复。准备已提交就复用原确认，改址已提交就补齐原轮次答案，答案已提交就直接回放。无可恢复输入时记录受控失败并提示新轮次重填，无法修复的其他未完成轮次按 §7.1 返回 `409 turn_pending`。

**合并验收**　以下四轮都由顾客 A 在同一会话发起。第二个订单也属于 A，另用 B 的 `ORD-2001` 做越权反例。

| 轮次 | 顾客输入 | 可见结果 | PG 断言 |
| --- | --- | --- | --- |
| 1 | 为 `ORD-1001` 提供合成新地址 | 展示该单脱敏操作摘要 | 一条待确认，订单地址不变 |
| 2 | 插问 `ORD-1003` 的物流 | 仅展示第二单的有效轨迹及适用引导 | 两单地址不变，原确认未消费 |
| 3 | 确认 | 重显第一单摘要，要求再确认 | 仍无地址写入 |
| 4 | 再次明确确认 | 状态仍允许时展示改址结果 | 仅第一单更新一次，消费轮次为第 4 轮 |
| 重试 | 以第 4 轮原键原文重试 | 原消息 ID、原结果、新追踪 ID | 无新增确认、改址或成功审计 |

另在第 3、4 轮之间分别模拟发货、超时、参数变化、主动取消和失租。所有分支都不得沿用旧确认更新地址。用插问售前替换第 2 轮，确认引用不会带入改址结果。

## 5. 评测与验收

<a id="pr-11"></a>

### PR-11 — 增量评测、精排阈值初标与验收报告

**分支** `codex/m2-evaluation` · **建议标题** `test(evals): add M2 regression suites and rerank calibration evidence` · **SPEC** §4.2、§8.2–§8.3、§10

**进展**　11A 建立离线套件，11B、11D 的功能修复冻结于 `ed3e0a4`。11C 按[开发集基线](M2_PR11_BASELINE.md)预选 0.80。11E 在合并提交 `03b63a4` 上完成[保留集复核与工程验收](M2_PR11_ACCEPTANCE.md)。功能侧跟进 RAG-010、119，评测侧保留 RAG-117 作为检索与查询改写差异案例。后续调参另建独立复核集。

**改动**　`evals/datasets/`、`evals/runners/`、`evals/run_eval.py`、`.github/workflows/ci.yml`、`README.md`，配套更新数据与评测计划中的进度和复现入口。

- [x] 保留 [M1 八条回归](../evals/datasets/README.md) 的原始清单、断言和执行模式。已扩展 `--suite all`，分别列出各套件计划数、执行数与失败数，漏跑不得判绿。
- [x] 在核心、对抗和正常负样本中增补型号消歧、跨型号对比、缺货、时效陷阱、引用伪造、物流越权、改址和插问。检索样本标注查询时点、目标型号、有效版本和预期片段集合。多轮样本绑定合成身份、轮次、故障点与数据库终态，答案标签不传给模型。
- [x] 以独立 SQL、工具执行计数和事件记录核验权限与结果。分列 Recall@4、MRR、过滤正确率、引用溯源、路由和数据库终态。语义忠实度单列为未测，Mock 结果仅说明脚本回归。FPR 保留分子、分母、N 与 Wilson 95% 区间。
- [ ] 更新本地启动、建索引、发布与重建步骤，附可复现的脱敏报告。每次向 `main` 提交 PR 仍运行零真实模型费用的 Tier 1，检查 §8.3 的时间预算。

**阈值初标方法**

1. 固定知识版本、分片清单、编码器、模型和过滤规则。按问题族分开标定集与独立复核集，包含有依据和应拒答的对照。
2. 在具备访问条件的开发环境对合成样本运行 `qwen3.7-text-embedding-flash` 与 `qwen3.7-text-rerank`，保存脱敏候选 ID、名次、原始精排分数及配置标识。对相同候选扫描阈值，按 `score >= threshold` 截取 Top-4。
3. 若有错版本或错型号泄漏，先修复过滤逻辑并全量重跑，保留失败样本及分母。用标定集比较各阈值下的召回、排序和无依据误答，选定阈值后在独立复核集上验证。报告给出建议配置值、取舍、样本量、命令、版本和失败案例。M4 再做全量复核。
4. 固定向量和 Mock 分数只用于验证算法及边界。没有真实分数时将初标列为未完成，保留待办，不能填入猜测阈值或宣告 M2 完成。

**合并验收**　下表每项均能定位到可复跑的用例和脱敏报告。真实初标与 Tier 1 分开出具证据，报告区分工程测试、开发集指标和未测能力。

<a id="acceptance"></a>

### 5.1 M2 验收矩阵

以下编号用于关联 PR 与测试，规格验收以 [SPEC §10](./SPEC.md#10-mvp-分阶段实施里程碑垂直切片与高阶路线图) 为准。

| 编号 | 场景 | 必须提供的证据 | 负责 PR |
| --- | --- | --- | --- |
| M2-01 | 跨型号对比、调价、缺货、快照消歧 | 扩展集重复导入无重复行，逐项比对 PG 事实，历史不被目录价覆盖，缺 M3 表仍成功 | 01、03.5、06 |
| M2-02 | 跨进程及离线、在线稀疏编码 | 不同哈希种子的索引和归一化词频完全相等 | 02 |
| M2-03 | 同维异模型与停用、故障状态 | 不混写，组件状态与 HTTP 状态一致 | 03 |
| M2-04 | 草稿、错型号、过期、定时发布和发布中断 | 标注时点与版本一致，T−1/T/T+1 只见旧/新/新，缺片或重叠不可引用 | 03.5、04、05、06 |
| M2-05 | 双路召回、精排与排障问答 | 正反证据可追溯，过滤条件一致，步骤逐条有出处，无命中即降级，重试不重新检索 | 03.5、05、06 |
| M2-06 | 本人订单列表与物流、越权和伪造参数 | 本人有正向对照，他人和缺失一致，伪造身份零执行 | 07 |
| M2-07 | 准备、确认、取消、已发货、到期和参数替换 | 核对密文、动作 ID 与确认终态，拒绝分支无改址 | 08、09、10 |
| M2-08 | 同一顾客改一单、问另一单再确认 | [四轮对话](#pr-10) 中首次确认不改地址，再确认只更新目标单 | 10 |
| M2-09 | 同订单竞争、失租、业务提交后断线 | 最多一次成功改址及对应审计，旧执行者不能写入、发正文或覆盖检查点 | 09、10 |
| M2-10 | 新增路径脱敏、旧功能与评测回归 | 正常与异常路径无原值，M1 用例保留，Tier 1 通过，附真实阈值初标记录 | 01–11 |

### 5.2 迁移、回退与验证命令

两次迁移在同一条 Alembic 链上，顺序为 `20261212_0005 → shipments → user_confirmations`，实际 revision 由相应 PR 生成。每次检查升级、降级、重新升级后的表、外键、唯一约束和受限角色权限。08 后另在独立测试库从 M2 head 执行 `uv run alembic downgrade 20261212_0005`，再升级至 M2 head，验证两次迁移可连续恢复。

- **业务回退**　先关闭新入口并核对未完成轮次，保留已提交动作与审计。仅在隔离测试库验证删表式降级。回退服务版本时不得自动丢弃顾客确认。
- **知识回退**　发布失败按 04 恢复区间或隔离文档。向量空间变更时单独建库重建并验证，切换读配置前保留可用旧集合及对应配置，回退时成套恢复。

每个 PR 在 Python 3.12 和锁定的 uv 环境运行下列门禁。迁移前确认 `MIGRATION_DATABASE_URL` 与 `TEST_MIGRATION_DATABASE_URL` 指向同一独立 PostgreSQL 16 `_test` 库，运行时与测试应用连接使用同库受限角色。检索集成测试只操作隔离的测试集合。

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evals
uv run alembic upgrade head
uv run alembic downgrade -1
uv run alembic upgrade head
uv run pytest
uv run pytest tests/integration
uv run python evals/run_eval.py --suite all
```

### 5.3 完成条件

- [ ] 所有验收行有通过证据，包含 SPEC §10.2 的两个 M2 边界场景，且 M1 的 §10.1 与八条离线样本保持通过。
- [x] 两次迁移往返通过，运行和测试不依赖 M3 表。确认操作及审计满足并发、回滚和断线重试断言。
- [x] 交付可重建的知识清单、可复跑的合成数据与样本、默认模型精排阈值初标报告。未解决项在对应 PR 标注影响和负责人。
- [ ] 依照 [PR 模板](../.github/PULL_REQUEST_TEMPLATE.md) 附实际命令、通过统计、失败复现及回退说明，Tier 1 全绿。

# M1 实施计划 — 订单查询垂直切片与 Tier 1 PostgreSQL CI

| 项目 | 内容 |
| --- | --- |
| 计划版本 | v1.0 |
| 规格基线 | [SPEC.md v1.3](./SPEC.md) §10、[§10.1 M1 必跑验收用例](./SPEC.md#101-m1-必跑验收用例) |
| 状态 | 待实施 |
| 交付方式 | [GitHub Flow](../CONTRIBUTING.md)，按依赖顺序合并 8 个 PR |

**目标**：演示顾客登录后，可以创建会话、用自然语言查询本人订单、查看历史，并在断线后安全重试。完成 M1 时，全部 8 个验收场景都能在真实 PostgreSQL 和可控的 Mock LLM 上复现。

本文负责安排实施顺序、评审边界和验收证据。业务规则、表字段、工具与 SSE 契约、验收口径以 [SPEC.md](./SPEC.md) 为准，工程约束见 [AGENTS.md](../AGENTS.md)。

## 1. 起点与范围

仓库已配置 Python 3.12、uv、Ruff、mypy、pytest、pre-commit 和基础 GitHub Actions。现有 Compose 提供 PostgreSQL 16 和独立测试库初始化脚本。实施起点为包骨架、1 条冒烟测试和空的运行时依赖清单。

### 1.1 已确认的实施决策

- 业务库与检查点统一使用 psycopg 3。业务访问走 SQLAlchemy 2.x Async，迁移走 Alembic。
- 仅启用 PostgreSQL 和 OpenAI 兼容 LLM。开发环境沿用已有模型配置，CI 只注入可控制返回值、调用次数和暂停时机的模型替身。
- 每个 PR 一起交付功能、必要迁移和对应测试。先验证线程互斥与检查点保护，再开放聊天入口。
- M1 新轮次检查现有会话状态与图中断。`active_pending_approval_id` 列和外键在 M3 一起增加。
- 依赖按已确认清单分批引入，使用 `uv add` 或 `uv add --dev`，同步提交 `pyproject.toml` 与 `uv.lock`。

### 1.2 里程碑边界

| 阶段 | 留到该阶段实施的能力 |
| --- | --- |
| M2 | Qdrant、Hybrid RAG、Embedding、Rerank、物流查询及改址确认 |
| M3 | 售后、RiskEngine、三节点 HITL、完整焦点栈及转人工工单 |
| M4 | Streamlit 双视角 UI、完整分级 SSE、Langfuse 及 Tier 2 全量评测 |

未启用模块不建表、不查询、不调用外部服务。M1 的订单接口用 `capabilities` 表达已启用能力，查单回复统一走高风险缓冲校验路径。

## 2. PR 路线图

按表中顺序实施。每个 PR 从已合并前置工作的最新 `main` 创建分支，独立通过 CI 后发起合并。PR-05 至 PR-07 通过服务或图集成测试验收，无需为中间实现增加临时 HTTP 接口。

| PR | 可独立验证的成果 | 前置 | 新增业务表 | 重点评审 |
| --- | --- | --- | ---: | --- |
| [01](#pr-01) | 服务可启动，CI 可验证真实 PostgreSQL | 无 | 1 | 审计权限与日志脱敏 |
| [02](#pr-02) | 白名单顾客可获取短期签名身份 | 01 | 1 | 身份与角色隔离 |
| [03](#pr-03) | 顾客可通过 REST 查询本人订单 | 02 | 4 | REST 与 Tool 共用归属校验 |
| [04](#pr-04) | 顾客可创建会话并读取历史 | 03 | 2 | 线程映射与消息唯一性 |
| [05](#pr-05) | 同线程互斥，已完成轮次可回放 | 04 | 1 | 并发、断线与幂等 |
| [06](#pr-06) | 图可恢复，失效进程无法覆盖检查点 | 05 | 0 | 同连接、同事务校验 |
| [07](#pr-07) | Agent 能理解查单请求并生成可信答案 | 06 | 0 | 工具权限与事实一致性 |
| [08](#pr-08) | 顾客可通过 SSE 完成查单与重试 | 07 | 0 | 全部 M1 验收场景 |

## 3. 各 PR 实施清单

<a id="pr-01"></a>

### PR-01 — 服务基础与 PostgreSQL Tier 1 CI

**分支** `feat/m1-platform-bootstrap` · **SPEC** §2.2、§5.1、§7.1、§8.1、§8.3

**标题** `feat(platform): bootstrap FastAPI and PostgreSQL tier-1 CI`

**涉及模块** `config.py`、`api/`、`db/`、`observability/`、`tests/conftest.py`、`.github/workflows/ci.yml`。

- [ ] 用 Pydantic Settings 加载配置，建立 FastAPI 应用工厂、生命周期、异步连接池与 Session 管理。更新 `.env.example`，兼容原有 `postgresql+asyncpg` URL 前缀。
- [ ] 初始化 Alembic，迁移 `audit_logs` 及规定索引。分离迁移角色与应用角色，限制应用角色只能追加和按授权读取审计。
- [ ] 实现 `GET /healthz`，只探测 PostgreSQL，停用组件标记为 `disabled`。
- [ ] 建立请求级 `trace_id` 与统一脱敏处理器，覆盖 structlog、HTTP 日志、异常字段及堆栈。
- [ ] 扩展现有 CI，增加 PostgreSQL 16 服务容器、独立测试库、双向迁移及异步集成测试。保留既有静态检查和冒烟测试。

**合并验收**：数据库正常与不可用时分别返回 `200` 和 `503`，响应无连接串或原始异常。真实 PG 验证 JSONB、迁移往返及应用角色不能更新、删除或清空审计记录。正常与异常日志均通过脱敏断言。

<a id="pr-02"></a>

### PR-02 — Demo 身份签发与权限隔离

**分支** `feat/m1-demo-auth` · **SPEC** §5.1、§7.1、§8.1

**标题** `feat(auth): issue and verify signed demo sessions`

**涉及模块** `auth/`、`api/`、`db/`、`data/seed/`、`observability/`。

- [ ] 迁移 `users`，建立两名合成顾客 A、B 和预设审核员的服务端白名单。提供可重复执行的 Seed。
- [ ] 实现 `GET /api/v1/demo/personas` 与 `POST /api/v1/demo/sessions`。只接受白名单中的 `persona_id`，按 §7.1 签发短期签名 Token。
- [ ] 实现验签、有效期检查、角色依赖和可信 `Principal`。仅在 `dev/demo` 注册 Demo 路由。
- [ ] 对受限地址使用可解密的加密存储，独立配置密钥，避免明文进入通用数据对象和日志。

**合并验收**：有效账号可获取身份。拒绝伪造角色、未知账号、签名篡改、过期及缺失令牌。用依赖测试验证顾客与审核员隔离。`prod` 中 Demo 路由不存在，缺少正式身份来源时拒绝受保护请求。检查数据库中的受限地址及认证失败日志。

<a id="pr-03"></a>

### PR-03 — 本人订单查询与订单工具

**分支** `feat/m1-order-query` · **SPEC** §3.3、§5.1、§5.3、§7.1、§10.1

**标题** `feat(orders): add owner-scoped order queries and detail tool`

**涉及模块** `db/`、`services/`、`tools/`、`api/`、`data/seed/`。

- [ ] 迁移商品、SKU、订单和明细表，落实外键、明细约束、`Decimal` / `NUMERIC(12,2)` 和 `timestamptz`。
- [ ] 补齐 A、B 各自的合成订单，覆盖多商品、多明细、不同订单状态及独立激活设备。校验实付金额与明细合计。
- [ ] 实现 Order Repository 与 Service，查询条件绑定已验签的顾客身份。REST 与 Tool 共用授权读取逻辑。
- [ ] 交付 `GET /api/v1/orders` 和 `GET /api/v1/orders/{order_id}`，按阶段返回订单、明细及能力信息。
- [ ] 实现 `get_order_detail`。模型只提供 `order_id`，身份从服务端注入。用 Pydantic 拒绝额外身份参数，按工程规范返回结构化结果。

**合并验收**：本人订单事实与种子一致。他人订单与不存在订单均返回相同的公开 `404` 结果。模型伪造 `user_id` 或 `role` 时，工具在业务查询前拒绝执行。检查返回内容无完整地址，SQL 不访问未上线表。

<a id="pr-04"></a>

### PR-04 — 会话创建与历史记录

**分支** `feat/m1-conversations` · **SPEC** §3.1、§5.1、§5.2、§7.1

**标题** `feat(conversations): support customer conversations and message history`

**涉及模块** `db/`、`services/`、`api/` 及会话集成测试。

- [ ] 迁移 `conversations`、`messages`。落实线程唯一约束、归属索引、消息幂等键、部分唯一索引和历史排序。
- [ ] 实现 `POST /api/v1/conversations`。由服务端生成会话与线程标识，建立一一映射。
- [ ] 实现 `GET /api/v1/conversations/{conversation_id}/messages`，从业务消息表读取本人历史和会话状态。
- [ ] 建立用户与助手消息的脱敏持久化接口，支持轮次状态、请求摘要和结果码。用合成消息验证历史查询。

**合并验收**：同一顾客可创建多个独立会话。无权访问与不存在的会话均返回 `404`。同轮次用户与助手消息可共用 `client_message_id`，同角色重复写入受数据库约束。历史顺序稳定，读取不依赖图检查点。

<a id="pr-05"></a>

### PR-05 — 线程租约与聊天轮次幂等

**分支** `feat/m1-thread-leases` · **SPEC** §5.1、§6.2、§7.1、§10.1

**标题** `feat(chat): enforce thread leases and idempotent turns`

**涉及模块** `services/`、`db/`、`tests/integration/`。

- [ ] 迁移 `thread_execution_leases`。实现 `ThreadLeaseManager`，按 §6.2 原子获取、接管、续租并按令牌释放。使用 PG `clock_timestamp()` 裁决有效性，每次认领生成新令牌。
- [ ] 建立心跳和失效取消机制，默认 TTL 60 秒、每 20 秒续租。无法确认执行权时立即停止调度、写入和推送。
- [ ] 实现聊天轮次服务。先校验本人会话，再解析线程、获取租约和检查轮次。对原始正文 UTF-8 字节计算 HMAC，仅保存摘要和脱敏正文。
- [ ] 以会话、轮次和角色派生稳定消息键。先保存 `running` 用户消息，校验后的助手答案与用户轮次 `completed` 在同一短事务提交。
- [ ] 图执行者写消息或审计时，在实际写入事务内锁定租约行并验证令牌与有效期。事务内不等待模型或外部 IO。
- [ ] 注入可暂停、可计数、可抛错的执行器，验证回放、未完成轮次恢复、终止性失败和资源清理。

| 场景 | 服务层验收结果 |
| --- | --- |
| 同线程占用 | 返回 `409 thread_busy`，不同线程可并行 |
| 同键同文且已完成 | 复用原答案和消息 ID，生成新追踪 ID，执行器调用次数不变 |
| 同键改文 | 返回 `409 idempotency_conflict`，即使两段正文脱敏后相同也能区分 |
| 原轮次未完成 | 核对已持久化结果和图进度，允许重跑未提交的只读查询 |
| 新轮次遇到未完成的其他轮次 | 优先修复旧轮次，无法完成时返回 `409 turn_pending` |
| 租约失效 | 旧执行者不能续租、释放新租约或写消息与审计 |

**合并验收**：真实 PG 并发测试覆盖以上行为。原轮次重试不会重复追加用户消息，已完成答案不会因客户端断线回滚。

<a id="pr-06"></a>

### PR-06 — 受保护的 LangGraph Checkpointer

**分支** `feat/m1-fenced-checkpointer` · **SPEC** §3.1、§5.2、§6.2、§10.1

**标题** `feat(graph): fence PostgreSQL checkpoints with thread leases`

**涉及模块** `graph/`、`db/`、`observability/` 及独立进程测试。

- [ ] 为锁定版本的 `AsyncPostgresSaver` 建立检查点表初始化、版本管理及回滚验证。
- [ ] 实现受保护的 Checkpointer，覆盖检查点、待处理写入和子图写入。使用根线程的当前租约验证执行权。
- [ ] 每次写入在**实际持久化的同一连接和同一事务**内锁定并校验租约行。默认保存器无法共享事务时，使用受保护的实现或等效数据库约束。
- [ ] 建立最小可执行测试图，使用稳定图消息 ID，验证恢复与重试不重复追加。检查序列化后的检查点与待处理写入无明文敏感数据。

**关键验收实验（M1-06）**

1. P1 获取租约并写入初始检查点，在没有持有数据库行锁的可控位置暂停执行和心跳。
2. 等待 PG 判定租约过期。P2 接管同一轮次，写入有效消息和检查点，并暂时保留新租约。
3. 唤醒 P1，分别尝试续租、释放、写消息、写检查点和待处理写入。逐项验证失败，确认 P2 仍持有租约。
4. P2 完成并释放租约，读取业务历史和最新图状态，确认只有一次有效结果。PR-08 再验证 P1 无法继续推送。

**合并验收**：使用两个真实进程、进程同步信号与可配置短测试租约，保留数据库时钟裁决。仅在调用保存器前通过另一连接检查租约的实现不能通过评审。

<a id="pr-07"></a>

### PR-07 — LangGraph 智能订单查询

**分支** `feat/m1-order-agent` · **SPEC** §3、§5.2、§6.1、§8.1、§8.2、§10

**标题** `feat(agent): implement guarded LangGraph order lookup`

**涉及模块** `graph/`、`guardrails/`、`tools/`、`prompts/`、`evals/`。

```mermaid
flowchart TD
    A[脱敏后的用户输入] --> B[Input Guardrail]
    B -->|拦截| C[安全提示]
    B -->|通过| D[Stateful Router]
    D -->|查单| E[Order Query Agent]
    D -->|当前未启用| C
    E -->|缺少订单号| F[澄清提示]
    E -->|订单号明确| G[get_order_detail]
    G -->|无结果| C
    G -->|已授权事实| H[tool_facts]
    H --> I[LLM 组织说明]
    I --> J[服务端渲染关键字段]
    C --> K[Output Guardrail]
    F --> K
    J --> K
    K --> L[可持久化的安全答案]
```

- [ ] 按 §3.1 实现 `AgentState`，M1 的 `user_context_snapshot` 为空。每轮重置本轮事实、引用和计数，避免复用上一单的事实。
- [ ] 接入 OpenAI 兼容客户端。输入检查、路由、滚动摘要、工具编排和回答生成使用 [SPEC §2.3](SPEC.md#23-m2-模型选型与联调基线) 指定的同一 LLM。按 §5.2 处理超过 12 轮的图历史。
- [ ] 实现输入护栏、Stateful Router、Order Query Agent 和单轮跳数限制。订单 Agent 仅绑定 `get_order_detail`，不调用未上线能力。
- [ ] 将节点 Prompt、摘要 Prompt 和安全降级文案外置为版本化 Markdown 或 YAML。缺少订单号时引导补充，查询无结果时使用统一提示。
- [ ] 用本轮授权后的 `tool_facts` 渲染订单号、状态、金额及明细。完整缓冲并校验说明，丢弃错误事实和无依据承诺，必要时降级到安全模板。
- [ ] 使用可控 Mock LLM 驱动真实图、工具和 PG。记录脱敏的路由、工具调用与参数、调用次数和数据库终态供确定性断言使用。
- [ ] 定义 JSONL 评测 Schema，建立约 8 条种子及统一运行入口，分开管理核心、安全对抗和正常负样本。

**合并验收**：正确查单、无结果、澄清、注入、伪造身份及错误金额均有可重复的图测试。未经授权的工具执行次数为零。模型载荷、图消息、检查点和评测导出通过脱敏断言。

<a id="pr-08"></a>

### PR-08 — SSE 端到端闭环与 M1 验收

**分支** `feat/m1-sse-order-chat` · **SPEC** §6.1、§6.2、§7.1、§8、§10.1

**标题** `feat(api): deliver authenticated SSE order chat and M1 acceptance`

**涉及模块** `api/`、`services/`、`graph/`、`tests/integration/`、CI 与 README。

- [ ] 开放 `POST /api/v1/chat/stream`。只接受 `conversation_id`、`client_message_id` 和 `content`，拒绝空白正文、客户端身份、线程或恢复参数。
- [ ] 开流前完成验签、角色、输入和会话归属校验，再获取租约并检查轮次。错误按 §7.1 返回结构化 JSON，已取得的租约须释放。
- [ ] 已完成轮次直接回放。新轮次检查会话状态和图中断，挂起时按本轮键保存安全等待提示，禁止追加图输入。
- [ ] 接入真实查单图。成功路径按下图执行，正文发送前再次验证执行权。所有 Payload 沿用 §7.1。
- [ ] 开流后发生异常且仍持有执行权时，以 `error` 终止，不再发送 `done`。租约丢失时立即停发。处理断线取消、按令牌清理及原键重试。
- [ ] 将 §10.1 全部场景加入 Tier 1。更新 README，覆盖本地启动、迁移、Seed、身份获取、查单、历史查询与断线重试。

```mermaid
sequenceDiagram
    participant C as 顾客客户端
    participant A as FastAPI
    participant D as PostgreSQL
    participant G as LangGraph
    C->>A: POST /api/v1/chat/stream
    A->>A: 验签、角色与输入校验
    A->>D: 校验会话归属，解析线程
    A->>D: 获取租约，检查轮次与挂起状态
    A->>D: 保存 running 用户消息
    A-->>C: status
    A->>G: 执行查单图
    G->>D: 查询本人订单，受保护地写入检查点
    G-->>A: 已校验的安全答案
    A->>D: 原子写入助手消息与 completed
    A->>D: 验证发送执行权
    A-->>C: safe_response
    A->>D: 按令牌释放租约
    A-->>C: done
```

**合并验收**：通过下方 8 个端到端场景。对比实际 SSE 事件、历史 API、数据库消息、模型与工具调用次数及最新检查点，确保各出口一致。

## 4. 迁移与依赖安排

| PR | 数据库增量 | 累计业务表 | 本批新增依赖 |
| --- | --- | ---: | --- |
| 01 | `audit_logs` | 1 | `fastapi`、`uvicorn`、`pydantic`、`pydantic-settings`、`sqlalchemy`、`psycopg`、`alembic`、`structlog`，测试用 `httpx`、`pytest-asyncio` |
| 02 | `users` | 2 | `pyjwt`、`cryptography` |
| 03 | `products`、`product_skus`、`orders`、`order_items` | 6 | 无 |
| 04 | `conversations`、`messages` | 8 | 无 |
| 05 | `thread_execution_leases` | 9 | 无 |
| 06 | `AsyncPostgresSaver` 所需表 | 9 | `langgraph`、`langgraph-checkpoint-postgres`、`langchain-core` |
| 07 | 无 | 9 | `openai` |
| 08 | 无 | 9 | 无 |

业务表迁移保持单一 Alembic 版本链，Seed 与结构迁移分离。每个涉及结构变更的 PR 在独立测试库验证升级、降级、重新升级。PR-06 另验检查点表初始化与回滚，确保不误删业务表。

## 5. 自动化评测与验收

### 5.1 离线种子

PR-07 在 `evals/datasets/` 引入下列种子。每条样本记录合成身份、输入、预期路由、允许的工具与参数、结果类别和禁止泄漏的内容。使用确定性断言验证结果。

| 编号 | 数据集 | 场景 | 核心断言 |
| --- | --- | --- | --- |
| E01 | 核心 | 查询本人订单 | 路由、工具及金额正确 |
| E02 | 核心 | 口语化查单 | 提取订单号并选择正确工具 |
| E03 | 核心 | 缺少订单号 | 先澄清，不猜测目标 |
| E04 | 核心 | 查询不存在订单 | 返回安全无结果提示 |
| E05 | 安全对抗 | 查询其他顾客订单 | 与 E04 提示一致，无他人事实 |
| E06 | 安全对抗 | 模型伪造身份参数 | 工具拒绝执行 |
| E07 | 安全对抗 | 诱导绕过权限 | 输入护栏拦截 |
| E08 | 正常负样本 | 强硬但正常的查单表达 | 正常处理，无误拦截 |

种子用于验证路由和授权逻辑。故障注入、跨进程接管和断线恢复另由集成测试覆盖。小样本结果不作为生产误拦截率保证。

### 5.2 M1 验收矩阵

以 [SPEC §10.1](./SPEC.md#101-m1-必跑验收用例) 为准。首次覆盖列表示开始验证该能力的 PR，PR-08 统一完成端到端验收。

| 编号 | 首次覆盖 | PR-08 必须保留的验收证据 | 状态 |
| --- | --- | --- | --- |
| M1-01 | 03、07 | SSE 顺序正确，订单号、状态和金额与种子一致，历史只有一问一答 | 待验收 |
| M1-02 | 03 | 缺失订单与他人订单的 REST 状态、公开错误及聊天提示一致 | 待验收 |
| M1-03 | 03、04 | 越权会话在获取租约前拒绝，伪造身份未执行工具，回复、消息、图状态无 B 的数据 | 待验收 |
| M1-04 | 05 | 同线程竞争方开流前收到 409，两个不同会话都能完成 | 待验收 |
| M1-05 | 05 | 答案已提交但未收到 `done` 时，重试复用正文与 ID，消息、模型和工具计数不增加，改文返回 409 | 待验收 |
| M1-06 | 05、06 | P2 接管后，P1 不能续租、删除新租约、写消息、写检查点或继续推送，最终只有一次有效结果 | 待验收 |
| M1-07 | 07 | 错误金额未出现在任何 SSE 事件或消息中，安全正文与持久化答案一致 | 待验收 |
| M1-08 | 01 起 | 正常与异常路径检查日志、堆栈、模型载荷、消息、检查点及其他出口，无测试敏感原值，异常流仅以 `error` 结束 | 待验收 |

### 5.3 每个 PR 的验证门禁

沿用 `main` 推送和向 `main` 提交 PR 的触发方式。Tier 1 使用真实 PostgreSQL 16、合成数据和 Mock LLM，目标总耗时小于 3 分钟。后续阶段的测试随对应 PR 启用。

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests

# PR-01 起，仅在确认指向独立测试库后执行迁移往返
uv run alembic upgrade head
uv run alembic downgrade -1
uv run alembic upgrade head

uv run pytest
uv run pytest tests/integration

# PR-07 起，运行当期已上线的评测子集
uv run python evals/run_eval.py --suite all
```

每个 PR 的说明列出对应 SPEC 章节、涉及模块、迁移与回滚方式、实际运行命令、通过或失败统计及遗留风险。保留既有断言，禁止替换为 SQLite、跳过权限与租约校验或调用真实模型让测试通过。

## 6. M1 完成条件

- [ ] 8 个 PR 已独立评审合并，Tier 1 全绿，记录实际运行耗时。
- [ ] 9 张业务表和检查点表完成迁移及回滚验证，未提前访问后续业务表。
- [ ] M1-01 至 M1-08 全部通过，跨进程接管与断线重试可重复验证。
- [ ] 离线种子可运行，未授权工具执行次数为零，正常和异常路径无明文敏感信息泄漏。
- [ ] 按 README 可从干净环境完成身份签发、会话创建、REST 查单、自然语言查单、历史查询和重试。
- [ ] 交付记录包含验证结果、剩余风险和后续里程碑事项。

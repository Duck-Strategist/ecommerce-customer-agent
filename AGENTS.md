# AGENTS.md — `ecommerce-customer-agent` 开发规范与红线

本文件约束开发 Agent 的实现方式、工程标准与安全红线；业务流程、话术细节、完整字段表与评测口径一律以 `docs/SPEC.md` 为准，严禁在此复读或制造第二份事实源。

## 1. Context & Source of Truth

- **项目定位**：面向 3C 数码自营电商的全栈 AI 客服 Agent，采用 LangGraph 有向状态图、Qdrant Native Hybrid RAG、PostgreSQL 强事务与独立 Streamlit 双视角前端。
- **唯一事实来源**：[`docs/SPEC.md`](docs/SPEC.md)（v1.3）。修改核心模块前**必须先查阅对应章节**：
  - 编排拓扑、`AgentState`、焦点栈与工具隔离 → `docs/SPEC.md` §3
  - Hybrid RAG、版本/有效期过滤与确定性稀疏编码 → `docs/SPEC.md` §4
  - 数据模型（渐进迁移）、事务边界（Tx-1~3）与写操作幂等 → `docs/SPEC.md` §5
  - 安全护栏、风险矩阵、`RiskEngine`、三节点 HITL 与线程/审批租约 → `docs/SPEC.md` §6
  - FastAPI 鉴权（Demo Token）、REST/SSE 契约与 Streamlit UI → `docs/SPEC.md` §7
  - 全路径 PII 脱敏、离线评测与分层 CI → `docs/SPEC.md` §8；里程碑与验收用例 → §10
- **技术栈硬性限制与易踩坑点**：
  - **包管理与运行时**：锁定 Python 3.12（`.python-version`）+ `uv`（`uv sync` / `uv add` / `uv run`），禁止用 `pip`/`poetry` 绕过 `uv.lock`。
  - **存储与并发**：锁定 `PostgreSQL 16` + `SQLAlchemy 2.x (Async)` + `Alembic` + `AsyncPostgresSaver`；**严禁用 SQLite 替代 PG 跑集成测试或 CI**；互斥必须用表级租约 + PG `clock_timestamp()`，禁止长事务 Advisory Lock 与应用本地时钟裁决。
  - **模型与检索**：LLM 仅走 OpenAI 兼容协议 + 大小模型分级路由；Dense Embedding/Rerank 默认锁定 SiliconFlow（`BAAI/bge-m3` 1024d / `BAAI/bge-reranker-v2-m3`），**严禁跨模型混写同一 Qdrant Collection**；Sparse 锁定 Qdrant Native `Modifier.IDF` + `zlib.crc32`（**严禁 Python 内置 `hash()`**）。
  - **渐进迁移与阶段隔离**：严格按 §5.1 & §10 分里程碑交付，**M1 仅启用 PostgreSQL 与 OpenAI 兼容 LLM（CI 用 Mock LLM），暂不接入 Qdrant / SiliconFlow / DashScope / Langfuse 等 M2+/M4 外部服务**，禁止提前迁移或查询未上线模块的表。

## 2. Repo Map & Agent Engineering Standards

### 目录职责（按 `docs/SPEC.md` §9 规划；当前仅含包骨架与冒烟测试）
- `src/ecommerce_customer_agent/`：`config.py`（Pydantic Settings）、`auth/`（Demo 白名单与签名 Token）、`db/`（ORM/Session/Alembic/Repository）、`services/`（订单/售后/租约/恢复服务）、`rag/`（Chunker/CRC32 稀疏编码/Qdrant/Rerank）、`guardrails/`（输入输出护栏/风险矩阵/`RiskEngine`）、`tools/`（强隔离工具集）、`graph/`（状态图/Router/焦点栈/三节点 HITL/受保护 Checkpointer）、`observability/`（统一 PII Masking/`structlog`/Langfuse/延迟指标）、`api/`（FastAPI & SSE）、`ui/`（独立 Streamlit 前端，严禁直连 DB/Graph）。
- `src/ecommerce_customer_agent/prompts/`：独立存放版本化 Prompt 模板（`.yaml`/`.md`）与 `low` 风险固定文案白名单（与代码解耦）。
- `data/`（`knowledge_base/`、`seed/`）、`evals/`（`datasets/`、`runners/`、`run_eval.py`）、`tests/`（`unit/`、`integration/`、`conftest.py`）。

### 硬性工程规范
1. **Prompt 与代码解耦**：所有系统/节点/摘要 Prompt 统一以版本化 `.yaml`/`.md` 形式外置在 `prompts/`，禁止在业务代码硬编码长提示词；仅审定过的固定模板可走 `low` 风险分块，模板严禁拼入用户原文或模型自由文本（§6.1）。
2. **Tool 契约与身份隔离**：每个 Tool 必须具备完整类型注解、清晰 Docstring、Pydantic 入参校验与结构化返回（统一含 `ok`、`error_code`、`summary`/`data`，禁止向模型透出原始异常栈）；身份仅从服务端验签的 `Principal`/`RunnableConfig` 注入，**模型传入的 `user_id`/`role` 一律拒绝**；子 Agent 仅绑定 §3.3 最小工具集。
3. **写操作幂等、风控与事务边界**：金额一律 `Decimal` + `NUMERIC(12,2)`，时间一律 `timestamptz`（签收日按 `Asia/Shanghai` 折算）；改址与售后严格遵循“预检 → `user_confirmations` 二次确认（稳定 `action_id` + HMAC 快照）→ 重查最新库数据与权威 `RiskEngine`”主序（§5.3、§6.1）；遵守 §5.2 Tx-1~Tx-3 短事务边界（事务内禁止等待 LLM/外部 IO），业务与 Checkpoint 写入须在同一事务内锁行校验 `thread_execution_leases`；`wait_approval_node` 必须纯无副作用。
4. **输出分级与资金语义**：默认按 `high` 风险全量缓冲校验后发送，每轮仅发 `safe_response` 或 `token` 之一，关键业务字段由服务端按 `tool_facts` 渲染；**严禁宣称真实资金已到账**（`approved`/`processing` 仅为模拟处理，§5.2）。
5. **全路径 PII 脱敏与合成数据**：测试与种子只用合成数据；`structlog`、HTTP 日志、异常堆栈、模型载荷、图状态、Checkpoint、消息、SSE 及 Langfuse 上报必须统一经 `observability/` 脱敏管道，严禁明文出现 API Key、Token、完整手机号、完整收货地址或证件/银行卡号（§8.1）。

## 3. Guardrails

### NEVER（绝对禁止）
- 擅改已冻结的 Tool 入参/出参 Schema、SSE 事件契约（§7.1）或数据库唯一/部分唯一索引。
- 信任客户端或模型传入的 `user_id`、`role`、`thread_id` 或 `Command(resume=...)` 中的金额/审批结论。
- 在业务代码硬编码密钥/Prompt，或在稀疏检索中使用受 `PYTHONHASHSEED` 影响的内置 `hash()`。
- 通过删改断言、切回 SQLite、跳过租约/鉴权校验或放宽风控门槛让测试“假通过”。
- 在 `wait_approval_node` 产生写库/生成 ID 等重放副作用，或跳过二次确认与权威 `RiskEngine` 建单。
- 在 `APP_ENV=prod` 暴露 `/api/v1/demo/*`、在 M1 引入 M2+/M4 外部服务依赖（Qdrant/Embedding/Rerank/Langfuse），或让基础设施恢复故障自动创建业务转人工工单（§6.2）。

### ASK（必须暂停并向用户确认）
- 新增/升级第三方依赖（`pyproject.toml`）或切换 LLM / Embedding / Rerank Provider（如 SiliconFlow ↔ DashScope）。
- 变更 `AgentState`、三节点 HITL 拓扑、焦点栈策略或偏离 §5.1 的表结构与里程碑迁移边界。
- 调整风控阈值（`RISK_AUTO_APPROVE_MAX_AMOUNT`、`RISK_REFUND_30D_THRESHOLD`）、审批有效期或资金/售后写操作权限。
- 发现 `docs/SPEC.md` 存在冲突、逻辑留白或需要变更当前里程碑验收范围。

### ALWAYS（每次任务强制执行）
- 跨文件或核心模块改动前，先输出简短实现计划，明确涉及文件、对应 `docs/SPEC.md` 章节与当前里程碑范围。
- 新增或修改 Tool、路由、风控规则、状态机或安全逻辑时，同步补齐单测与异常边界用例（含越权/伪造 `user_id`、租约失效、并发幂等及正常+异常路径 PII 脱敏断言）。
- 涉及数据库结构变更时同步编写可回滚的 Alembic 迁移脚本并验证双向迁移。
- 遵循 [`CONTRIBUTING.md`](CONTRIBUTING.md) 的 GitHub Flow 与 Conventional Commits（禁止直推 `main`）。

## 4. Verification & Definition of Done

### 交付前必跑命令
```bash
# 代码规范与格式（已配置于 pyproject.toml & .github/workflows/ci.yml）
uv run ruff check .
uv run ruff format --check .

# 单元测试（已有冒烟测试；随里程碑扩展至 tests/unit）
uv run pytest

# 静态类型检查（已配置于 pyproject.toml & .github/workflows/ci.yml）
uv run mypy src tests

# Alembic 双向迁移与真实 PostgreSQL 集成测试 [TODO: M1 引入 Alembic 与 PG 容器后启用]
uv run alembic upgrade head && uv run alembic downgrade -1 && uv run alembic upgrade head
uv run pytest tests/integration

# 离线 Agent 自动化评测 [TODO: M1 起按子集建设，M4 冻结全量 Tier 2]
uv run python evals/run_eval.py --suite all
```

### Definition of Done
1. 当前阶段适用的 Lint、格式、类型检查、迁移校验与测试命令全部**实际执行且全绿**（未删除或弱化既有断言）。
2. 改动严格对齐 `docs/SPEC.md` 当前里程碑约束（§10），无越界建表、无硬编码密钥/Prompt、无明文 PII 泄漏。
3. 交付总结附上实际运行的命令、关键结果摘要（通过/失败统计）以及仍待确认的 `[TODO]` 或风险点。

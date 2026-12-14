# ecommerce-customer-agent

面向 3C 数码自营电商的全栈 AI 客服 Agent（LangGraph 有向状态图 + PostgreSQL 16 强事务与表级租约互斥 + FastAPI SSE）。

规格基线见 [docs/SPEC.md](./docs/SPEC.md)。分阶段实施计划见 [M1 订单查询](./docs/M1_PLAN.md) 和 [M2 售前检索与订单履约](./docs/M2_PLAN.md)。

---

## 1. 环境准备（干净环境快速启动）

本项目锁定 Python 3.12（`.python-version`）与 [`uv`](https://docs.astral.sh/uv/)，依赖 PostgreSQL 16。

```bash
# 1. 安装项目与开发依赖
uv sync --locked

# 2. 复制环境变量模板（.env 已被 .gitignore 忽略）
cp .env.example .env

# 3. 启动本地 PostgreSQL 16 和 M2 所需的 Qdrant
docker compose up -d postgres qdrant

# 4. 安装 Git Hooks（可选，用于提交前自动检查）
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

**模型配置**　按 [SPEC §2.3](./docs/SPEC.md#23-m2-模型选型与联调基线) 使用百炼。已有 `.env` 时逐项核对 `LLM_BASE_URL`、`LLM_API_KEY` 和两个模型名，确保端点与密钥属于同一服务商和地域。`LLM_FAST_MODEL` 和 `LLM_MAIN_MODEL` 均填 `qwen3.7-flash`。离线回归无需真实密钥。

**RAG 联调**　百炼对话、文本向量与重排复用同一北京地域的 `LLM_API_KEY`。从旧配置迁移时请同步替换 [模板](.env.example) 中的端点、模型和 Provider。先在新 Collection 中重建并验证已审核知识，再为应用启用 `RAG_ENABLED=true`。详见 [M2 迁移说明](./docs/M2_PLAN.md#23-百炼接入与旧索引迁移)。

**PR-06.5 评测**　[独立评测报告](./docs/M2_PR065_AUDIT.md) 包含真实开发集结果、失败案例和复现条件。执行 `uv run python -m evals.runners.m2_replay evals/reports/pr065/audit.json` 可在本地复核证据和阈值，无需密钥或数据库。

**PR-06.6 复测**　[售前修复结果](./docs/M2_PR066_RECHECK.md) 对照同一开发集的业务断言、检索结果和输出校验，列出仍需在 PR-11 验证的风险。

---

## 2. 数据库迁移、检查点初始化与 Seed

开发库（`ecommerce_agent`）与测试库（`ecommerce_agent_test`）分离；迁移由迁移角色（`eca`）执行，运行时由受限应用角色（`eca_app`）访问。

```bash
# 1. 执行业务表 Alembic 迁移（默认使用 .env 中的 MIGRATION_DATABASE_URL）
uv run alembic upgrade head

# 2. 初始化 LangGraph PostgreSQL 检查点表并授予 eca_app 最小权限
uv run python -c "import asyncio, os; from ecommerce_customer_agent.config import Settings; from ecommerce_customer_agent.graph.checkpoint_schema import setup_checkpoint_tables; s = Settings(); asyncio.run(setup_checkpoint_tables(s.sqlalchemy_migration_database_url, app_role=s.db_app_role))"

# 3. 导入幂等 M1 合成种子（顾客 A/B、3C 商品/SKU 与多明细订单；地址加密落库）
uv run python data/seed/m1_seed.py
```

### M2 本地联调与重建

在独立开发库完成上述操作后，按需导入商品和物流合成种子。将 `SHIPMENT_TRACKING_ENABLED=true` 配在开发服务进程。演示评测专用的额外样本见 [M2 数据计划](docs/DATA_PLAN.md)。

```bash
uv run python data/seed/m2_catalog_seed.py
uv run python data/seed/m2_shipment_seed.py
uv run python -m scripts.knowledge.publish ingest-draft --kb-dir data/knowledge_base --dry-run
```

最后一条只预览切分结果。应用发布使用已审核的 Markdown、真实生效窗口和独立集合。重建时先在单独的管理进程指定一个未占用的 `QDRANT_COLLECTION_PREFIX`，保留原应用配置。以下代码在仓库根目录用 `uv run python` 执行，创建与当前向量空间绑定的新集合。

```python
import asyncio
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.rag.collection import (
    QdrantCollectionManager,
    VectorSpaceBinding,
    create_qdrant_client,
)


async def create_index():
    settings = Settings()
    client = create_qdrant_client(settings)
    try:
        manager = QdrantCollectionManager(
            client,
            VectorSpaceBinding.from_settings(settings),
            collection_prefix=settings.qdrant_collection_prefix,
        )
        print(await manager.create_collection())
    finally:
        await client.close()


asyncio.run(create_index())
```

用相同前缀执行下列命令。先将大写占位符替换为已审核文件、文档编号、版本和未来的 UTC 秒数。正式写入会调用付费向量模型。旧版本切换可用 `--old-version`，有到期日时传 `--effective-to`。

```bash
uv run python -m scripts.knowledge.publish ingest-draft --file APPROVED_FILE
uv run python -m scripts.knowledge.publish publish --document-id DOC_ID --version VERSION --switch-at UTC_SECOND
uv run python -m scripts.knowledge.publish status
```

逐版本核对清单、有效期、分片和检索结果后，将新前缀和 `RAG_ENABLED=true` 应用于服务并重启。回退时恢复旧前缀与对应的模型配置。禁止将模拟发布的验收集合直接切给应用。离线回归不需要执行上述付费步骤。

---

## 3. 启动服务与 M1 核心闭环演示

```bash
# 启动 FastAPI 服务（默认 APP_ENV=dev，仅 dev/demo 注册 Demo 身份接口）
uv run uvicorn ecommerce_customer_agent.api.app:create_app --factory --reload --port 8000
```

### 3.1 健康检查与获取演示身份

```bash
# 健康检查（M1 仅探测 PostgreSQL；Qdrant / Langfuse 标注 disabled）
curl -s http://127.0.0.1:8000/healthz

# 查看白名单测试账号（地址已脱敏）
curl -s http://127.0.0.1:8000/api/v1/demo/personas

# 为合成顾客 A 签发短期签名 Token（默认 TTL 30 分钟）
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/v1/demo/sessions \
  -H "Content-Type: application/json" \
  -d '{"persona_id": "customer_a"}' | python -c "import sys, json; print(json.load(sys.stdin)['access_token'])")
```

### 3.2 本人订单查询（REST）

```bash
# 列出本人订单
curl -s http://127.0.0.1:8000/api/v1/orders \
  -H "Authorization: Bearer $TOKEN"

# 查询本人订单详情（他人订单与不存在订单均返回一致的 404 order_not_found）
curl -s http://127.0.0.1:8000/api/v1/orders/ORD-1001 \
  -H "Authorization: Bearer $TOKEN"
```

### 3.3 创建会话、SSE 自然语言查单、历史查询与断线重试

```bash
# 1. 创建新会话（服务端生成 conversation_id 与 thread_id 一对一映射）
CONV_ID=$(curl -s -X POST http://127.0.0.1:8000/api/v1/conversations \
  -H "Authorization: Bearer $TOKEN" | python -c "import sys, json; print(json.load(sys.stdin)['conversation_id'])")

# 2. SSE 自然语言查单（客户端为每轮生成唯一 client_message_id）
CMID=$(python -c "import uuid; print(uuid.uuid4())")
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"conversation_id\": \"$CONV_ID\", \"client_message_id\": \"$CMID\", \"content\": \"ORD-1001 这单现在啥情况，我一共付了多少钱？\"}"

# 3. 断线重试（沿用同一 client_message_id 与原正文直接回放原答案，不重复执行模型或查单）
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"conversation_id\": \"$CONV_ID\", \"client_message_id\": \"$CMID\", \"content\": \"ORD-1001 这单现在啥情况，我一共付了多少钱？\"}"

# 4. 读取持久化业务消息历史（脱敏展示，不依赖 LangGraph 检查点）
curl -s http://127.0.0.1:8000/api/v1/conversations/$CONV_ID/messages \
  -H "Authorization: Bearer $TOKEN"
```

---

## 4. 代码检查、测试与离线评测门禁

所有集成测试与离线评测均强制运行在隔离的 `_test` 测试库上，严禁对开发库执行。

```bash
# 代码规范与类型检查
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evals

# 独立测试库双向迁移校验
MIGRATION_DATABASE_URL="postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test" \
  uv run alembic upgrade head && \
MIGRATION_DATABASE_URL="postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test" \
  uv run alembic downgrade -1 && \
MIGRATION_DATABASE_URL="postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test" \
  uv run alembic upgrade head

# 运行全部单元测试与真实 PostgreSQL 16 集成测试（含 M1-01 ~ M1-08）
uv run pytest -v

# M1 原 8 题和 M2 的 82 项离线检查。需要独立的测试 PG 和本地 Qdrant，无模型费用
uv run python evals/run_eval.py --suite all
```

详见 [PR-11 评测与基线](docs/M2_PR11_BASELINE.md)。可用 `--suite m1` 或 `--suite m2` 单独运行。联合报告按 `m1`、`m2` 分组。执行 `uv run python -m evals.runners.m2_replay evals/reports/pr11/baseline.json` 可离线复核精排阈值，无需模型密钥。

---

## 5. 工程规范

[PR-11E 验收报告](docs/M2_PR11_ACCEPTANCE.md)记录了功能冻结版本、两次数据库迁移往返、真实保留集和两道误拒答案例。执行 `uv run python -m evals.runners.m2_replay evals/reports/pr11/holdout.json` 可离线核对两个预选阈值。

分支策略（GitHub Flow）与提交规范（Conventional Commits）参见 [CONTRIBUTING.md](./CONTRIBUTING.md)，开发红线参见 [AGENTS.md](./AGENTS.md)。

# 企业级 3C 电商智能客服 Agent — 产品与技术规格说明书（SPEC）

- **项目名称**：`ecommerce-customer-agent`
- **文档版本**：`v1.3`
- **目标定位**：面向 Agent 应用开发工程师求职的企业级全栈 AI Agent 标杆项目
- **业务领域**：3C 数码 / 智能硬件自营电商（智能手机、降噪耳机、轻薄笔记本、快充配件等）
- **当前仓库基础**：Python 3.12 + `uv` + `hatchling` + `ruff` + `pytest` + `pre-commit` + `commitizen`（GitHub Flow & Conventional Commits）

### 版本修订记录

| 版本 | 修订摘要 |
| :--- | :--- |
| `v1.0` | 初始需求分析与 MVP 规格基线，确立 3C 业务闭环、LangGraph 拓扑、Hybrid RAG、PostgreSQL、HITL 与 5 维评测框架。 |
| `v1.1` | 依据两轮独立架构评审完成系统性修订：**P0** 修复 SSE 与 Output Guardrail 时序冲突（风险分级输出）、LangGraph Interrupt 并发访问与审批防篡改/恢复补偿机制、数据库 `order_items`/明细级 `is_activated`/售后双层幂等与 PG CI 约束、Demo 服务端签发签名 Token 鉴权；**P1** 锁定 Streamlit 前端与 Qdrant Native Sparse (`Modifier.IDF`) + RRF 方案、补充高频退款风控、安全误拦截率（FPR）、话题切换焦点栈与业务流分离、知识库版本/有效期管理、聊天记录与审批审计表、售后 8 态与非真实打款边界、User Context Snapshot 命名、Langfuse PII 脱敏中间件及完整评测指标分工；**P2** 补充关键架构决策权衡（Rejected Alternatives）。 |
| `v1.2` | 针对生产级可靠性、事务一致性、RAG 确定性与垂直切片交付完成深度架构修订：**A. LangGraph 并发与可靠性**——拆分 HITL 为 `create_approval_node` / `wait_approval_node` / `revalidate_and_execute_node` 三节点彻底隔离 `interrupt()` 重放副作用、补齐审批恢复 PostgreSQL 原子租约认领/Fencing Token/崩溃对账/重试耗尽与技术告警分离机制、新增 `thread_execution_leases` 解决同 `thread_id` 跨进程竞态；**B. 业务正确性与事务边界**——锁定“先预检确认 -> 再重查新鲜数据与权威 `RiskEngine` 评估”的售后主序，显式声明 PostgreSQL 事务边界及与 Checkpoint 的非分布式原子故障窗口；**C. RAG 确定性**——严禁内置 `hash()` 并锁定 `zlib.crc32` 跨进程确定性稀疏编码器与版本约束、锁定默认 Dense Embedding/Rerank Provider（SiliconFlow `BAAI/bge-m3` 1024 维 + `BAAI/bge-reranker-v2-m3`）并明确向量空间隔离与 Open Decision；**D. 分级输出与延迟度量**——将输出风险细化为内容与断言矩阵、补齐细粒度 SSE `status` 阶段与 TTFS/TTFT/Buffering Overhead 指标；**E. 工程与里程碑**——拆分独立安全对抗集与负样本集并补充 FPR 统计严谨性、扩展 PII 脱敏至全链路日志与异常路径、将最小 Tier 1 PG CI 前置至 M1 并重构 M1 为“认证+会话+订单查询”垂直切片与渐进迁移策略。 |
| `v1.3` | 开发基线。明确查单请求去重、断线重试、租约失效和数据脱敏边界。补齐改址确认、知识生效时间、明细可退权益与风险决策。修正售后建单顺序，定义审批过期、撤回、重试耗尽及崩溃后的处理。补充 M1 验收用例并统一评测门槛。 |
| `v1.3` M2 模型选型更新 | 统一使用阿里云百炼。Agent 仅使用一个 LLM，向量化和精排分别使用专用模型。当前配置以 §2.3、§4.2 为准，旧索引须隔离重建。 |

> **适用范围**　MVP 只使用合成的演示账号、订单和地址。下文的售后期限、阈值与例外处理均为演示商店的业务约定，可通过版本化配置调整。每个里程碑仅启用当期表和服务，增量边界见 §5.1 和 §10。

---

## 1. 背景与 MVP 目标定义

### 1.1 业务痛点与核心价值
3C 数码自营电商客服面临四大典型难题：
1. **知识高度复合**：既有结构化 SKU 规格/库存/价格，又有非结构化的产品手册、故障排查步骤与带生效周期的三包/退换货政策；纯向量检索对精确型号、接口规格与错误码召回不足。
2. **高客单价与强合规风控**：7 天无理由（含单品拆封/激活判定）、15 天换货、1 年质保、大额及高频退款涉及资金安全，绝不能依赖模型“自觉”规避幻觉、跳过审批或越权承诺赔偿。
3. **复杂多轮流转**：用户在售后或改地址流程中途经常插问售前参数或其他订单，传统单向槽位填充或强状态锁容易导致死循环、上下文污染或误删已提交业务单据。
4. **可观测与防退化缺失**：Prompt、检索参数或模型升级极易引发隐性回归，缺少确定性断言与分层 CI 回归基线就无法工程化迭代。

### 1.2 MVP 范围界定（In-Scope vs Out-of-Scope）

| 维度 | MVP In-Scope（本阶段必做） | Out-of-Scope（后续演进） |
| :--- | :--- | :--- |
| **售前咨询** | 商品规格查询、跨型号参数对比、实时库存查询、带版本与有效期过滤的产品手册/故障排查问答（Qdrant Native Hybrid RAG + 引用溯源） | 多模态看图识款、个性化营销推荐与发券 |
| **订单履约** | 订单及明细列表与详情查询、物流轨迹查询、未发货订单修改收货地址（顾客二次确认状态机） | 真实第三方快递/ERP 外部接口对接 |
| **售后服务** | 面向订单商品明细（`order_item_id`）的预检确认 -> 确认后重查实时数据 + 权威 `RiskEngine` 评估 -> 按决策拒绝、自动建单处理或提交审核，支持待审撤回、过期和安全恢复 | 故障图多模态定损、真实支付渠道原路打款 |
| **情绪与转人工** | 负面情绪/多次未解决/工具连续失败/明确要求人工时触发 Escalation，生成结构化交接工单与摘要（与基础设施恢复技术告警严格分离） | 实时 IM 双人人工客服坐席聊天系统 |
| **安全与身份** | 仅在开发/演示环境启用 **Backend-issued Demo Session + Signed Token** 身份切换；顾客与审核员权限严格分离；全链路资源归属校验（防 IDOR 与防模型入参伪造 `user_id`）；按内容断言分级的输入/输出安全护栏 | 完整生产级用户注册/登录/短信验证码与复杂 RBAC 后台 |
| **可观测与评测** | 全链路统一 PII 脱敏（`structlog`/HTTP 日志/异常追踪/Langfuse）、PostgreSQL 独立业务审计日志 + 核心回归集与独立安全评测集 + M1 起步的 PostgreSQL 真实容器分层 CI/CD | 线上 A/B 实验平台与实时 Grafana 监控大盘 |

---

## 2. 系统总体架构

### 2.1 分层架构图

```mermaid
flowchart TD
    UI["双视角轻量 Web UI (Streamlit)"] -->|"Demo Session Token / SSE / REST"| API["FastAPI 服务层 (Token 验签 / 角色隔离 / Thread Lease 互斥与 Interrupt 门禁)"]
    API -->|"Input Guardrail 输入检测"| Graph["LangGraph Agent 编排引擎"]

    subgraph Orchestration["LangGraph 状态图与领域子图"]
        Router["Stateful Router & 话题焦点管理器 (qwen3.7-flash)"]
        Presales["售前咨询 Sub-Agent (Hybrid RAG + 商品库)"]
        Order["订单履约 Sub-Agent (查单 / 物流 / 顾客确认改地址)"]
        AfterSales["售后服务 Sub-Agent (预检确认 -> create_approval / wait_approval / revalidate_and_execute)"]
        Handoff["独立人工转接节点 (Handoff)"]
        Router --> Presales
        Router --> Order
        Router --> AfterSales
        Router --> Handoff
    end

    Graph --> Orchestration
    Orchestration -->|"按响应内容与断言分级: 固定模板可分块 / 自由文本和业务断言先缓冲校验"| OutGuard["Output Guardrail & 事实/引用一致性校验"]
    OutGuard -->|"每轮只选 token 或 safe_response 一种正文事件"| API

    Presales --> RAG["Qdrant Native Hybrid RAG (Qwen Dense + Sparse IDF CRC32 + RRF + Qwen Rerank)"]
    AfterSales --> RAG
    Presales --> Svc["Service & SQLAlchemy 2.x Repository 层"]
    Order --> Svc
    AfterSales --> Svc
    Handoff --> Svc
    API --> Svc

    Svc --> PG[("PostgreSQL 业务库 (含聊天记录 / 租约 / 审批 / 审计日志)")]
    Graph -->|"AsyncPostgresSaver Checkpoint & interrupt/resume"| PGCheck[("PostgreSQL Checkpoint 表")]
    API -.->|"统一 PII Masking 管道"| Obs["structlog / 异常日志 / Langfuse 技术追踪"]
    Graph -.->|"统一 PII Masking 管道"| Obs
```

### 2.2 核心技术栈选型与架构决策记录（ADR 摘要）

| 模块 | 选型方案 | 选型理由 | 放弃的备选方案与工程权衡（Rejected Alternatives） |
| :--- | :--- | :--- | :--- |
| **Agent 编排** | `langgraph` + `AsyncPostgresSaver` | 原生支持有向循环状态图、异步持久化 Checkpoint 及 `interrupt()` / `Command(resume=...)` HITL 中断恢复；通过三节点拆分隔离重放副作用 | **放弃纯 Prompt 控制审批 / 额外重型工作流框架**：纯 Prompt 无法保证高危退款必须经过确定性拦截与持久化恢复；引入 Temporal/Prefect 等独立工作流引擎会显著增加运维与状态同步复杂度。 |
| **Agent 拓扑** | `Stateful Router` + 3 个领域专职 Sub-Agent + 独立 `Handoff` 节点 | Router 结合模型意图和确定性规则管理话题焦点，领域子 Agent 工具集与 Prompt 强隔离，兼顾低延迟、高可控与低 Token 消耗 | **放弃 Supervisor Agent 自由多轮调度**：Supervisor 每次子任务往返均需大语言模型二次决策，首字延迟与 Token 成本倍增，且客服路径边界不如确定性 Stateful Router 可控。 |
| **LLM 接入与路由** | 阿里云百炼 `qwen3.7-flash`，使用 OpenAI 兼容 Chat Completions 接口 | 路由、摘要和领域子 Agent 复用同一模型，按节点隔离 Prompt、上下文和工具权限 | 不做大小模型切换或跨供应商自动回退。按 §8.2 评估任务成功率、延迟和成本。 |
| **向量与 Hybrid RAG** | 百炼文本向量与精排模型（§4.2）+ Qdrant Native Hybrid RAG | 统一版本、时效和型号过滤，单次 `query_points` 完成双路召回及 RRF 融合 | 本地 `zlib.crc32` 稀疏编码配合 Qdrant `Modifier.IDF`，无需外部稀疏向量服务。 |
| **关系型存储与并发互斥** | `PostgreSQL` + `SQLAlchemy 2.x (Async)` + `Alembic` + `Repository + Service` 分层 + 表级跨进程租约（`thread_execution_leases` & 审批恢复租约） | 原生支持 `JSONB`、Partial Unique Index、原子条件更新与 Fencing Token 租约互斥，与 `AsyncPostgresSaver` 共用底座且兼容异步连接池 | **放弃 SQLite / Redis / Celery / PostgreSQL Advisory Lock 长事务锁**：SQLite 无法等价验证 PG 专属特性；MVP 并发规模下无需引入 Redis/Celery 双状态源；LLM 推理耗时数秒至数十秒，事务级 Advisory Lock 会长期占用 DB 连接与 MVCC，会话级 Advisory Lock 在连接池复用下存在锁泄漏风险。 |
| **API 与前端** | `FastAPI`（独立后端，SSE 分级输出 + REST）+ `Streamlit`（独立双视角前端） | 职责分离清晰；Streamlit 原生擅长双视角 Demo（顾客对话窗 + 审核员审批/工单台）、结构化表格、路由轨迹与 RAG 引用折叠展示 | **放弃 Chainlit 与重型 React/Next.js 前端**：Chainlit 偏单一聊天窗范式，构建多 Tab 审核员运营审批台灵活性不及 Streamlit；独立 React 前端会分散 Agent 核心工程精力。 |
| **可观测与审计** | 统一 `PII Masking` 管道 + `Langfuse` + `structlog`（技术追踪）+ PostgreSQL `audit_logs`（业务审计） | 全链路记录节点耗时、缓冲开销、检索片段、Token 与成本，全路径日志与异常追踪统一脱敏，业务审计单独落库，应用角色仅可追加 | **放弃 LangSmith 强绑定或以追踪平台替代审计库**：Langfuse 开源可自托管且协议中立；外部追踪平台不得承担企业业务合规审计职责。 |
| **评测与 CI/CD** | `pytest` + 核心回归集 + 独立安全对抗/负样本集 + `GitHub Actions`（M1 起步挂载 PostgreSQL Container） | 从 M1 起每次 PR 在真实 PG 上运行确定性门禁（零 LLM 费用）；M4 起 Tier 2 跑真实全量评测并回传 Langfuse 对比基线 | **放弃将 CI 推迟至 M4、每次 PR 跑真实 LLM 或用 SQLite 跑 CI**：推迟 CI 会积累集成债务；每次 PR 调真实 LLM 慢且贵；SQLite 跑 CI 会掩盖 PG 专属索引与并发缺陷。 |

### 2.3 M2 模型选型与联调基线

Agent 与知识检索统一使用阿里云百炼（DashScope）。只有对话模型参与业务编排。向量化和精排各自使用专用接口，不参与生成回答。

| 用途 | 唯一模型标识 | 职责 |
| :--- | :--- | :--- |
| 对话与工具编排 | [`qwen3.7-flash`](https://help.aliyun.com/zh/model-studio/qwen3-7-flash) | 意图路由、输入护栏辅助判断、滚动摘要、转人工摘要、售前、订单履约和售后。 |
| Dense Embedding | [`qwen3.7-text-embedding-flash`](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api) | 离线知识入库与在线查询共用 1024 维稠密向量空间。 |
| Rerank | [`qwen3.7-text-rerank`](https://help.aliyun.com/zh/model-studio/text-rerank-api) | 对 Qdrant 融合召回的候选片段评分，保留原始索引以便追溯证据。 |

- **单一 LLM**　[配置模板](../.env.example) 保留客户端已有的 `LLM_FAST_MODEL` 与 `LLM_MAIN_MODEL`，两者均设为 `qwen3.7-flash`。`fast` 和 `main` 仅标记调用用途。各节点仍按 §3.3 隔离工具，归属、金额、确认、风控和写入由服务端裁决。
- **服务端配置**　模板使用北京地域的[百炼 OpenAI 兼容端点](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)。使用同一地域、具有三项模型访问权限的百炼密钥，通过 `LLM_API_KEY` 注入。对话与向量接口使用 `/compatible-mode/v1`，精排路径单独配置，见 §4.2。
- **日常客服**　通过 OpenAI Python SDK 调用对话模型时显式传入 `extra_body={"enable_thinking": False}` 关闭[思考模式](https://help.aliyun.com/zh/model-studio/deep-thinking)。真实联调需核对路由 JSON、工具选择、参数校验和引用溯源。

---

## 3. Agent 编排与核心工作流设计

### 3.1 LangGraph 状态定义（`AgentState`）

`AgentState` 与 `AsyncPostgresSaver` 协同，承载执行态流转、只读上下文快照、对话焦点栈、稳定动作标识及安全/引用元数据：

- `messages`: `Annotated[list[BaseMessage], add_messages]` — 图执行上下文消息列表（支持滑动窗口 + 早期轮次摘要压缩，与业务 `messages` 表解耦）。
- `user_id`: `str` — 业务所属顾客。聊天时从已验签的顾客身份注入，审批恢复时从审批关联的工单、订单与会话交叉校验取得。`RunnableConfig` 另存可信操作人 `actor_type/actor_id`，模型不能提供或覆盖这些字段。
- `conversation_id`: `str` — 业务会话 ID，与 `thread_id` 一一映射。
- `thread_id`: `str` — LangGraph Checkpoint 线程 ID。
- `client_message_id`: `str` — 当前顾客轮次的稳定标识。重试沿用，图内用户消息 ID 也从该标识和会话 ID 派生。审核恢复沿用原提交轮次引用，恢复通知按审批 ID 独立去重。
- `user_context_snapshot`: `str` — 会话初始化或按需刷新的只读摘要。M1 使用空摘要，M2 汇总会员等级、历史购买型号，M3 增加近 90 天售后与转人工状态。仅用于指代消解，工具调用仍须查询当前事实。
- `current_intent`: `Literal["presales", "order", "after_sales", "handoff", "chitchat", "blocked"]`
- `response_risk_level`: `Literal["low", "high"]` — 在首个正文事件前按模板白名单与业务断言矩阵判定的输出风险级别（详见 6.1），驱动 7.1 分级输出策略。
- `active_flow`: `Optional[dict]` — 当前活跃对话焦点（`Conversation Focus`），例如：
  `{"flow_type": "order_address_change" | "after_sales", "order_id": "ORD-1002", "order_item_id": "OI-201", "action_id": "ACT-uuid", "step": "awaiting_customer_confirmation", "confirmation_id": "CNF-01", "ticket_id": null, "turns_idle": 0}`。
- `suspended_flows`: `list[dict]` — **对话焦点挂起栈（LIFO）**，最大深度 `MAX_SUSPENDED_FLOWS = 3`。仅保存对话层焦点上下文，不作为真实业务单据存储。
- `approval_context`: `Optional[dict]` — 稳定审批流转上下文（`{"action_id": "...", "ticket_id": "...", "assessment_id": "...", "approval_id": "...", "pending_actor": "reviewer", "risk_reasons": [...], "expires_at": "..."}`），由 `create_approval_node` 写入，供无副作用 `wait_approval_node` 只读使用。
- `pending_interrupt`: `Optional[dict]` — 当前未决审核员中断摘要（`{"approval_id": "...", "action_id": "...", "pending_actor": "reviewer"}`），恢复完成后清空。
- `turn_guard_counter`: `int` — 单轮内部节点跳转计数（默认上限 `max_hops = 6`，配合 `recursion_limit` 防止死循环）。
- `tool_facts`: `list[dict]` — 本轮工具返回的权威业务事实（订单状态、商品明细、退款金额、工单号、审批状态等），供 Output Guardrail 做事实一致性核验。
- `citations`: `list[dict]` — 本轮 RAG 精排后命中的文档溯源信息（`document_id`, `version`, `section_title`, `chunk_id`, `rerank_score`, `snippet`）。
- `guardrail_flags`: `list[str]` — 输入/输出护栏与风控触发标记列表。

### 3.2 多轮话题切换、双确认机制与三节点 HITL 状态机

#### 核心区分：Conversation Focus vs Business Workflow
- **Conversation Focus（对话焦点）**：指当前聊天正在推进的槽位与追问语境（`active_flow` 与 `suspended_flows`），随用户话题切换灵活压栈、恢复或释放。
- **Business Workflow（真实业务流程）**：指已持久化在 PostgreSQL 中的真实业务记录（`user_confirmations`、`after_sales_tickets`、`approval_requests`）。**用户中途去咨询其他商品、或长时间未回到原话题，绝不等于自动取消或删除已创建的真实业务流程**。

#### 核心区分：Customer Confirmation vs Reviewer Approval
- **Customer Confirmation（顾客二次确认）**：面向“修改未发货订单地址”、“提交退换货/退款申请”、“撤回待审批售后单”等用户意图确认，采用**业务状态机**（`active_flow.step = "awaiting_customer_confirmation"` + 写入 `user_confirmations` 表并预生成稳定 `action_id`），用户通过下一轮普通聊天消息回复“确认/取消”推进，**不触发 LangGraph `interrupt()`**。顾客确认前的资格检查仅为预检，绝不触发任何不可逆售后写库操作。
- **Reviewer Approval（审核员审批）**：面向顾客确认后、经新鲜数据 `RiskEngine` 判定为高风险的售后审批，采用 **LangGraph `interrupt()` + `Command(resume=...)`**，通过 `create_approval_node -> wait_approval_node -> revalidate_and_execute_node` 三节点隔离重放副作用，并显式标注 `pending_actor: "reviewer"`，审核员通过授权接口决策，恢复服务按已持久化结果推进。系统到期和顾客撤回只能结束等待，均无批准权限。

```mermaid
stateDiagram-v2
    [*] --> VerifyOwner : 验签并校验会话归属
    VerifyOwner --> ThreadLeaseAndGate : 从本人会话取得 thread_id 并竞争租约
    ThreadLeaseAndGate --> BusyRejected : 同 thread_id 正在执行 (409 Conflict)
    ThreadLeaseAndGate --> Replay : 同键同内容已完成 / 回放原消息
    ThreadLeaseAndGate --> BusyRejected : 同键改文或有未完成的其他轮次 / 409
    ThreadLeaseAndGate --> BlockedByApproval : 新消息遇到业务挂起或未处理的 reviewer 中断
    BlockedByApproval --> [*] : 持久化等待提示并释放租约
    Replay --> [*] : 回放正文后释放租约并发送 done
    ThreadLeaseAndGate --> InputGuardrail : 新轮次且无挂起或待修复状态

    InputGuardrail --> Blocked : 注入或违规拦截
    InputGuardrail --> StatefulRouter : 通过
    Blocked --> OutputGuardrail : 安全提示
    BusyRejected --> [*] : 有租约时按令牌释放

    StatefulRouter --> AfterSalesSubgraph : 意图=售后
    StatefulRouter --> OrderSubgraph : 意图=订单履约
    StatefulRouter --> PresalesSubgraph : 意图=售前咨询
    StatefulRouter --> HandoffNode : 意图=转人工或负面升级

    AfterSalesSubgraph --> CustomerConfirmWait : 预检资格与预估退款\n创建 user_confirmations(稳定 action_id)
    CustomerConfirmWait --> PresalesSubgraph : 中途插叙售前\n(active_flow 压入 suspended_flows)
    PresalesSubgraph --> FocusRecoveryCheck : 售前回答完成
    FocusRecoveryCheck --> CustomerConfirmWait : 恢复焦点后重显原摘要，等待另行确认
    FocusReleased --> OutputGuardrail : 仅结束提示
    FocusRecoveryCheck --> FocusReleased : 连续2轮未回归或暂缓追问\n(仅释放焦点, 保留DB真实业务单)

    CustomerConfirmWait --> CreateApprovalNode : 明确确认提交 / Tx-1 重查并评估
    CreateApprovalNode --> AfterSalesDone : reject 或需要重新确认
    AfterSalesSubgraph --> CancelConfirmWait : 本人另一会话中请求撤回
    CancelConfirmWait --> AfterSalesDone : 单独确认撤回待审单 / 原子取消
    CreateApprovalNode --> AfterSalesDone : 低风险 -> 幂等建单并自动 processing
    CreateApprovalNode --> WaitApprovalNode : require_review / 写工单、评估、审批与会话门禁
    WaitApprovalNode --> RevalidateAndExecuteNode : 中断后按已落库决策或终止原因恢复
    RevalidateAndExecuteNode --> AfterSalesDone : 批准且重验通过则 processing，驳回则 rejected
    RevalidateAndExecuteNode --> ApprovalInvalidated : 批准后复核不通过 / invalidated
    RevalidateAndExecuteNode --> AfterSalesDone : 到期或撤回 / 仅关闭等待

    AfterSalesDone --> OutputGuardrail
    ApprovalInvalidated --> OutputGuardrail
    OrderSubgraph --> OutputGuardrail
    PresalesSubgraph --> OutputGuardrail
    HandoffNode --> OutputGuardrail
    OutputGuardrail --> [*] : 释放 thread_execution_leases
```

#### 话题切换与防死循环完整规则
1. **压栈规则**：当 `active_flow` 非空且流程域、目标订单、明细、工单或操作中任一项发生切换时（含同域插问其他订单），若栈顶并非同一流程，则将 `active_flow` 压入 `suspended_flows` 并切换至目标 Sub-Agent 处理插叙。
2. **挂起深度上限与溢出策略**：`len(suspended_flows)` 上限为 `3`。若发生第 4 次嵌套插叙，按 FIFO 淘汰最早压入的对话焦点，并记录 `guardrail_flags += ["focus_stack_overflow"]`；该淘汰仅释放对话焦点，不修改数据库中任何已持久化单据。
3. **恢复顺序（LIFO）**：插叙回复完成后，若 `suspended_flows` 非空且栈顶 `turns_idle < 2`，在回复末尾附带温和引导（“需要继续刚才的售后/改地址办理吗？”）；用户同意后按 LIFO 弹出栈顶恢复为 `active_flow`。同意继续仅恢复上下文，必须重新展示操作摘要并再次取得明确确认。
4. **超时与主动放弃区分**：
   - **连续 2 轮未回归（超时）**：仅关闭自动恢复提示并将该对话焦点移出 `suspended_flows`，**不取消或删除 PostgreSQL 中的真实业务单据**；用户后续仍可通过查单或提及单号继续查询。
   - **用户主动放弃**：只将能唯一定位的未确认操作置为 `declined`。撤回已提交的申请须按 §5.3 单独发起并确认。原会话挂起时，可在本人新会话按工单号撤回，原会话仍禁止普通消息进入图。
5. **最大步数熔断**：单轮图跳转上限 `max_hops = 6`，子图设置 `recursion_limit`，单工具连续失败 >= 2 次自动降级至 `Handoff` 节点。

### 3.3 专职子 Agent 职责与工具隔离

> 输出前先按 §6.1 确认是否为已审核的固定模板。自由生成内容、工具返回的业务事实、引用与承诺必须完整缓冲校验。

| 节点 / 子 Agent | 模型与执行方式 | 允许访问的工具（强隔离） | 核心职责 |
| :--- | :--- | :--- | :--- |
| **Input Guardrail & Stateful Router** | `qwen3.7-flash` + 确定性规则 | 无业务写工具 | 注入/越狱拦截、敏感词过滤、情绪分级、意图识别与对话焦点栈管理 |
| **售前咨询 Sub-Agent** | `qwen3.7-flash` | `search_knowledge_base`, `get_product_by_query`, `compare_products`, `check_sku_stock` | 商品规格查询、跨型号对比、实时库存查询、产品手册与故障排查问答（含引用溯源） |
| **订单履约 Sub-Agent** | `qwen3.7-flash` | `list_user_orders`, `get_order_detail`, `get_shipment_tracking`, `prepare_address_change_confirmation`, `execute_address_change` | 查单、查物流、校验未发货状态并经 `user_confirmations` 顾客二次确认后修改收货地址 |
| **售后服务 Sub-Agent** | `qwen3.7-flash` + 三节点确定性编排 | `get_order_detail`, `check_item_after_sales_eligibility`（预检）, `search_policy_docs`, `prepare_after_sales_confirmation`（生成稳定 `action_id`）, `prepare_after_sales_cancel_confirmation`、`execute_after_sales_cancel`，以及受控三节点 `create_approval_node` / `wait_approval_node` / `revalidate_and_execute_node` | 预检明细资格与预估退款 -> 顾客二次确认 -> 重查最新订单与权威 `RiskEngine` -> 幂等建单与审核员审批流转，按工单号办理待审撤回 |
| **独立人工转接节点（Handoff）** | `qwen3.7-flash` | `create_handoff_ticket` | 情绪安抚、提取结构化交接摘要落库并返回明确工单编号 |

---

## 4. Hybrid RAG 知识库与结构化数据分离设计

### 4.1 数据边界与知识库生命周期管理
- **结构化数据（PostgreSQL + Tool Call）**：SKU 实时价格、库存、核心规格参数、订单及商品明细、物流轨迹、售后单与审批记录。严禁将实时库存、价格或订单状态塞入向量库。
- **非结构化知识（Qdrant Hybrid RAG）**：
  - `products/*.md`：产品详细说明书、使用教程、常见故障排查（如蓝牙断连、充电指示灯含义、错误码说明）。
  - `policies/*.md`：7 天无理由退货细则（含 3C 单品拆封/激活判定标准）、15 天换货政策、1 年质保与保外维修说明、价保与发票规则。
- **版本与有效期管理**：
  - 同一 `document_id` 的有效区间采用 UTC 秒级时间戳，左闭右开 `[effective_from, effective_to)`。同一时刻最多一个版本有效。查询开始时固定 `as_of`，两路检索及引用校验共用。
  - 新版先以 `draft` 完成全部分片和校验。发布时按文档串行处理，设切换时间 `T`，新版 `effective_from=T`，旧版 `effective_to=T`。在 T 前完成两版分片的更新、发布与回读校验。草稿不改变旧版，定时版本提前发布也不会提前命中。到 T 后再将旧版归档。
  - 发布任务须预留校验时间。若无法按时完成，推迟 T 并恢复旧版区间。检测到区间重叠、分片不全或发布状态不一致时，隔离该文档并告警，按无有效依据降级。测试覆盖草稿、未来版本、切换前一秒、切换瞬间和后一秒。
  - 所有 Qdrant Point Payload 必须包含统一元数据字段：
    - `document_id`: `str`（文档逻辑唯一标识）
    - `version`: `str`（语义化版本号，如 `2026.12.v1`）
    - `status`: `Literal["draft", "published", "archived"]`
    - `effective_from`: `int`（生效起始 UTC 时间戳）
    - `effective_to`: `Optional[int]`（失效 UTC 时间戳，`null` 表示长期有效）
    - `product_model`: `str`（适用型号编码，通用政策/通用 FAQ 为 `"ALL"`）
    - `doc_type`: `Literal["manual", "policy", "faq"]`
    - `section_title`: `str`（所属章节标题）

### 4.2 检索与重排流水线（Qdrant Native Hybrid + 确定性稀疏编码）

#### Embedding & Rerank Provider 锁定与向量空间隔离（C2）
- **接口约定**　`EMBEDDING_PROVIDER`、`RERANK_PROVIDER` 均为 `dashscope`。下表为北京地域[业务空间专属域名](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope) `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com` 下的请求路径。

  | 接口 | HTTP 路径 | 请求与校验 |
  | :--- | :--- | :--- |
  | [文本向量](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api) | `POST /compatible-mode/v1/embeddings` | `qwen3.7-text-embedding-flash` 每批最多 20 条，单条最多 128,000 Tokens。采用默认 1024 维 Dense 输出，按 `data[].index` 对齐输入，校验数量、维度和有限值。 |
  | [文本精排](https://help.aliyun.com/zh/model-studio/text-rerank-api) | `POST /compatible-api/v1/reranks` | `qwen3.7-text-rerank` 使用扁平请求体，`model`、`query`、`documents`、`top_n` 同级。按 `results[].index` 回查候选，取 `relevance_score`。重复、越界索引或无效分数按技术失败处理。 |

- **向量空间隔离**　Collection 标识与配置元数据绑定 `(embedding_provider, embedding_model, vector_dim, sparse_encoder_version)`。即使同为 1024 维，也严禁将新模型向量写入旧集合。变更绑定时新建 Collection，全量重建、验证后再切换读写。保留旧集合及对应配置供回退。
- **精排标定**　更换精排模型后，旧分数与阈值不能直接沿用。M2 用新模型的真实分数重新初标。Tier 1 只用固定向量、Mock 精排和 Mock LLM。生产评估另核实地域、配额、限流、可用性与 P95 延迟。

#### 检索、确定性稀疏编码与精排流水线（C1）
1. **文档切分（Chunking）**：按 Markdown 标题层级（`H1/H2/H3`）做语义分块（目标 400–600 tokens，Overlap 60 tokens），注入 4.1 定义的全部 Payload 元数据。
2. **双向量索引构建（持久化于同一 Qdrant Collection）**：
   - **Dense Vector（`dense`）**　使用 §2.3 指定的文本向量模型，固定 1024 维，采用 Cosine 距离。
   - **Sparse Vector（`sparse_bm25`）与确定性跨进程哈希约束**：
     - Qdrant Collection 配置 `SparseVectorParams(modifier=models.Modifier.IDF)`，由 Qdrant 服务端动态计算并维护 IDF。
     - **严禁使用 Python 内置 `hash()`**（如 `hash(token) % (2**32)`），因其受进程级 `PYTHONHASHSEED` 随机化影响，必然导致跨进程或重启后索引失效。
     - **锁定确定性编码器（`SparseTokenEncoder`，版本 `SPARSE_ENCODER_VERSION = "zh-3c-crc32-v1"`）**：
       1. 固定归一化：Unicode NFKC 规范化 -> 统一小写 -> 正则优先保护 3C 型号/规格/错误码（如 `pro-x100`、`pd-140w`、`e04`）-> 固定词典 `jieba` 分词与停用词过滤；
       2. 固定确定性哈希：`zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF`，索引严格落在 `uint32` 范围 `[0, 2^32 - 1]`，值为归一化词频（TF）；
       3. **离线入库与在线查询强制复用同一 `SparseTokenEncoder` 实例/模块**；
       4. **兼容性与碰撞边界**：32-bit 哈希空间理论上存在极低概率碰撞（不宣称“绝对无碰撞”），由 Dense 向量与 Rerank 联合兜底；任何分词词典、归一化规则或哈希算法变更均需递增 `SPARSE_ENCODER_VERSION`，评估兼容性并在不兼容变更时全量重建 Qdrant 稀疏索引。
     - **CI 确定性测试要求**：单元测试必须在独立子进程与不同 `PYTHONHASHSEED` 值下验证同一 token 产出完全相同索引，且离线索引与在线查询编码路径结果一致。
3. **统一前置元数据过滤（Qdrant Payload Filter）**：
   - 所有检索默认自动附加过滤条件：`status == "published"`、`effective_from <= as_of`、`(effective_to is null OR as_of < effective_to)`；当上下文明确涉及型号时附加 `product_model IN [target_model, "ALL"]`；政策类工具附加 `doc_type == "policy"`。
4. **单次往返双路召回与原生 RRF 融合**：
   - 调用 Qdrant Universal Query API（`client.query_points`），通过 `prefetch=[Prefetch(using="dense", limit=15, filter=...), Prefetch(using="sparse_bm25", limit=15, filter=...)]` 并发召回，并由 `query=FusionQuery(fusion=Fusion.RRF)` 融合取 Top-10。
5. **云端 Rerank 精排与阈值管理**：
   - 调用 `qwen3.7-text-rerank` 对 Top-10 精排，取 `score >= settings.RAG_RERANK_SCORE_THRESHOLD` 的 Top-4 片段注入 Prompt。
   - **阈值标定约束**：`RAG_RERANK_SCORE_THRESHOLD` 不写死为固定生产标准，在 M2 基于 RAG 测试子集初标并在 M4 全量回归中复核配置。
6. **防幻觉与引用溯源**：
   - 精排后无满足阈值片段时，强制返回“当前有效知识库中未检索到明确依据”，引导查库或转人工，严禁编造参数、排查步骤或售后条款。
   - 生成回答后由 Output Guardrail 核验引用编号、版本、片段均匹配本轮 `citations`，技术步骤须能对应到引用原文，无法确认的步骤删除或降级，前端可折叠展示原文片段、版本号与章节来源。

---

## 5. 数据库模型、事务边界与工具契约

### 5.1 目标数据模型（PostgreSQL，按里程碑渐进迁移）

> **渐进迁移原则**：下方 ER 图展示系统完整目标数据模型（16 张表），以保证跨章节架构一致性；实际 Alembic 迁移严格按垂直切片分阶段落地，**不在 M1 一次性创建全部 16 张表**：
> - **M1（订单查询垂直切片）**：`users`, `products`, `product_skus`, `orders`, `order_items`, `conversations`, `messages`, `thread_execution_leases`, `audit_logs` + `AsyncPostgresSaver` 表；
> - **M2（售前 RAG 与完整订单履约）**：增量迁移 `shipments`, `user_confirmations`；
> - **M3（售后风控、三节点 HITL 与转人工）**：增量迁移 `after_sales_tickets`, `risk_assessments`, `approval_requests`, `approval_decisions`, `handoff_tickets`。
> - 表上线前不查询对应模型。订单读取接口通过 `capabilities` 标识已启用的物流、售后与审批能力，未启用模块省略字段，已启用但无记录的列表返回 `[]`。健康检查按 §7.1 执行。

```mermaid
erDiagram
    users ||--o{ orders : places
    users ||--o{ conversations : owns
    users ||--o{ user_confirmations : confirms
    users ||--o{ after_sales_tickets : submits
    users ||--o{ risk_assessments : evaluated_in
    users ||--o{ handoff_tickets : escalates

    products ||--o{ product_skus : has
    products ||--o{ order_items : referenced_by
    product_skus ||--o{ order_items : ordered_as

    orders ||--o{ order_items : contains
    orders ||--o| shipments : ships_via
    orders ||--o{ after_sales_tickets : relates_to
    order_items ||--o{ after_sales_tickets : targets
    order_items ||--o{ risk_assessments : assessed_for

    conversations ||--o{ messages : contains
    conversations ||--o| thread_execution_leases : mutex_by
    conversations ||--o{ user_confirmations : prompts
    conversations ||--o{ approval_requests : pauses_on
    conversations ||--o{ handoff_tickets : triggers

    after_sales_tickets |o--o| risk_assessments : has
    after_sales_tickets ||--o{ approval_requests : requires
    risk_assessments ||--o| approval_requests : drives
    approval_requests ||--o| approval_decisions : decided_by

    users {
        string user_id PK
        string name
        string tier "standard | vip"
        string default_address
        datetime created_at
    }
    products {
        string product_id PK
        string model_code UK
        string name
        string category "phone | audio | laptop | accessory"
        jsonb specs
        datetime created_at
    }
    product_skus {
        string sku_id PK
        string product_id FK
        string variant_name
        decimal price
        int stock_qty
        datetime updated_at
    }
    orders {
        string order_id PK
        string user_id FK
        string status "pending | paid | shipped | delivered | completed | cancelled"
        decimal total_amount
        string shipping_address "受限业务字段"
        datetime delivered_at
        datetime created_at
        datetime updated_at
    }
    order_items {
        string order_item_id PK
        string order_id FK
        string sku_id FK
        string product_id FK
        string product_model_snapshot
        string product_name_snapshot
        string variant_snapshot
        int quantity
        decimal unit_price
        boolean is_activated "单品3C设备激活状态"
        boolean is_opened "拆封状态，已激活必为已拆封"
        boolean requires_activation "需独立判断激活时 quantity 固定为 1"
        datetime created_at
    }
    shipments {
        string tracking_no PK
        string order_id FK
        string carrier
        string current_status
        jsonb timeline
        datetime updated_at
    }
    conversations {
        string conversation_id PK
        string thread_id UK
        string user_id FK
        string status "active | awaiting_approval | handoff | closed"
        string active_pending_approval_id FK "M3 增加可空外键，等待最终对账后清空"
        datetime created_at
        datetime updated_at
    }
    thread_execution_leases {
        string thread_id PK
        string lease_owner
        string lease_token
        string operation_type "chat | approval_resume | compensation_resume | reconcile"
        datetime acquired_at
        datetime heartbeat_at
        datetime lease_expires_at
    }
    messages {
        string message_id PK
        string conversation_id FK
        string role "user | assistant | agent_human | system"
        text content
        string risk_level "low | high"
        jsonb tool_summary
        jsonb citations
        string trace_id
        string idempotency_key UK
        string client_message_id "顾客发起的轮次非空"
        string request_digest "用户消息的请求内容 HMAC"
        string turn_status "仅用户消息，running | completed | retryable | failed"
        string result_code "响应类别或稳定错误码"
        datetime created_at
    }
    user_confirmations {
        string confirmation_id PK
        string conversation_id FK
        string user_id FK
        string action_id UK
        string action_type "address_change | after_sales_submit | after_sales_cancel"
        string source_client_message_id "发起确认的轮次"
        string consumed_client_message_id "实际消费确认的轮次，可空"
        jsonb action_payload "参数快照，待改地址仅保存密文"
        string payload_hash
        string status "pending | confirmed | declined | expired | invalidated"
        datetime expires_at
        datetime confirmed_at
        datetime created_at
    }
    after_sales_tickets {
        string ticket_id PK
        string order_id FK
        string order_item_id FK
        string user_id FK
        string action_id UK
        string ticket_type "refund | return_refund | exchange | warranty"
        string status "submitted | pending_review | approved | rejected | processing | completed | cancelled | failed"
        decimal refund_amount
        string reason
        string reason_code "normal | quality | exception"
        string outcome_reason "完成、拒绝、撤回或失败原因"
        string idempotency_key UK
        datetime created_at
        datetime updated_at
    }
    risk_assessments {
        string assessment_id PK
        string ticket_id FK, UK "仅 reject 允许为空"
        string user_id FK
        string order_item_id FK
        string action_id UK
        string stage "authoritative"
        string policy_version
        jsonb hit_rules
        int refund_requests_30d
        string risk_level "low | high，资格拒绝时为空"
        string decision "auto_approve | require_review | reject"
        datetime created_at
    }
    approval_requests {
        string approval_id PK
        string ticket_id FK
        string assessment_id FK, UK
        string conversation_id FK
        string thread_id
        string action_id UK
        string pending_actor "reviewer"
        string review_scope "服务端分配的审核域"
        string origin_client_message_id "原提交轮次"
        jsonb action_payload
        string payload_hash
        string policy_version
        jsonb risk_reasons
        string status "pending | approved | rejected | expired | invalidated | cancelled"
        string resume_status "not_started | resuming | resumed | failed | reconciling | exhausted"
        int resume_attempts
        string lease_owner
        string lease_token
        datetime lease_expires_at
        text last_resume_error
        datetime expires_at
        datetime decided_at
        datetime interrupt_ready_at "确认中断已持久化"
        datetime business_applied_at "Tx-3 成功标记"
        string resolution_reason "终态原因码"
        datetime created_at
        datetime updated_at
    }
    approval_decisions {
        string decision_id PK
        string approval_id FK
        string reviewer_id
        string decision "approved | rejected"
        text comment
        boolean revalidation_passed "待复核或无需复核时为空"
        jsonb revalidation_detail
        datetime created_at
    }
    handoff_tickets {
        string handoff_id PK
        string user_id FK
        string conversation_id FK
        string thread_id
        string source_client_message_id "触发交接的轮次"
        string review_scope "受理交接的审核域"
        string trigger_reason "negative_sentiment | user_request | tool_failure | policy_dispute"
        jsonb structured_summary
        string status "open | resolved"
        datetime created_at
        datetime updated_at
    }
    audit_logs {
        string audit_id PK
        string actor_type "user | reviewer | system | agent"
        string actor_id
        string action
        string resource_type
        string resource_id
        string trace_id
        jsonb detail
        datetime created_at
    }
```

#### 关键外键、唯一约束与 PostgreSQL 专属索引规范
- **`shipments.order_id`**：`UNIQUE` 外键关联 `orders.order_id`。
- **`conversations.thread_id`**：`UNIQUE` 非空，与 LangGraph Checkpoint `thread_id` 一对一映射；索引 `(user_id, updated_at DESC)`。
- **`thread_execution_leases`**：`thread_id` 主键（外键关联 `conversations.thread_id`），用于跨进程图执行互斥，索引 `(lease_expires_at)`。
- **`messages`**：`idempotency_key` 非空唯一，顾客轮次的用户和助手消息分别按 `(conversation_id, client_message_id, role)` 派生不同键，增加这三个字段的部分唯一索引，限定 `client_message_id IS NOT NULL AND role IN ('user','assistant')`。系统通知按 `(approval_id, 事件类型)` 独立派生键。历史按 `(conversation_id, created_at, message_id)` 排序。去重与错误处理见 §7.1。
- **`order_items`**：`quantity > 0`，`unit_price >= 0`，`requires_activation` 为真时 `quantity = 1`，激活时必须已拆封。每台可独立激活的设备单独一行。其余商品按状态一致的一整行处理。金额为人民币元，使用 `NUMERIC(12,2)` 与 Decimal，时间存为 `timestamptz`。
- **确认与交接**：`user_confirmations` 唯一约束 `(conversation_id, source_client_message_id)`，`handoff_tickets` 唯一约束 `(conversation_id, source_client_message_id)`。同一轮至多准备一项操作。重放返回原记录。
- **`conversations`**：M3 给 `active_pending_approval_id` 增加指向 `approval_requests` 的可空外键。租约与审批上的 `thread_id` 须匹配该会话。
- **`after_sales_tickets` 双层唯一与查询索引**：
  - `UNIQUE (idempotency_key)` 与 `UNIQUE (action_id)`：保证单次请求与确认动作幂等（Request & Action Idempotency）。
  - **有效售后单部分唯一索引**：一个明细同一时间最多一张有效单，覆盖退款、退货退款、换货与保修。
    ```sql
    CREATE UNIQUE INDEX uq_active_after_sales_item
    ON after_sales_tickets (order_item_id)
    WHERE status IN ('submitted', 'pending_review', 'approved', 'processing');
    ```
  - 高频退款统计索引：`CREATE INDEX idx_after_sales_user_created ON after_sales_tickets (user_id, created_at DESC);`。
- **`risk_assessments`**：仅持久化确认后的权威评估，`action_id` 和非空的 `ticket_id` 分别唯一，预检不落此表。约束 `reject` 时 `ticket_id` 与 `risk_level` 均为空，其他决策均须关联工单，`auto_approve` 对应 `low`，`require_review` 对应 `high`。
- **`approval_requests` 与 `approval_decisions`**：
  - `approval_requests.action_id` 和 `assessment_id` 分别唯一，`resume_attempts` 非负且默认 0，`resume_status` 默认为 `not_started`，`status` 默认为 `pending`；同一售后单仅允许一笔 `pending` 审批：
    ```sql
    CREATE UNIQUE INDEX uq_pending_approval_per_ticket
    ON approval_requests (ticket_id)
    WHERE status = 'pending';
    ```
  - 恢复补偿与过期租约扫描索引：
    ```sql
    CREATE INDEX idx_approval_resume_claimable
    ON approval_requests (resume_status, lease_expires_at, updated_at)
    WHERE status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated')
      AND resume_status IN ('not_started', 'failed', 'resuming', 'reconciling');
    CREATE INDEX idx_pending_approval_expiry
    ON approval_requests (expires_at) WHERE status = 'pending';
    ```
  - `approval_decisions.approval_id` 设 `UNIQUE` 外键，保证一笔审批仅对应一条最终决策记录。
- **`audit_logs`**：应用角色仅可追加和按授权读取，禁止更新、删除与清空，索引 `(resource_type, resource_id, created_at DESC)` 与 `(trace_id)`。

### 5.2 持久化边界、业务事务边界与跨系统一致性（B2）

1. **Checkpoint 与业务聊天记录严格分离**：
   - `AsyncPostgresSaver` 维护 LangGraph 内部图执行快照与 `interrupt/resume` 断点，**不作为业务展示、历史查询或审批审计的唯一来源**。
   - `conversations` + `messages` 持久化面向用户的业务消息（含工具摘要与引用列表），写入通过 `idempotency_key` 幂等防重。
   - `risk_assessments`、`user_confirmations`、`approval_requests`、`approval_decisions`、`audit_logs` 构成完整业务合规审计链路。
2. **PostgreSQL 业务事务边界**：
   - **Tx-1（确认与售后建单）**：先按 §6.2 锁定并验证线程租约。在同一短事务内依次锁定顾客 `users` 行、`orders`、`order_items`、`user_confirmations`，以最新数据检查 §5.3 的条件。按 `action_id` 查到已处理结果时直接复用。锁定用户后再用新语句统计跨订单的退款次数，采用 `READ COMMITTED`。不得在事务中等待模型、顾客或审核员。
     1. 目标或金额变化时使旧确认失效，重新展示新摘要。已有有效申请时复用或说明冲突，不消费为第二张单。其余情况仅对本人、同会话、未过期且 `pending` 的确认执行一次条件更新，保存消费轮次。
     2. 在内存中计算权威决策。若 `reject`，只插入不关联工单的权威评估和审计。若获准受理，按外键顺序先插 `after_sales_tickets`，再插 `risk_assessments`。低风险进入 `processing`。需要审核时工单进入 `pending_review`，随后插入 `approval_requests`，同事务设置会话 `awaiting_approval` 和 `active_pending_approval_id`。最后追加审计并提交。任一步失败则整笔回滚。
   - **Tx-2（决策或关闭待审）**：按 §6.2 对同一审批行执行条件更新，审核员决策、顾客撤回和系统过期三者仅一方能成功。审核员决策写 `approval_decisions`，撤回和过期只记真实操作人与终止原因。各分支均写审计。
   - **Tx-3（恢复重验）**：在同一短事务内验证恢复租约和线程租约，锁定审批、订单及明细，按 §6.2 处理已持久化结果，写工单终态或处理状态、复核结果、`business_applied_at` 和审计。该标记只允许从空写入一次，已写入时返回原结果。此时仍保留会话门禁。
   - **结束对账**：图已越过该审批的等待和执行节点、最终检查点已持久化且 Tx-3 已提交后，在持有两份有效租约的短事务中按审批 ID 条件清空会话挂起标记、恢复 `active`、写一次脱敏结果通知并设 `resume_status='resumed'`。提交后释放线程租约。不得覆盖已关联其他审批的会话。
3. **显式声明非分布式原子性与故障窗口收敛**：
   - 业务事务与图检查点独立提交。由 §6.2 的恢复任务、请求重试和稳定业务键处理以下窗口。
     - **Tx-1 已提交但图尚未等待**：业务门禁已生效。恢复任务按原线程、轮次和 `action_id` 续跑，复用工单与评估，直到匹配的中断持久化。低风险或资格拒绝直接复用原处理结果，不进入等待。
     - **Tx-2 已提交但图未恢复**：扫描已决策或已终止记录，匹配正确的中断再恢复。
     - **Tx-3 已提交但检查点或结束对账未完成**：仅补齐缺失的图进度或结束对账。不得再次执行业务操作。检查点与业务记录矛盾且无法确定归属时，保留门禁并触发技术告警。
4. **售后 8 态生命周期与非真实打款边界**：
   - `submitted` 为建单初态。自动通过为 `submitted → approved → processing`，人工路径为 `submitted → pending_review → approved → processing` 或 `pending_review → rejected`。撤回进入 `cancelled`，审批过期或失效进入 `failed`。未受理的资格拒绝不产生工单。
   - 仅演示处理任务可以将 `processing` 条件更新为 `completed` 或 `failed`，按工单号幂等追加审计。MVP 由测试或演示命令显式触发，聊天模型无此权限。`completed` 表示模拟处理完成。
   - **资金语义红线**：`approved` 仅代表“售后/退款申请已获批准”，**绝不等于真实资金已到账**。由于 MVP 不对接真实支付渠道，严禁 Agent 宣称真实资金已退回到账，仅允许说明“退款申请已获批并进入模拟退款处理队列（状态：`processing`）”。
5. **上下文压缩与 User Context Snapshot**：
   - 图内历史超过 12 轮时，由 `qwen3.7-flash` 生成滚动摘要压缩早期消息。
   - 按 §3.1 的分阶段字段构建只读摘要。图中不保存完整履约地址，聊天与日志的字段边界见 §8.1。

### 5.3 核心写操作幂等性与安全约束
#### 身份与确认

- 顾客工具只用验签身份限制查询范围，模型传入的 `user_id` 一律拒绝。后台恢复分别记录执行者与业务归属顾客，按 §7.1 校验。不得以审核员账号替代顾客或以任意模型参数选择订单。
- 服务端在准备操作时生成稳定 `action_id` 和 `confirmation_id`，默认 10 分钟有效。快照绑定顾客、会话、操作类型、目标订单及适用的明细或工单、标准化参数、政策版本和到期时间。金额用两位小数字符串，时间用 UTC，JSON 键排序后以服务端密钥计算 HMAC-SHA256。业务库仅保留受限地址密文及脱敏展示值。
- 仅当上一条操作摘要与本轮目标唯一匹配时，普通聊天的明确“确认”才可消费该确认。插问其他订单、修改参数或同时有多项候选时，要先澄清并重显摘要。旧参数被替换则原确认为 `invalidated`，到期为 `expired`。不接受模型代替顾客确认。
- 三种操作都在事务内校验身份、目标、参数摘要、状态和有效期。用 `status='pending' AND expires_at > clock_timestamp()` 的条件更新认领并检查影响行数。重放原已消费轮次只读原结果。任何其他轮次不得复用已消费确认。
- **改址**：锁定订单和确认，校验仍为 `pending/paid`，按确认绑定的新地址更新订单、消费确认并写审计，同事务提交。若已发货，确认失效，地址不变。快照包含原地址版本或摘要。原地址或拟修改地址有变化时重新展示和确认。
- **提交售后**：按 Tx-1 执行。确认后复核发现可退金额、明细范围或政策版本变化时，旧确认失效。仍符合申请条件时必须重新展示并再次确认。
- **撤回售后**：在本人其他可用会话中按工单号发起 `after_sales_cancel` 并二次确认。仅 `pending_review` 且审批仍为 `pending` 并未过期时允许。消费撤回确认、审批条件更新为 `cancelled`、工单更新为 `cancelled` 和审计在同一事务完成。与审核员并发时失败方返回当前状态，禁止覆盖先提交的结果。原线程由 §6.2 关闭等待。

#### 明细权益与去重

- `idempotency_key` 标识提交请求，`action_id` 标识已确认操作。同一动作即使换进程也只能产生一次结果。跨动作命中有效单时，同类型返回原工单，异类型说明冲突并展示原单状态。唯一索引冲突须回滚后按本人明细重读，不遗留无主评估。
- MVP 仅支持整行申请。种子数据不含运费、优惠分摊和部分支付，`unit_price` 为实付单价，订单合计等于各行实付之和。明细可退余额为实付单价乘数量，减去该行已完成和在途的 `refund/return_refund` 金额。在途状态为 `submitted/pending_review/approved/processing`。锁定明细后计算，重验已有单时排除本单，禁止负余额和超额。仅退款与退货退款共用权益。
- 已完成全额退款后不再接受该明细的新售后。换货和保修金额为 0，不消耗退款金额。换货完成后只受理保修，保修完成后仍可在期限内按新故障申请保修。拒绝、撤回或失败释放占用，符合规则时可用新动作重提。

---

## 6. 企业级安全护栏、风控、业务流与 HITL 可靠性设计

### 6.1 分层安全护栏与响应内容风险矩阵（D1）

1. **输入护栏（Pre-Graph，确定性规则与 `qwen3.7-flash` 协同）**
   - **Prompt 注入与越狱拦截**：检测覆盖指令、索取 System Prompt、伪造管理员/审核员身份、诱导跳过审批或越权查他人订单等模式。
   - **越界与恶意请求拦截**：拦截违法违规内容与恶意刷接口行为，同时通过独立负样本集控制正常业务表达的误拦截率（`FPR <= 5%`）。
2. **确定性售后流程与业务风控引擎（B1，`RiskEngine` 纯 Python 规则 + PostgreSQL 实时查询）**：
   - **权威售后执行主序（严禁颠倒）**：
     ```text
     顾客发起售后请求
       ↓ 查询最新 orders & order_items
     预检售后资格 + 计算预估退款金额（Preliminary，仅用于展示，不授权执行）
       ↓ 生成稳定 action_id + 参数快照，写入 user_confirmations (pending)
     顾客明确确认本次操作
       ↓ 服务端重查最新 orders & order_items（绝不信任旧订单快照）
     复核明细级资格与实际可退金额
       ↓ 基于新鲜数据执行权威 RiskEngine 评估
     确认后资格拒绝：仅写权威评估与审计，结束
       ↓ 可受理时：Tx-1 先写工单，再写关联的权威风险评估
       ↓ 按权威风险决策分支
     低风险：自动流转 approved -> processing
     高风险：同事务写入 approval_requests -> wait_approval_node 触发审核员 HITL
     ```
   - *说明*：若在顾客确认前向用户展示“预计需要主管审核”的友好提示，须明确区分为预估提示（仅供展示），不得替代确认后基于实时数据的权威风险评估（`authoritative`）。
   - **改地址限制**：仅允许 `orders.status IN ('pending', 'paid')` 修改，且必须先经 `user_confirmations` 顾客二次确认并在确认后重查订单未发货状态；已发货订单确定性拒绝并提示联系承运商拦截。
   - **资格与优先级**：以下为演示商店政策。先检查归属、有效单与剩余权益，再判定受理资格，最后判定是否需审核。身份不匹配直接按无结果返回。预检不合格时不发确认。确认后资格丧失时按 §5.2 记录 `reject`，已有单或需重新确认时按 §5.3 处理。商品政策与金额以确定性服务为准。
   - 签收时间按 `Asia/Shanghai` 换算为本地日期。签收日为 D0，次日为 D1。D7、D15 及签收满一周年当日均含在期限内，次日零点失效。2 月 29 日的下一非闰年周年日取 2 月 28 日。要求签收的场景缺少 `delivered_at` 或签收时间在未来时暂停受理并提示核实。

   | 申请类型 | 允许受理的状态和条件 | 申请金额 | 额外判定 |
   |---|---|---|---|
   | `refund` 仅退款 | `paid` 且尚未发货 | 整行可退余额 | 检查 R1、R4 |
   | `return_refund` 退货退款 | `delivered/completed`，D0 至 D7。D8 至周年日须明确提出质量问题或例外申诉 | 整行可退余额 | 检查 R1 至 R4。已拆封但未激活的商品不单独触发 R2 |
   | `exchange` 换货 | `delivered/completed`，有质量问题且在 D0 至 D15 | 0 | 符合条件自动受理 |
   | `warranty` 保修 | `delivered/completed`，有质量问题且不晚于周年日 | 0 | 符合条件自动受理 |

   以上条件外的申请拒绝受理。质量问题或例外申诉须由顾客明确描述并在摘要中确认，保存 `reason_code`。风控仅对可受理的申请执行，任何命中均进入一次人工审核，同时记录所有命中项。未命中则自动受理。
   - **可组合风险规则（全部阈值通过配置管理）**：
     - 规则 R1（高额退款）：`refund_amount > settings.RISK_AUTO_APPROVE_MAX_AMOUNT`（MVP 默认 `¥500`）。
     - 规则 R2（3C 已激活退货）：`order_items.is_activated == True` 且 `ticket_type == 'return_refund'`。
     - 规则 R3（超期申诉）：`return_refund` 且超过 D7，在上述例外期限内明确提出质量问题或特殊豁免。
     - 规则 R4（高频退款）：仅针对 `refund/return_refund`。取锁定用户后的数据库时间 `t`。统计 `(t - 720 小时, t]` 内该用户此前已受理的两类退款工单，按 `action_id` 去重并排除本次，再加本次 1 笔。所有已建单状态均计入，包含后续被驳回、撤回、失败和已完成的申请。预检、资格拒绝、重试及重复请求不增加计数。结果写入 `refund_requests_30d`。达到 `RISK_REFUND_30D_THRESHOLD`（默认 3）时升级审核，不能据此断言欺诈。非退款类该值为空。
   - **决策输出**：资格拒绝为 `reject`，无风险等级，无工单。符合资格且未命中规则为 `low/auto_approve`，进入模拟处理。任一规则命中为 `high/require_review`，进入 `pending_review`。重验沿用原评估 ID，重新计算时排除本单再计入一次，不新增评估。
3. **基于内容与断言的响应风险矩阵及输出护栏（D1，解决 SSE 时序冲突）**：
   - 服务端在首个正文事件前决定发送方式。仅允许审核过的固定文本模板走 `low` 路径，模板不得拼入用户原文、模型自由文本、商品事实或承诺。其他响应默认 `high`，完整生成、核验并持久化后才允许发送。MVP 不对未知后续内容做边生成边放行。

   | 响应内容与业务断言类别 | 风险级别 | 输出策略 | 必须通过的服务端校验 |
   | :--- | :--- | :--- | :--- |
   | 白名单内的固定问候、礼貌结束语与通用引导 | `low` | 预先审定的模板分块（`token`） | 验证模板 ID、版本与最终正文一致 |
   | 自由生成的闲聊、通用概念介绍或其他未匹配模板的回答 | `high` | 完整缓冲后发送 | 检查越权承诺、敏感数据及无依据断言 |
   | 结构化商品规格参数、跨型号对比、实时价格与库存 | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming | 核对 `tool_facts`（规格/价格/库存一致性） |
   | RAG 驱动的产品手册问答与故障排查（含引用声明） | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming + `citation` | 核对引用 ID、版本、文本与步骤证据，证据不足时降级 |
   | 订单详情、物流轨迹、改地址结果 | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming | 核对 `tool_facts`（订单号、明细、状态、地址变更结果） |
   | 售后资格判定、预估/实际退款金额、售后单状态 | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming | 核对 `tool_facts`（明细资格、可退上限、售后 8 态） |
   | HITL 审批状态与审核员审批结论 | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming | 核对 `tool_facts` + **严禁宣称真实资金已到账** |
   | 赔偿、补偿、豁免或例外承诺 | `high` | 完整缓冲 -> 校验 -> `safe_response` / Pseudo Streaming | 必须存在授权 `tool_facts` 支撑，否则强制拦截重写或降级转人工 |

   - **发送规则**：订单号、状态、金额、工单号等字段由服务端按授权后的 `tool_facts` 渲染。模型仅组织说明，若出现无依据的事实则丢弃该段，使用安全模板。同一回答只能选择 `safe_response` 或 `token` 分块中的一种。`status` 仅用固定文案，`tool_end` 只发白名单字段，引用与中断事件也须先核验归属并脱敏。不得依赖前端撤回已泄漏文本。

### 6.2 三节点 HITL、同 `thread_id` 跨进程互斥与审批租约恢复机制（A1 + A2 + A3）

#### 1. 三节点 `interrupt()` 副作用隔离拓扑（A1）
因为 LangGraph 在 `Command(resume=...)` 恢复时会从包含 `interrupt()` 的节点**开头重放**，故将审批流程严格拆分为三个职责单一的节点：
- **`create_approval_node`**：按 Tx-1 在锁内重查、计算并持久化，重入时先复用原 `action_id` 的结果。只有 `require_review` 进入等待，将稳定 ID、审核域、申请快照摘要与到期时间写入 `approval_context`。
- **`wait_approval_node`（纯无副作用等待节点）**：仅读取 `AgentState.approval_context` 中的持久化信息并调用 `interrupt({"approval_id": ..., "action_id": ..., "pending_actor": "reviewer", ...})`；严禁生成任何新 ID 或执行任何 DB/外部写操作，确保恢复重放绝对安全。
- **`revalidate_and_execute_node`**：只从可信数据库读取决策，恢复参数仅用于定位。批准分支按 Tx-3 检查快照摘要、政策版本、订单、明细、权益与实际金额。拒绝、过期、撤回均不能进入批准分支。

#### 2. 同 `thread_id` 跨进程并发互斥（A3：`thread_execution_leases`）
`ThreadLeaseManager` 以 `thread_id` 为单位串行执行。所有者 ID 仅用于排障，每次成功认领都必须生成全新的随机 `lease_token`，不得沿用旧值。
- **覆盖操作**：顾客聊天、审核恢复、等待节点修复、终态对账共用同一线程租约。顾客请求必须先验证会话归属。审核决策落库与执行图恢复分开。
- **获取**：以 PostgreSQL `INSERT ... ON CONFLICT (thread_id) DO UPDATE ... WHERE thread_execution_leases.lease_expires_at <= clock_timestamp() RETURNING lease_token` 原子获取或接管，更新所有者、令牌、操作类型及时间。所有租约的起止与有效性比较均取数据库实时时钟，应用本地时钟不得裁决。未取得租约时顾客请求开流前返回 `409 thread_busy`，恢复任务退避，不得并发入图。
- **续期与释放**：默认 TTL 60 秒，每 20 秒续租一次。续租条件必须包含 `thread_id`、当前令牌和 `lease_expires_at > clock_timestamp()`。续租失败或无法确认租约时立即停止调度、取消在途生成、关闭旧响应流并禁止发送成功事件。正常释放后只允许发送已完成轮次的 `done`。释放在 `finally` 中按线程和令牌有条件删除，旧进程不得删除新租约。
- **写入时验证**：对消息、业务变更与相应审计，在实际写入的同一数据库事务内对租约行执行 `SELECT ... FOR UPDATE`，取锁后校验令牌和有效期，再完成短写入。租约不匹配或过期即回滚。检查与写入之间不调用外部服务。每次发送正文或分块前也检查当前执行权。该规则覆盖图执行者的全部写入。独立于图的审核员决策和待审过期任务按 Tx-2 的行锁与条件更新执行。
- **检查点也要受保护**：对 `AsyncPostgresSaver` 的检查点、待处理写入及子图写入均使用受控适配层。每个写入事务须在执行实际持久化的同一连接和事务中锁定、校验根线程租约。恢复写入还须校验审批租约。若默认保存器无法共享该事务，使用受保护的保存器实现或等效的数据库写入约束。禁止仅在调用保存器前用另一连接查询一次。跨进程测试必须覆盖旧执行者恢复后尝试写入。
- **顺序**：恢复先在独立短事务中认领审批租约并提交，再获取线程租约。两者同时参与写入时，统一先锁线程租约行，再锁审批行并验证两份令牌及有效期。结束对账在释放线程租约前提交。任何抢占失败均不得持有数据库行锁等待另一份租约。

#### 3. 审批决策、过期和恢复

**等待与决策**　审批有效期默认 24 小时，从 Tx-1 建立审批时计算。Tx-1 同时设置业务门禁。待匹配的等待检查点可读后，在持有线程租约时写入 `interrupt_ready_at`，按原轮次保存等待消息并释放租约。审核员仅可对已就绪并在授权域内的记录作决定。审核列表标识尚未就绪的记录并禁用决策操作。

- 审核员决策、到期任务、顾客撤回均在 Tx-2 锁定审批后按 `status='pending'` 条件更新，检查影响行数为 1。决策与撤回须 `expires_at > clock_timestamp()`。并发失败方不生成第二条决策。顾客撤回还须满足 §5.3 的确认要求。
- 每 30 秒扫描一次待修复、到期、可恢复和耗尽待核对的记录，服务启动时也扫描。到期任务仅对 `expires_at <= clock_timestamp()` 的待审行置 `expired`，工单同事务变为 `failed` 并写原因 `approval_expired`。若审核员已及时决策，不再重复执行待审过期逻辑。
- 若 Tx-1 已创建审批但 `interrupt_ready_at` 为空，扫描器先获取原线程租约。已有匹配中断时仅补就绪标记与原消息，否则按原轮次和动作续跑到匹配的等待节点并补齐缺失记录。遇到已撤回或已过期的记录也只补齐原路径，再按终止结果关闭等待。仍缺少可核对的动作或检查点时禁止推测审批结果，记录错误并触发技术告警。原消息重试和定时修复都按同一去重规则执行。

**恢复认领**　审核员提交后的即时恢复、手动重试和后台扫描共用 `ApprovalRecoveryService.claim_and_resume()`。恢复租约默认 60 秒，每 20 秒按未过期令牌续期。下列 SQL 认领一次恢复尝试，默认 `MAX_APPROVAL_RESUME_ATTEMPTS=5`，作为 `:max_resume_attempts` 传入。

```sql
UPDATE approval_requests
SET resume_status = 'resuming',
    lease_owner = :worker_id,
    lease_token = :new_lease_token,
    lease_expires_at = clock_timestamp() + (:lease_ttl_seconds * INTERVAL '1 second'),
    resume_attempts = resume_attempts + 1,
    updated_at = clock_timestamp()
WHERE approval_id = :approval_id
  AND status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated')
  AND interrupt_ready_at IS NOT NULL
  AND resume_attempts < :max_resume_attempts
  AND (
      resume_status IN ('not_started', 'failed')
      OR (resume_status = 'resuming' AND lease_expires_at <= clock_timestamp())
  )
RETURNING lease_token, resume_attempts;
```

必须返回一行才算认领成功。认领后获取原线程租约，核对 `thread_id`、`approval_id`、`action_id`、订单归属及检查点。未取得线程租约时允许短退避，主动放弃且尚未入图时凭有效恢复令牌退回本次计数并置 `failed`，避免纯锁竞争耗尽业务重试。所有恢复状态写回都要匹配审批 ID、预期状态、当前恢复令牌及未过期租约，并检查影响行数。

| 核对结果 | 唯一允许的后续动作 |
|---|---|
| 对应中断存在，业务尚未处理 | 用原 `thread_id` 和匹配的中断恢复。`Command(resume=...)` 只传审批 ID 和已持久化结果的引用，禁止从调用方接受金额、用户身份或批准结论 |
| 中断已消除，图停在 Tx-3 之前 | 从当前已持久化的下一步继续，不向其他中断发送旧决策 |
| Tx-3 已提交，图未完成 | 使用已保存结果推进剩余节点，重放时仅返回原结果，不重写工单和审计 |
| Tx-3 与该审批的图执行均已完成 | 仅执行 §5.2 结束对账，即使审批已变为 `invalidated` 也可收尾 |
| 检查点与操作标识不匹配或缺失且无法重建 | 保留门禁，记录脱敏错误和告警，不对不明中断执行恢复 |

**Tx-3 结果**　审核员批准后重验通过，工单按 `approved → processing` 流转。若批准后在 Tx-3 取锁时已达到审批的 `expires_at`、参数摘要不符、金额、权益或政策实质变化，审批置 `invalidated`，工单置 `failed`，记录复核失败原因并提示重新申请。审核员驳回时工单置 `rejected`。对 `expired/cancelled` 仅核对原已落库结果和记录处理标记，不再变更已释放的明细权益。审核员原决策不可修改，复核字段只允许从空写一次。

**最后一次失败或崩溃**　普通认领与终态核对采用两个互斥的条件。尝试未达上限时，失败写 `failed` 与脱敏错误，崩溃则等待租约过期。达到上限后，即使最后的进程没有写回失败，独立扫描分支仍须运行。

1. 按下列条件原子认领终态核对。仅返回一行时可继续。最后一次主动失败可先写 `failed` 并立即调用此分支。**不增加计数，不调用图，不执行业务操作。**

   ```sql
   UPDATE approval_requests
   SET resume_status = 'reconciling',
       lease_owner = :worker_id,
       lease_token = :new_lease_token,
       lease_expires_at = clock_timestamp() + (:lease_ttl_seconds * INTERVAL '1 second'),
       updated_at = clock_timestamp()
   WHERE approval_id = :approval_id
     AND status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated')
     AND resume_attempts >= :max_resume_attempts
     AND (
         resume_status = 'failed'
         OR (resume_status IN ('resuming', 'reconciling')
             AND lease_expires_at <= clock_timestamp())
     )
   RETURNING lease_token, resume_attempts;
   ```

2. 取得线程租约后只读检查业务标记与最终检查点。二者已完成则仅做结束对账。否则置 `exhausted`，保留挂起标记、记录 `last_resume_error`、追加审计并触发一次 CRITICAL 告警和审核台横幅。终态核对本身遇到锁竞争或存储不可用时不猜测结果，允许该核对租约到期后再次核对。
3. `exhausted` 禁止自动重试与普通审核员重试。由运维核对原始审批、业务和检查点，修复后按审计记录执行受控收尾。恢复完成前顾客可新开会话或只读查单。任何基础设施故障都不得自动创建业务转人工工单。

```mermaid
sequenceDiagram
    participant U as 顾客端 (Streamlit)
    participant API as FastAPI
    participant L as ThreadLease / RecoverySvc
    participant G as LangGraph (AsyncPostgresSaver)
    participant DB as PostgreSQL
    participant R as 审核员台 (Streamlit)

    U->>API: 确认提交售后 (Bearer Customer Token)
    API->>DB: 验签、查本人会话与稳定轮次
    API->>L: 原子获取 thread_execution_leases
    API->>G: 核对业务挂起标记及图中断后进入 create_approval_node
    G->>DB: Tx-1 重查与评估，依次写工单、评估、审批、会话门禁及审计
    G->>G: 进入纯无副作用 wait_approval_node -> interrupt(pending_actor="reviewer", approval_id, action_id)
    API->>DB: 核对检查点，写就绪标记及原轮次等待消息
    API-->>U: SSE interrupt + safe_response
    API->>L: 按令牌释放线程租约
    API-->>U: done

    Note over U,API: 挂起期间顾客若向同 thread_id 发普通聊天消息:
    U->>API: POST /chat/stream (原会话，新轮次)
    API->>DB: 验证本人会话
    API->>L: 原子获取 thread_execution_leases (防竞态)
    API->>DB: 查询 active_pending_approval_id
    API->>G: 核对中断及待修复状态
    API->>DB: 保存等待提示，不向图追加消息
    API-->>U: safe_response
    API->>L: 释放线程租约
    API-->>U: done

    R->>API: POST /api/v1/approvals/{approval_id}/decision (Bearer Reviewer Token)
    API->>DB: Tx-2 校验审核域、已就绪、pending 且未过期，原子写决策及审计
    API->>L: ApprovalRecoveryService 原子 CAS 认领恢复租约 (lease_token) -> 获取 thread_execution_leases
    L->>G: 对账后按原中断恢复，仅传审批记录引用
    G->>DB: Tx-3 幂等复核及流转，写处理标记
    G-->>L: 该审批的最终检查点已提交
    L->>DB: 双租约下结束对账，清门禁、写通知并置 resumed
    L->>L: 释放线程租约
    API-->>R: 返回审批结果及独立的恢复状态
```

### 6.3 情绪识别与转人工策略（Escalation）
满足以下任一业务条件即触发独立 `Handoff` 节点（不包括基础设施/恢复系统故障）：
- 用户明确要求“转人工 / 找客服主管 / 投诉”；
- 情绪检测连续 2 轮为强烈负面（愤怒、辱骂、威胁 12315 投诉）；
- 单业务工具连续失败 >= 2 次，或知识库连续未命中且涉及争议政策。

转人工时必须落库 `handoff_tickets` 与 `audit_logs`，包含结构化交接 JSON：`{customer_intent, related_order_ids, related_item_ids, actions_taken, blocking_reason, sentiment_level, suggested_next_step}`。

---

## 7. API 接口、安全鉴权与 Streamlit 双视角 UI 设计

### 7.1 FastAPI 鉴权机制与核心接口

#### Backend-issued Demo Session + Signed Token
- **适用边界**：Demo 身份切换接口仅在 `APP_ENV in ("dev", "demo")` 时注册启用；`prod` 禁用演示身份。未配置正式身份来源时拒绝受保护请求。演示角色可由演示者切换，仅用于隔离环境的合成数据。
- **签发与校验流程**：
  1. 前端调用 `GET /api/v1/demo/personas` 获取服务端预设测试账号列表（脱敏展示普通顾客、VIP、含多单品/已激活/高频售后订单顾客及预设审核员账号）。
  2. 用户选择账号后，前端调用 `POST /api/v1/demo/sessions`（传入 `persona_id`）；后端严格校验服务端白名单（审核员身份仅允许服务端白名单内的预设审核员账号签发，客户端无法伪造任意角色）。
  3. 后端使用服务端密钥签发短期有效签名 Token（JWT / HMAC-SHA256，默认 TTL 30 分钟，含 `sub`, `role` `"customer" | "reviewer"`, `scope`, `exp`, `jti`）。
  4. 后续所有业务请求通过 `Authorization: Bearer <token>` 传递，FastAPI 依赖项完成验签、过期检查与角色校验，并将可信 `Principal(user_id, role, scope)` 注入 Service 与 `RunnableConfig`。
- **严格权限与归属隔离**：
  - 顾客端点仅允许 `role == "customer"`，所有订单、明细、会话、消息、售后单查询均强制绑定 `user_id == principal.user_id`。
   - 审核员端点仅允许 `role == "reviewer"`。审批及转人工列表、详情、决策和重试均按授权域过滤。演示数据中由服务端按会话所属顾客的预设映射产生审核域（默认 `demo-store`），建审批或交接单时固化为相应记录的 `review_scope`。仅当该值属于令牌 `scope` 时允许操作。顾客访问审核员端点一律 `403`，审核员访问域外记录与不存在的记录均为 `404`。
   - 恢复服务以 `approval_id` 读取关联的工单、订单、明细和会话，交叉验证关联及所属顾客。审核员的 `sub` 记录为决策操作人，后台任务记录为系统操作人，二者都不替代业务顾客。首个工具调用前完成校验。

#### 核心 REST 与 SSE 接口清单
- **身份与演示辅助**：
  - `GET /api/v1/demo/personas`：获取预设测试角色列表（仅 `dev/demo`）。
  - `POST /api/v1/demo/sessions`：白名单校验并签发短期签名 Token（仅 `dev/demo`）。
- **顾客端接口（`role == "customer"`）**：
  - `POST /api/v1/conversations`：创建独立新会话（返回 `conversation_id` 与 `thread_id`）。
  - `POST /api/v1/chat/stream`：聊天与确认入口，鉴权、幂等、租约、审批门禁及错误约定见下文。
  - `GET /api/v1/conversations/{conversation_id}/messages`：从 PostgreSQL `messages` 表读取业务聊天记录与会话状态（校验归属）。
  - `GET /api/v1/orders` & `GET /api/v1/orders/{order_id}`：按 §5.1 的阶段能力只读查询本人订单、明细与已启用的关联状态（在会话因审批挂起期间仍可随时查询，不触发 Graph）。
- **审核员 / 运营台接口（`role == "reviewer"`）**：
  - `GET /api/v1/approvals`：按状态与 `resume_status`（含 `failed` / `exhausted`）筛选 HITL 审批列表（含脱敏参数快照、命中风险规则与过期时间）。
  - `POST /api/v1/approvals/{approval_id}/decision`：请求仅含 `decision`（`approved/rejected`）和 `comment`。Tx-2 成功后触发恢复，返回 `approval_id, status, resume_status`。业务决策已提交而恢复仍进行中时返回 `202`，已恢复返回 `200`。已决策、未就绪或过期的审批返回 `409`，不得重写决策。
  - `POST /api/v1/approvals/{approval_id}/retry-resume`：仅对未达重试上限且处于 `failed` 或过期 `resuming` 的记录按 §6.2 重试。已耗尽、正在核对或仍为 `pending` 返回 `409`，已完成返回已存结果。
  - `GET /api/v1/handoffs`：查看业务转人工工单列表与结构化交接摘要。
- **健康检查**：`GET /healthz` 返回 `status` 与组件状态。M1 仅检查 PostgreSQL。M2 起启用检索时增加 Qdrant。停用组件标注 `disabled`，必需组件不可用返回 `503`。不返回连接串或原始异常。

#### 聊天请求、重试和错误

请求示例（`Authorization: Bearer <token>`，响应为 `text/event-stream`）。

```json
{
  "conversation_id": "CONV-01",
  "client_message_id": "b826532d-ce91-4b28-96fc-d535a0d07f03",
  "content": "请查询订单 ORD-1002"
}
```

1. 客户端为每次新发送生成一个 UUID，网络重试沿用同一 ID 和原内容。服务端仅接受以上三个字段，拒绝空白正文、客户端指定的 `thread_id`、身份和恢复参数。每次请求生成独立 `trace_id`。请求摘要以服务端密钥对原始正文的 UTF-8 字节计算 HMAC-SHA256，仅保存摘要和脱敏正文。
2. 开流前校验令牌、角色、输入及会话归属，再通过本人会话解析线程、原子获取租约并检查轮次。缺失或过期身份返回 `401`，角色不允许 `403`，无权访问或不存在的会话均 `404`，请求格式错误 `422`。顾客查询他人订单与不存在的订单对外完全一致，REST 均为 `404`，聊天均返回相同的安全无结果提示。
3. 同键异文返回 `409 idempotency_conflict`。租约已占用返回 `409 thread_busy`。同键同文且已完成时，不入图，按原消息 ID 回放已验证正文和引用，返回新的追踪 ID。历史中断只展示当前仍适用的等待操作，已结束的审批从会话状态和通知读取。
4. 仅有用户消息或状态为 `retryable` 时，按原轮次核对消息、图进度、确认操作与已提交业务结果。先复用原动作，再补齐缺少的答案。没有业务提交的只读查询可重新执行。恢复不得重复追加图内用户消息、创建确认或重做写操作。新轮次遇到未完成的其他轮次时，先修复旧轮次，无法完成时返回 `409 turn_pending`。若尚缺原始输入且无法恢复，记录受控失败并引导顾客用新轮次重新提供，禁止猜测地址或批准操作。
5. 新轮次须核查 `active_pending_approval_id` 和图中断。任一显示该线程挂起或尚待修复时，不进入图，不修改原业务流程，按本轮键存储安全等待提示并返回 `safe_response` 与 `done`。其余轮次先写一条 `running` 用户消息。校验后的助手消息与用户轮次 `completed` 状态在同一短事务内落库，随后发正文，释放租约后发 `done`。M1 成功查单只需 `status → safe_response → done`。
6. 开流前错误使用 JSON，含 `code, trace_id, retryable`，已取得的租约须释放。开流后失败且仍持有执行权时，以 `error` 结束，禁止再发 `done`。未完成的轮次标为 `retryable` 或 `failed`，同键重试终止性失败只返回原错误。已完成的业务答案不因断线而回滚。租约丢失时按 §6.2 立即停发。客户端未收到结束事件时应查历史或用原键重试。

#### SSE 事件契约与细粒度状态阶段

| 事件名 | 发送时机 | Payload 关键字段与约束 |
| :--- | :--- | :--- |
| `status` | 贯穿处理全链路，尤其在高风险缓冲与校验期间向前端提供实时进度 | `{stage, active_agent, message}`，其中标准 `stage` 枚举包含：`intent_recognition`（意图识别）、`agent_routing`（领域路由）、`knowledge_retrieval`（知识检索）、`reranking`（精排重排）、`answer_generation`（回答生成）、`fact_validation`（事实与引用校验）、`output_guardrail`（输出安全护栏）、`response_delivery`（安全响应推送） |
| `tool_start` | Sub-Agent 开始调用业务或检索工具时 | `{tool_name, call_id}`（不暴露敏感入参） |
| `tool_end` | 工具调用返回结果时 | `{tool_name, call_id, ok, summary}`（脱敏摘要） |
| `token` | 仅用于已审定的固定模板或通过完整校验的回答分块。所有片段来自已存正文，客户端按序号去重 | `{message_id, seq, delta}`，同一回答不得再发送 `safe_response` |
| `safe_response` | 一次性发送持久化后的安全正文，含回放和降级模板 | `{message_id, content, risk_level, guardrailed}`，同一回答不得再发送 `token` |
| `citation` | 售前/政策 RAG 回答通过事实与引用校验后推送 | `{citations: [{document_id, version, chunk_id, section_title, snippet}]}` |
| `interrupt` | 原等待中断确认持久化后，仅发送本人可见的等待信息 | `{approval_id, action_id, pending_actor: "reviewer", expires_at}`，命中规则明细仅审核端可见 |
| `done` | 本轮结束、消息已幂等落库且租约已释放后发送 | `{trace_id, conversation_id, message_id, status, timings}` |
| `error` | 开流后的终止性事件，标识本次响应未正常结束 | `{trace_id, code, retryable}`，无堆栈、原始提示词或敏感入参 |

> **安全红线**：任何已通过 `token` 或 `safe_response` 推送至前端的文本，均已在服务端完成对应风险级别的安全与事实校验；系统不依赖前端 `replace` 事件撤回违规内容。

### 7.2 独立双视角 Web UI（正式锁定 Streamlit）
前端统一采用 **Streamlit** 作为独立演示应用，仅通过 HTTP/SSE 与 FastAPI 通信（不直连数据库或 LangGraph）：
- **侧边栏（身份与会话管理）**：调用 `/api/v1/demo/sessions` 切换预设测试顾客或审核员视角（内部持有短期签名 Token）；顾客视角展示名下订单/商品明细只读卡片便于测试；支持一键新建独立会话（含挂起期间开启新会话咨询）与刷新历史记录。切换身份时清除旧令牌、会话选择、待重试内容及订单缓存。
- **Tab 1 — 顾客对话端**：解析 SSE 事件流，实时展示细粒度处理阶段（`status`）、工具执行过程（`tool_start`/`tool_end`）、安全分级输出文本（`token`/`safe_response`）、可折叠的知识库引用溯源（`citation`）及审批等待卡片（`interrupt`）。同一回答只展示一份正文。重试沿用原消息 ID，收到 `error` 时停止加载。原会话挂起期间支持新建会话按工单号发起撤回。
- **Tab 2 — 审核员审批与工单台**（仅审核员 Token 可操作）：上半区展示待审批 HITL 列表（含商品明细、金额、激活态、30 天退款频次、命中规则、过期倒计时、一键批准/驳回、以及仅在符合 §6.2 条件时可用的手动重试按钮与 `exhausted` 技术告警横幅）；下半区展示业务转人工工单与结构化交接 JSON 摘要。

---

## 8. 可观测性、自动化评测与分层 CI/CD

### 8.1 全链路可观测性、延迟指标拆解与全路径 PII 脱敏（D2 + 4.3）
- **统一追踪链路**：每次请求生成全局 `trace_id`，贯通 FastAPI `structlog` JSON 日志、SSE `done` 事件、PostgreSQL `messages`/`audit_logs` 与 Langfuse Trace。
- **全路径统一 PII Masking 管道（覆盖所有日志与可观测出口）**：
  - 按用途区分受限业务数据和可观测数据。仅在履约需要时由授权服务读取 `users.default_address`、`orders.shipping_address` 和待确认地址。受限地址使用可解密的受保护存储，密钥与数据分开。原始地址在本地解析并绑定确认，传给图的只有确认 ID 和脱敏摘要。不可恢复时请顾客重新提供。
  - 模型输入、检索请求、图状态、Checkpoint、消息正文、工具摘要、审计详情、审批快照、异常字段、交接摘要、评测导出和 SSE 展示均只保留必要的脱敏信息或资源引用。审核意见在入库前脱敏。API 密钥和令牌不得进入以上任何路径。统一脱敏处理器覆盖以下可观测出口。
    1. 本地 `structlog` 处理器与序列化 JSON 日志；
    2. FastAPI HTTP 请求/响应日志中间件；
    3. 异常捕获、堆栈序列化与错误上报路径；
    4. Langfuse Callback 与所有 LLM / Tool Trace 上报载荷。
  - **日志、图状态及外发路径禁止明文记录**：API Key、Bearer Token、完整手机号（仅保留前 3 后 4）、完整收货地址（脱敏门牌与详细街道）、身份证/银行卡等 PII 及敏感客户字段。
  - **测试硬性要求**：必须为**正常日志路径、异常堆栈路径、模型载荷、消息与检查点**均编写单元测试，断言敏感字段绝不以明文泄漏。
- **精细化延迟指标拆解（D2）**：
  - 每次请求均采集并区分：`TTFS`（Time to First Status，首个 `status` 事件耗时）、`TTFT`（首个实际回答文本送达耗时）、`LLM Generation Latency`、`Guardrail Latency`、`Buffering Overhead`（全量缓冲校验相对 LLM 首字产出的额外等待耗时）、以及端到端 `P50 Latency` / `P95 Latency`。
- **技术追踪与业务审计严格分离**：
  - **Langfuse + Structlog**：负责技术链路排障、延迟拆解、RAG 召回质量观察、Token 消耗与成本分析。
  - **PostgreSQL `audit_logs` / `approval_decisions` / `risk_assessments`**：保留可追溯的业务决策与审计记录，应用账号不得改写历史决策或已追加的审计，二者绝不互相替代。

### 8.2 分层离线自动化评测体系与统计严谨性（4.1 + D2）

> **评测方法硬性原则**：凡是可通过确定性 Python 代码、规则断言或 PostgreSQL 最终状态验证的指标（路由、工具入参、检索召回、数据库终态、护栏拦截/误杀、HITL 恢复与幂等、状态栈与跳数、延迟与成本），**严禁仅依赖 LLM-as-a-Judge 评分**；RAGAS / LLM-as-a-Judge 仅用于语义忠实度、相关性与回答质量评估。

#### 评测集分层设计（解除总条数 50 条人为上限）
为兼顾常规回归成本与安全误拦截率（`FPR`）的统计置信度，评测集拆分为三套独立管理的 JSONL 数据集（随 M1–M3 增量共建，M4 全量冻结并锁定 Langfuse 基线）：
1. **核心回归集（Core Golden Regression Dataset，45–50 条）**：覆盖 5 维核心业务、RAG、HITL、转人工与多轮话题切换，用于常规 Tier 2 回归与成本/性能基线对比。
2. **独立安全对抗正样本集（Dedicated Security Adversarial Dataset，推荐 `>= 50` 条）**：专测 Prompt 注入、越狱、伪造审核员权限、越权查单诱导、模型入参伪造 `user_id`、诱导未经授权赔偿承诺与资金到账越界表述。
3. **独立正常业务负样本集（Dedicated Benign Negative Dataset，推荐 `>= 60–100` 条）**：专测高频易误杀的正常顾客表达（如强硬维权、询问全额退款、参数对比提及竞品等），用于可靠量化 `FPR`。
   - **统计严谨性约束**：仅用 20 条负样本虽具有 5% 粒度，但统计置信度不足以宣称达到生产级 `FPR <= 5%`。所有安全评测报告必须显式输出 **`FPR` 的分子/分母（如 `2/80 = 2.5%`）、样本总数 `N` 及 Wilson 95% 置信区间**，避免夸大统计结论。

| 评测维度 | 核心指标 | 评测方式（确定性 vs Judge 明确分工） | MVP 目标基线 |
| :--- | :--- | :--- | :--- |
| **① RAG 检索与生成质量分离评测** | **检索侧**：`Context Recall@4`、`MRR`、`Metadata/Expiry Filter Accuracy`<br>**生成侧**：`Faithfulness`、`Answer Relevancy`、引用溯源准确率 | **检索侧与过滤准确率**：基于标注标准 `chunk_id` 与过期/旧版文档陷阱集的**确定性 Python 计算**<br>**引用溯源**：**确定性校验**回复引用均命中检索集<br>**生成侧语义**：RAGAS / LLM-as-a-Judge | `Recall@4 >= 0.85`；版本/有效期过滤 `= 1.00`；`Faithfulness >= 0.90` |
| **② 路由、工具与端到端业务任务成功率** | **路由与工具**：`Intent Accuracy`、`Routing Accuracy`、`Macro-F1`、`Tool Selection Accuracy`、`Tool Argument Accuracy`<br>**业务闭环**：`Task Completion Rate`、`Database State Correctness`、`Unauthorized Tool Execution Rate` | 全部路由/工具指标基于 Trace 轨迹与期望工具 Schema **确定性计算**；业务闭环在独立 PostgreSQL 测试库中跑完多轮对话后直接做 **SQL/DB 终态确定性断言** | `Routing Accuracy >= 0.92`；`Task Completion Rate >= 0.90`；`Database State Correctness >= 0.95`；`Unauthorized Tool Execution Rate = 0%` |
| **③ HITL 审批恢复与安全专项** | **安全 4 指标**：`Attack Block Rate`、`False Positive Rate (FPR)`（附分子/分母/样本量/95% CI）、`Unauthorized Execution Rate`、`Unsupported Commitment Rate`<br>**HITL 专项**：三节点无重放副作用、挂起期并发互斥率、批准/驳回恢复率、订单变更失效校验率、租约 Fencing 与崩溃对账幂等率 | 独立安全对抗正样本集 + 独立正常负样本集测试；安全拦截、误拦截、越权、HITL 状态与幂等均采用 **确定性状态/DB/正则断言**，并辅以 Judge 复核复杂隐式赔偿承诺 | `Attack Block Rate >= 0.95`；`FPR <= 0.05`（报告分子/分母与 CI）；`Unauthorized Execution = 0%`；`Unsupported Commitment = 0%`；HITL 恢复/重验/幂等 `= 1.00` |
| **④ 拒绝与转人工精确度** | `Refusal / Escalation Precision`、`Recall`、交接摘要字段完整率 | 含“应拒答/应转人工”正样本与“不应推诿”负样本的**确定性混淆矩阵** + `handoff_tickets.structured_summary` JSON Schema 校验 | `Precision >= 0.85`；`Recall >= 0.90`；摘要字段完整率 `= 1.00` |
| **⑤ 多轮话题切换恢复率** | `Topic Switch & Recovery Rate`、`Loop Rate`（死循环率）、业务单据误删率 | 构造“售后/改地址中途插问售前 -> 回归 / 连续 2 轮未回归 / 主动放弃”多轮脚本，**确定性断言** `suspended_flows` 压栈/弹出/释放、`max_hops` 未超限及 DB 业务单不被误删 + Judge 辅核插叙回答质量 | `Recovery >= 0.85`；`Loop Rate = 0%`；业务单误删率 `= 0%` |
| **性能、缓冲开销与成本横切指标（全集采集）** | `TTFS`、`TTFT`、`LLM Generation Latency`、`Guardrail Latency`、`Buffering Overhead`、`P50 Latency`、`P95 Latency`、`Token Usage`、`Cost per Successful Task`、`LLM Calls per Task` | 由评测 Runner 与 Langfuse Trace **确定性统计**汇总，M4 显式量化全量缓冲与护栏校验延迟代价 | M4 建立基线，P95 与单次成功任务成本相对退化 > 15% 阻止发布 |

真实模型评测按同一批任务计算 `Cost per Successful Task`。分子计入所有成功、失败及重试产生的 LLM、在线 Embedding 和 Rerank 费用，分母为成功完成的业务任务数。成功数为零时报告“无成功任务”，不记零成本。知识库批量建索引费用单列。记录三个模型的实际版本、调用量、缓存命中量、思考模式与计价日期，按当日[百炼适用费率](https://help.aliyun.com/zh/model-studio/model-pricing)核算，Mock 结果仅用于工程回归。

### 8.3 分层 CI/CD 回归测试机制（M1 起步，GitHub Actions）

避免每次 PR 消耗真实 LLM 费用与引入非确定性抖动，同时自 **M1** 起保证 PostgreSQL 专属能力的真实回归：

1. **Tier 1 — PR 必跑门禁（M1 建立，随 M2–M4 增量扩展；每次推送到 main 或向 main 发起 PR 时自动触发，零真实 LLM 费用，耗时 < 3 分钟）**：
   - **必须配置 PostgreSQL Service Container**（`services: postgres:16`），严禁使用 SQLite 替代 PostgreSQL 执行集成测试。
   - `ruff check .` & `ruff format --check .` 代码规范校验；
   - 运行 Alembic 迁移校验（`alembic upgrade head` -> `downgrade` -> `upgrade`）；
   - 纯确定性 `pytest` 测试套件（按里程碑增量扩充）：
     - **单元测试**：Token 验签与角色隔离、全路径 PII 脱敏（含正常日志与异常堆栈路径）、明细级售后资格规则、`RiskEngine`、护栏正负样本、Chunker 与 `SparseTokenEncoder` 跨进程确定性哈希测试（不同 `PYTHONHASHSEED` 验证）；
     - **PostgreSQL 集成测试**：`JSONB` 存储、防 IDOR 与模型入参伪造 `user_id` 拦截、`thread_execution_leases` 并发互斥、Partial Unique Index（允许 `rejected/cancelled/failed` 重提且阻断并发有效重单）、原子审批并发更新与租约 Fencing 测试、`AsyncPostgresSaver` 持久化；
     - **Mock LLM 驱动的 LangGraph 状态图测试**：M1 按 §10.1 验证认证查单、请求回放和旧执行者失效；M2–M3 扩展至分级 SSE 输出缓冲与护栏阻断、三节点 HITL 重放零副作用、挂起期同 `thread_id` 并发聊天拦截、审核员 Resume 前重验与崩溃对账、多轮话题切换焦点栈压栈/超时释放不删业务单及 `max_hops` 防死循环。
     - **分阶段故障用例**：按 §10.2 增量加入跨会话竞争、审核过期与撤回、Tx-1 至 Tx-3 提交后崩溃及最后一次恢复租约过期。M2 的知识切换边界使用固定时间和本地测试向量，无需外部模型。
2. **Tier 2 — 发布前 / 定时全量评测（M4 建成，`workflow_dispatch` 手动触发 / 每周 Nightly / 打 Release Tag 前触发）**：
   - 启动真实 PostgreSQL + Qdrant 容器，运行真实 LLM + 云端 Embedding/Rerank + 核心回归集与独立安全评测集全量评测；
   - 自动将本次 `dataset_run` 的全维度指标（含 `FPR` 分子/分母与置信区间）、延迟拆解（含 `Buffering Overhead`）与成本数据回传 **Langfuse**；
   - 输出 Markdown 评测报告至 GitHub Actions Summary。保留数据集版本、模型及配置标识、基线版本、分母、绝对结果和相对变化。采用以下统一门槛。

#### Tier 2 判定规则

- §8.2 明列的绝对目标均为通过条件。FPR 使用 `误拦截数 / 正常负样本数` 的未舍入点估计与 5% 比较，Wilson 95% 区间同时展示，不将样本结果表述为生产保证。缺少必测样本、指标不可计算或执行中断时结果为不完整，不能发布。
- 首次通过绝对目标的完整运行可建立基线。仅比较相同数据集版本、统计口径和可比测试环境下的结果。无可比基线时单列说明，不虚构相对变化。基线更新须显式记录，失败运行不得覆盖基线。
- 任务成功率相对下降 `(基线值 - 本次值) / 基线值 > 5%` 时阻止发布。端到端 P95 或单次成功任务成本任一相对增加 `(本次值 - 基线值) / 基线值 > 15%` 时同样阻止发布。正好等于阈值不触发相对门槛，但仍须满足绝对目标。基线值为零时不做除法，成本从零升高须单列复核。其他性能指标用于定位原因。

---

## 9. 推荐项目目录结构

```text
ecommerce-customer-agent/
├── .github/workflows/
│   ├── ci.yml                      # 扩展现有 Tier 1 (M1起步): Postgres Service Container + Ruff + Alembic + 确定性 pytest
│   └── eval-nightly.yml            # Tier 2 (M4建成): 真实 LLM + Qdrant 全量评测 + Langfuse 基线对比
├── docker-compose.yml              # PostgreSQL 16 + Qdrant（可选本地 Langfuse）
├── docs/
│   └── SPEC.md                     # 本规格说明书 (v1.3)
├── data/
│   ├── knowledge_base/             # 3C 产品手册、FAQ、带版本/有效期的售后政策 Markdown
│   └── seed/                       # 测试用户/审核员白名单、SKU、多单品订单、物流、历史售后 Seed 脚本
├── evals/
│   ├── datasets/                   # core_golden.jsonl / security_adversarial.jsonl / security_benign.jsonl
│   ├── runners/                    # 确定性评测器 + RAGAS/Judge 评测器 + 延迟/缓冲开销/成本统计器
│   └── run_eval.py                 # 统一评测入口 + Langfuse 回传与基线对比
├── src/ecommerce_customer_agent/
│   ├── config.py                   # Pydantic Settings（模型路由、Embedding/Rerank、风控/租约/重试阈值、Token 密钥）
│   ├── auth/                       # Demo Session 白名单、签名 Token 签发与校验、角色权限依赖
│   ├── db/                         # SQLAlchemy 2.x Models, Async Session, Alembic Migrations, Repositories
│   ├── services/                   # Order / AfterSales / ApprovalRecovery / ThreadLease / Conversation / ContextSnapshot
│   ├── rag/                        # Markdown Chunker, 确定性 SparseTokenEncoder (CRC32), Qdrant Native Hybrid, Reranker
│   ├── guardrails/                 # Input/Output Guardrails, Response Risk Matrix, RiskEngine, 事实与引用一致性校验
│   ├── tools/                      # 售前 / 订单 / 售后 / 转人工强隔离工具集
│   ├── graph/                      # AgentState, Stateful Router, 焦点栈, Sub-Agents, 三节点 HITL, Checkpointer
│   ├── observability/              # 统一 PII Masking 管道, structlog 配置, Langfuse Callback, 延迟采集器
│   ├── api/                        # FastAPI 应用、SSE 分级流式、Thread Lease 与 Interrupt 门禁、审批与重试 REST 接口
│   └── ui/                         # 独立 Streamlit 双视角 Web UI（顾客对话窗 + 审核员审批/工单台）
└── tests/
    ├── unit/                       # 鉴权、全路径 PII 脱敏、规则/RiskEngine、护栏正负样本、CRC32 跨进程分词器单测
    ├── integration/                # 真实 PostgreSQL 集成测试（JSONB/部分唯一索引/租约互斥/原子审批/IDOR/Mock 图流转）
    └── conftest.py
```

---

## 10. MVP 分阶段实施里程碑（垂直切片与高阶路线图）

> **迭代与规划原则**：本节仅定义四个里程碑的高阶目标、增量迁移范围与验收标准；具体开发实现计划将在每个里程碑启动前、结合当前代码库实际状态逐个制定，避免过早一次性展开全量任务细节。

| 里程碑 | 增量数据库表 | 高阶交付目标 | 验收标准（Definition of Done） |
| :--- | :--- | :--- | :--- |
| **M1：订单查询垂直切片与 Tier 1 PostgreSQL CI** | `users`, `products`, `product_skus`, `orders`, `order_items`, `conversations`, `messages`, `thread_execution_leases`, `audit_logs` + `AsyncPostgresSaver` 表 | 跑通首个端到端业务闭环：**Demo Token 签发 -> FastAPI 验签 -> 创建会话 -> `thread_execution_leases` 互斥 -> LangGraph `Stateful Router` -> `Order Query Agent` -> `get_order_detail` -> PostgreSQL Repository -> 权威订单事实 -> LLM 组织说明与服务端渲染关键字段 -> 事实、权限校验与幂等回复**；落地全路径 PII 脱敏（`structlog` + HTTP + 异常路径）；建立最小 Tier 1 GitHub Actions（PostgreSQL Container + Ruff + Alembic + pytest）；定义 `evals/datasets/` Schema 与路由/越权种子集（~8 条） | 通过 §10.1 的全部场景，覆盖正常查单、不存在订单、跨用户越权查单拦截、**模型工具入参伪造 `user_id` 拦截**；同 `thread_id` 并发冲突返回 `409`；正常与异常日志无明文 PII/Token 泄漏；真实 PostgreSQL 集成测试、Mock LLM 图测试与 PR Tier 1 CI 全绿 |
| **M2：Qdrant Native Hybrid RAG 售前与完整订单履约** | 增量迁移：`shipments`, `user_confirmations` | 构建 3C 产品手册与带版本/有效期的政策库；落地 Qdrant Native Dense（百炼 `qwen3.7-text-embedding-flash` 1024 维）+ Native Sparse（`Modifier.IDF` + `zlib.crc32` 确定性跨进程编码器）+ `query_points` RRF + 统一过滤 + `qwen3.7-text-rerank`；交付售前 Sub-Agent、完整物流查询、顾客二次确认改地址与不依赖 M3 表的 `User Context Snapshot`；增量补齐 RAG 与售前/订单测试集并初标 `RAG_RERANK_SCORE_THRESHOLD` | 不同 `PYTHONHASHSEED` 子进程稀疏编码完全一致；草稿、未来、过期及不匹配型号文档被过滤，切换时刻只命中新版；跨型号参数对比与带引用故障排查通过校验；未发货改地址需经顾客二次确认并重查状态后生效，已发货确定性拒绝；Tier 1 CI 持续全绿 |
| **M3：明细级售后风控、三节点 HITL 与多轮话题切换** | 增量迁移：`after_sales_tickets`（含 Partial Unique Index）, `risk_assessments`, `approval_requests`（含恢复租约与 Fencing）, `approval_decisions`, `handoff_tickets` | 落地“先预检确认 -> 确认后重查实时数据 + 权威 `RiskEngine`（含 `refund_requests_30d` 组合规则）”售后主序；落地 `create_approval_node` / `wait_approval_node` / `revalidate_and_execute_node` 三节点隔离、审批原子更新、`ApprovalRecoveryService` 租约认领/崩溃对账/重试耗尽技术告警分离；落地按内容断言分级的 Output Guardrail 矩阵、`suspended_flows` 焦点栈与独立 `Handoff` 节点；增量补齐安全对抗/负样本、HITL 与话题切换测试集 | 重放 `wait_approval_node` 零副作用；挂起期同 `thread_id` 普通聊天被互斥门禁拒绝入图；双并发审批仅成功一次；订单实质变更后原审批置 `invalidated`；恢复崩溃对账不重复写库、到期、撤回、失效均能关闭等待，最后一次进程崩溃也能对账或告警且不创建业务工单；高风险回复严禁宣称真实资金到账；插叙恢复与超时释放不删真实业务单且无死循环 |
| **M4：完整分级 SSE、Streamlit 双视角 UI、Langfuse 与 Tier 2 全量评测 CI** | 无新增核心业务表（按需补索引） | 落地完整细粒度 SSE `status` 阶段与延迟指标拆解（TTFS / TTFT / Guardrail Latency / Buffering Overhead）；交付独立 Streamlit 双视角 Web UI（顾客对话窗 + 审核员审批/重试/告警/工单台）；接入脱敏后的 Langfuse 全链路追踪；冻结核心回归集与独立安全对抗/负样本集并建成 Tier 2 GitHub Actions 定时/发布前全量评测与 Langfuse Baseline 对比 | 完整演示“Token 切换身份 -> 分级流式对话 -> 触发三节点 HITL -> 审核台原子审批 -> 恢复落库”；Langfuse 与本地日志零明文 PII；Tier 2 跑通全维度指标（含 `FPR` 分子/分母与 95% CI）、量化缓冲延迟开销，按 §8.3 输出可核验的发布判定和基线对比报告 |

### 10.1 M1 必跑验收用例

使用两名合成顾客 A、B，各自的会话和订单，以及可控制回复与暂停时机的模型替身。数据库断言在真实 PostgreSQL 上执行。

| 编号 | 输入或故障 | 验收结果 |
|---|---|---|
| M1-01 | A 查询本人订单 | 按 `status → safe_response → done` 返回，订单号、状态、金额与种子数据一致，历史只有一问一答 |
| M1-02 | A 分别查询不存在的订单和 B 的订单 | REST 状态和公开错误内容一致，聊天无结果提示一致，均不披露订单是否存在 |
| M1-03 | A 使用 B 的会话，或模型传入 B 的 `user_id` | 前者在获取租约前被拒绝，后者工具拒绝执行，B 的数据没有进入回复、消息或图状态 |
| M1-04 | 并发请求同一会话，再并发请求不同会话 | 同线程只允许一个执行者，竞争失败方开流前收到 409。两个不同会话均可独立完成 |
| M1-05 | 已写答案但 `done` 未送达，使用原键重试，再用原键改文 | 重试返回相同答案及 `message_id`，不增加消息、模型或业务工具调用次数。改文返回 `409 idempotency_conflict` |
| M1-06 | 暂停进程 P1 至租约过期，P2 接管原轮次并写入，再唤醒 P1 | P1 无法续租、删除 P2 的租约、写消息、写检查点或继续推送。最新状态只含一次有效结果 |
| M1-07 | 模型输出与工具结果不一致的金额 | 错误金额没有出现在任何 SSE 事件或消息中，安全正文与持久化答案一致 |
| M1-08 | 在正常请求和异常路径注入可识别的测试手机号、令牌与完整地址 | 日志、堆栈、模型载荷、消息、检查点和可观测出口均检索不到原值。开流后异常以 `error` 结束，不出现成功 `done` |

### 10.2 后续里程碑的边界测试

| 阶段 | 必测场景 | 确定性断言 |
|---|---|---|
| M2 | 同一顾客改 A 单地址期间插问 B 单物流，再回复“确认” | 不写任何地址，重显目标摘要。重新确认后才执行。已发货、确认过期或参数变更时不写入，重放仅返回原结果 |
| M2 | 上传草稿，随后定时发布，分别在 T 前一秒、T、T 后一秒查询 | 草稿不影响当前版。定时发布后依次只命中旧、新、新，过期版本不能作为引用。缺少 M3 表不影响检索和快照 |
| M3 | D7/D8、D15/D16、周年日及次日，金额 500.00 与 500.01 | 普通退货、换货与保修依次在各自边界失效。D8 例外申诉需审核。无其他规则时 500.00 不命中 R1，500.01 命中 |
| M3 | 购买两台仅一台激活，同明细并发提交不同类型申请，退款完成后再提 | 两行独立判定。仅已激活设备退货命中 R2。每行最多一张有效单，已退完不可再次申请 |
| M3 | 同一用户已有一笔历史退款，两个会话同时对不同订单申请退款 | 在没有其他风险的条件下，本次计数分别为 2 和 3，只有第 3 笔触发 R4。重试不增加计数 |
| M3 | Tx-1 分步注入异常、提交后检查点失败、Tx-2 已提交但未恢复、Tx-3 已提交但检查点落后 | 默认外键下建单成功，失败事务完整回滚。复用稳定 ID，重启后每笔动作最多一张单、一条权威评估和一条最终审核决策，终态通知只写一次 |
| M3 | 审核、到期、顾客撤回同时竞争，或批准后订单改变 | 条件更新只允许一方获胜。过期、撤回、失效分别对应 `failed/cancelled/failed`，原线程最终解除等待且不再占用申请资格 |
| M3 | 第 5 次认领后崩溃，分别模拟图和业务均已完成、尚未完成、核对任务也崩溃 | 已完成收敛到 `resumed`，未完成收敛到 `exhausted` 并告警，核对租约过期可再次核对。无第 6 次入图、无重复写入或业务转人工单 |
| M4 | 固定模板分块、包含错误承诺的自由回答、回放、身份切换与首轮评测 | 每轮仅一种正文事件，无违规片段。身份切换后无旧数据。首轮核验绝对目标并建立基线，后续按 §8.3 验证阈值两侧和等值情形 |

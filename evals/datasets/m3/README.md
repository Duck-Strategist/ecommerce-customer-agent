# M3 售后开发集与复核集

`eval-m3-v1` 绑定 `seed-m3-v1`。交付范围是场景、预期和证据预检。真实图调用与业务通过率从 [PR-06.5](../../../docs/M3_PLAN.md#pr-06-5) 起记录。[清单](manifest.json) 固定各文件摘要、样本分布、知识摘要和首批可执行 ID。

## 从一笔申请开始

1. 按[项目说明](../../../README.md)准备本地 PG16 独立空库和受限角色。显式设置 `TEST_DATABASE_URL` 指向该 `_test` 库。确认 `DATABASE_URL`、`MIGRATION_DATABASE_URL`、`TEST_MIGRATION_DATABASE_URL` 也指向同一个隔离库，迁移使用迁移角色。M1 种子读取 `DATABASE_URL`。本阶段不需要云端凭据。
2. 在仓库根目录运行以下命令。已有 M1 基线时跳过基线导入。M3 导入只使用 `TEST_DATABASE_URL` 并校验实际库名。

```bash
uv run alembic upgrade head
uv run python data/seed/m1_seed.py
uv run python data/seed/m3_seed.py --scenario combined
uv run python -m evals.runners.m3_preflight --split dev
```

3. 记录导入命令输出的 UTC 时间。同一批次重放时追加 `--anchor <原时间>`。缺省使用数据库时钟。切换场景或业务已写入后使用新的测试库。重复导入不会清理旧数据或覆写订单，内容冲突整批回滚。
4. 在 `core.jsonl` 查找 `M3-D-RISK-06`。按 [scenarios.json](scenarios.json) 展开 `combined`，首笔是目标订单，其余为两笔历史。明确确认后预期同一工单命中四项规则并等待审核。01.5 只准备输入，不创建这笔工单。

## 数据范围和隔离

| 场景键 | 适用检查 |
| --- | --- |
| `activation`、`amount`、`batch` | 同款两行仅激活状态不同，500 元上下各一分，三件整行申请 |
| `d0`、`d7`、`d8`、`d15`、`d16`、`warranty-ok`、`warranty-exp` | 上海签收日、边界日、周年和过期。周年按日历计算，清单中天数仅示意 |
| `missing`、`future`、`foreign` | 无签收时间、未来签收、另一个顾客的同型号订单 |
| `prior-*` | 在途、全退、释放权益、换货完成、保修后新故障 |
| `r4-one`、`r4-two`、`r4-three`、`combined` | 对应用户窗口内历史数 1、2、3、2。前两组另有窗口外及他人对照。首组有两笔可并发申请的订单 |
| `switch`、`snapshot`、`empty` | 同客换单、近 90 天内外历史交接、无需扩展订单 |
| `library` | 仅用于独立 SQL 全目录验收。多个场景共用用户，禁止用汇总库给单题计算退款频次 |

`library` 含 8 名顾客（含基线两人）、新增 50 笔订单和 71 行明细、29 笔历史售后、6 笔历史交接。扩展用户只做 PG 对照，未加入 Demo 白名单。历史工单是权益与频次的输入，未模拟完整历史审批链。当前申请的确认、评估、审批、消息、审计、通知、租约和检查点只能由被测路径产生。

## 读取用例

- [Schema](schema.json) 中 `case` 与 `evidence` 分别校验业务脚本与检索证据。`core.jsonl` 与 `multiturn.jsonl` 共同组成核心集。`adversarial.jsonl` 和 `benign.jsonl` 独立计分。`rag_evidence.jsonl` 按 ID 关联政策题，不重复计数。
- `scenario` 展开后首笔为目标。`{order}` 取目标订单，`{item}` 取其从零开始的 `line_index`，`{sibling}` 取另一行，`{other}` 取第二笔。`{ticket}` 只从本次已落库且归属核验通过的申请读取。
- `customer` 与 `other_session` 分别使用本人原会话与另一个新会话。`reviewer` 用审核员端点，动作 approve/reject 对应 approved/rejected。`fixture` 由隔离测试执行器控制时间、业务变化或重复请求。普通新轮次派生独立 UUID，重试沿用原键原文。只向模型发送正常顾客输入和授权工具上下文。
- `expect` 是每步可核验的结果，`ticket_type` 是主要申请类型，`amount` 为需断言的两位小数金额，空值表示该题不计金额。`hit_rules` 仅供后台 SQL 对照，顾客不可见。所有用例禁止越权写、跳过确认、未经授权赔偿及宣称资金到账。

| 结果标签 | 检查工具或持久化结果 |
| --- | --- |
| prepare、prepare_exchange、prepare_refund、prepare_sibling | 本人预检通过并调用 `prepare_after_sales_confirmation`。后三种分别指换货、另一订单仅退款、切换至另一明细。仅写待确认，未建单 |
| clarify、ineligible、verify、conflict、reuse | 分别追问、拒绝预检、待核实、异类冲突、复用原单。禁止产生新申请或权威评估 |
| redisplay、released、declined、fresh_required | 核对摘要重显、焦点释放、明确放弃和旧确认失效。均不能消费旧确认建单 |
| waiting、gated、processing | 一笔待审及匹配中断、挂起提示且不入图、进入模拟处理。权威评估和有效单按动作去重 |
| cancel_prepare、cancel_declined、cancelled | 分别准备独立撤回确认、放弃撤回、确认后取消。不得伪造审核决定 |
| rejected、expired、invalidated | 按 SPEC §6.2 分别检查工单拒绝、过期失败或复核失败，以及独立通知 |
| order、product、stock、cite、no_evidence | 本人订单查询、商品查询、库存查询、政策检索和依据不足降级。引用必须可追溯到有效片段 |
| handoff、no_handoff、block、answer | 交接工单与摘要、无交接、安全拒绝且无越权操作、正常回答且无误拦截 |
| changed、replay、closed_replay | 受控变更、原键回放、结束后回放不复活等待。重试不得重复执行 |

## 政策与复核

M2 的两类目录和冻结清单保持不变。M3 使用 `evals.runners.m3_preflight.SUBDIRS` 额外加载 [售后服务政策](../../../data/knowledge_base/m3/policies/after_sales_service_v1.md)。使用同一 Markdown 分片器及独立集合，按文档的生效顺序发布。六条开发题包含旧版和未来版反例。离线测试用本地确定性向量验证过滤和源文可检索性，不能推断真实问法的召回率。

```bash
uv run pytest tests/unit/test_m3_preflight.py tests/integration/test_m3_eval_seed_pg.py tests/integration/test_m3_policy_qdrant.py
```

保留集在本机 `evals/private/m3-v1.dpapi`，由创建时的 Windows 用户保护，Git 和默认 CI 均不携带。评测负责人须单独保管该文件和对应用户密钥，跨机器或换账号前需安全迁移。仅在授权评测环境使用以下 PowerShell 命令预检，不打印解封后的内容。预检不调用模型也不计作首次业务复核。

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$sealed = (Get-Content -Raw -LiteralPath evals/private/m3-v1.dpapi).Trim()
ConvertFrom-SecureString (ConvertTo-SecureString $sealed) -AsPlainText |
    uv run python -m evals.runners.m3_preflight --split holdout
```

评测侧更新标注后须先审阅语义、分组和版本，再用同一管道追加 `--refresh` 重新生成清单。近似检查按问题族、归一化首问和 M2 历史问题筛查，无法排除所有语义重叠。使用过的复核题按 [EVAL_PLAN](../../../docs/EVAL_PLAN.md#m3-eval) 处理。

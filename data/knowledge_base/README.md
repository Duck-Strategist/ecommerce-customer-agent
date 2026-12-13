# Synthetic Knowledge Base (`data/knowledge_base`)

All documents in `products/` and `policies/` are synthetic 3C e-commerce fixtures carrying `docs/SPEC.md` §4.1 metadata in YAML frontmatter. Publication status models the test scenario. The PR-03.5 additions still require human review before publication. No live catalog data or customer records belong here.

## Active & Trap Samples Inventory

| Path | `document_id` | `version` | `status` | `product_model` | `doc_type` | Role |
| --- | --- | --- | --- | --- | --- | --- |
| `products/nova_x1_pro_manual_v1.md` | `kb-prod-nova-x1-pro-manual` | `2026.12.v1` | `published` | `NOVA-X1-PRO` | `manual` | Active manual (PD-140W, E04/E12/E21, Bluetooth) |
| `products/nova_x1_pro_faq_v1.md` | `kb-prod-nova-x1-pro-faq` | `2026.12.v1` | `published` | `NOVA-X1-PRO` | `faq` | Active FAQ (MAG-CASE-X1 compatibility, activation) |
| `products/mag_case_x1_manual_v1.md` | `kb-prod-mag-case-x1-manual` | `2026.12.v1` | `published` | `MAG-CASE-X1` | `manual` | Active accessory manual |
| `products/sonic_buds_2_manual_v1.md` | `kb-prod-sonic-buds-2-manual` | `2026.12.v1` | `published` | `SONIC-BUDS-2` | `manual` | Wrong-model trap for `NOVA-X1-PRO` queries |
| `products/nova_x1_pro_manual_v2_draft.md` | `kb-prod-nova-x1-pro-manual` | `2027.01.v2` | `draft` | `NOVA-X1-PRO` | `manual` | Draft status trap / PR-04 publish candidate |
| `policies/return_policy_v1.md` | `kb-policy-return-exchange` | `2026.06.v1` | `published` | `ALL` | `policy` | Expired version (`effective_to = 1796083200`) |
| `policies/return_policy_v2.md` | `kb-policy-return-exchange` | `2026.12.v2` | `published` | `ALL` | `policy` | Current active return/exchange/warranty/address policy |
| `policies/price_protection_invoice_v1.md` | `kb-policy-price-protection-invoice` | `2026.12.v1` | `published` | `ALL` | `policy` | Current active price protection & invoice policy |
| `policies/warranty_policy_v2_future.md` | `kb-policy-warranty-extended` | `2027.03.v1` | `published` | `ALL` | `policy` | Future `effective_from` trap (`1803859200`) |

## PR-03.5 新增语料与复核记录

新增 11 份原创合成材料，未使用外部品牌资料。产品型号取自三批 [PG 种子](../../docs/DATA_PLAN.md#m2-seed)，操作步骤和历史试点仅供演示。新增内容已通过元数据、有效区间、分片和敏感信息自动检查，以下各组均待人工逐条核对。测试中的 `published` 仅用于模拟可见性，本阶段未执行线上发布。

| 资料 | 复核重点 |
| --- | --- |
| [Air 手册](products/nova_x1_air_manual_v1.md)、[Air FAQ](products/nova_x1_air_faq_v1.md) | 与 Pro 的 E12 含义、保护壳适配和型号边界 |
| [AeroBook 14 手册](products/aero_book_14_manual_v1.md)、[FAQ](products/aero_book_14_faq_v1.md) | 左侧视频接口、电池养护及会议设置 |
| [AeroBook 16 手册](products/aero_book_16_manual_v1.md)、[FAQ](products/aero_book_16_faq_v1.md) | 右侧视频接口、录屏与色彩管理 |
| [Lite 手册](products/sonic_buds_2_lite_manual_v1.md)、[标准版 FAQ](products/sonic_buds_2_faq_v1.md) | E04、按键位置、配对和双设备差异 |
| [Arc 双口](products/arc_pd_65_manual_v1.md)、[Arc 三口](products/arc_pd_100_manual_v1.md) | 接口名称、供电协商与含线版区别 |
| [旧版票据说明](policies/price_protection_invoice_legacy.md) | 与现行版在 UTC 秒 `1796083200` 交接，旧版补寄试点不可作为现行承诺 |

完整 20 份资料的 80 个分片及其版本、状态、章节、摘要均见 [知识清单](../../evals/datasets/m2/knowledge_manifest.json)。复现步骤见 [M2 样本说明](../../evals/datasets/m2/README.md)。

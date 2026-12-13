# Synthetic Knowledge Base (`data/knowledge_base`)

All documents in `products/` and `policies/` are synthetic, reviewed 3C e-commerce knowledge documents carrying full `docs/SPEC.md` §4.1 metadata in YAML frontmatter. No real-time prices, stock quantities, order statuses, or PII appear in any document.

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

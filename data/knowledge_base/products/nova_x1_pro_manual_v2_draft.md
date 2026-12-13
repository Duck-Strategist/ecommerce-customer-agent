---
document_id: kb-prod-nova-x1-pro-manual
version: 2027.01.v2
status: draft
effective_from: 1798761600
effective_to: null
product_model: NOVA-X1-PRO
doc_type: manual
---

# 星辰 Nova X1 Pro 5G 智能手机使用说明书与故障排查手册（2027 草稿版）

## 固件升级与充电保护策略更新（草稿待发布）

本草稿版本用于 2027 年 1 月固件更新后的操作说明预发布校验，未正式发布前不得作为有效客服回答依据。

### 错误码 E04 充电温度保护新说明

固件升级后，`NOVA-X1-PRO` 新增低温预热缓冲模式：在 0℃ 至 5℃ 环境下接入原装 PD-140W 充电器时，系统将先以极低电流预热电芯 3 分钟，若温度仍低于 0℃ 或高于 45℃ 再触发 `E04` 红色快闪保护。

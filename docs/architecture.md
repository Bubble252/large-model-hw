# Agent 架构与边界

## 主链

```text
问题与截止日
  → 当日可见公告
  → FilingPlan
  → 公告检索与原文定位
  → 指标读取与复算
  → 证据核验
  → 带页码 / 公告 ID / 单位的答案
```

## 组件

- `app/src/advisor/graph/`：LangGraph 状态图，负责路由、计划、工具执行和归档；
- `app/src/advisor/harness/`：工具白名单、预算、重试、截止日校验和审计；
- `app/src/advisor/evidence/`：证据快照、去重、分级和数值核验；
- `app/src/advisor/contracts/`：证据卡、主张、档案和研究计划的数据契约；
- `app/web/`：React 研究台，支持证据展开、版本对照和轨迹查看。

模型只负责生成研究计划和答案草稿；事实、数值、页码和公告 ID 由工具回执与证据核验产生。工具失败或证据不足时返回结构化缺口，不硬凑答案。

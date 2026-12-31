# 03: 归档摘要与任务降级计数

**What to build:** 发布**字幕归档**时把降级摘要（**降级区间**总数与**降级空段**数）写入归档清单；读取归档概览时返回该摘要，旧清单缺字段视为 0；**任务**公共对象新增 `asr_degraded_count` 与 `asr_degraded_empty_count`，在**任务**列表与 SSE 初始化载荷中可见。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] 新发布的**字幕归档**清单包含降级摘要；历史清单缺该字段时读取不报错并视为 0
- [ ] **任务**对象新增 `asr_degraded_count` 与 `asr_degraded_empty_count`（整型，默认 0）
- [ ] 任务列表接口与 SSE 初始化载荷都带上这两个字段
- [ ] 既有 `asr_degraded_ranges` 元数据校验规则与归档 `schema_version` 不变
- [ ] 接口测试断言字段存在，并覆盖旧归档兼容

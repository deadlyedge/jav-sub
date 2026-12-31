# 01: 降级策略与配置：默认 warn + 双层阈值 + 报错文案

**What to build:** 语音识别分块在遇到**降级空段**时按可配置的**降级模式**与双层阈值处理：默认 `warn` 下越过**告警线**只发出一条告警并继续、越过**硬顶**才中止**任务**；`strict` 越过告警线即中止；`off` 不做阈值判定、只记录**降级区间**。阈值按全片时长缩放并对短片夹取；既有「全片零有效字幕才中止」兜底在三种模式下都保留。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] 五个配置键存在并有默认值：`ASR_DEGRADED_MODE=warn`、`ASR_DEGRADED_WARN_SECONDS=60`、`ASR_DEGRADED_WARN_RATIO=0.05`、`ASR_DEGRADED_HARD_SECONDS=600`、`ASR_DEGRADED_HARD_RATIO=0.30`；非法取值被拒绝或回落到安全默认并带告警
- [ ] **告警线** = `min(max(WARN_SECONDS, total × WARN_RATIO), total × 0.5)`，**硬顶** = `max(HARD_SECONDS, total × HARD_RATIO)`；纯策略单测覆盖短片夹取、长片、恰好等于阈值与零时长
- [ ] `warn` 模式：首次越过告警线发出一条 `warn`（含累计空段秒数、阈值与模式），**任务**继续完成；越过硬顶时以 `ASR_CHUNK_FAILED` 中止
- [ ] `strict` 模式：越过告警线即以 `ASR_CHUNK_FAILED` 中止（旧行为）
- [ ] `off` 模式：不做阈值判定、不中止，仍记录**降级区间**
- [ ] 三种模式下，「存在**降级空段**且全片零有效字幕」仍中止任务；「导出时零可导出字幕」仍中止
- [ ] 触发阈值的异常分块不写入**语音识别缓存**，成功分块照常写缓存（既有行为）
- [ ] 中止文案包含异常区间、累计空段秒数、阈值与模式，并给出「改用 `warn` 或调高 `ASR_DEGRADED_*`」的指引
- [ ] 原先写死旧阈值的回归测试改为按新默认与显式 `strict` 断言

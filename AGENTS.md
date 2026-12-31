# jav-sub

把日语音频/视频转成日文、中文或双语字幕的本地桌面工具：语音识别、时间轴规划、翻译（本地 llama.cpp 或 OpenAI 兼容 API）与字幕导出都在本机完成。

## Repo

- 运行与使用：`README.md`；进阶与排错：`docs/ADVANCED.md`；无头 CLI / HTTP API：`docs/API.md`
- 打包与发布：`packaging/README.md`
- 领域词汇：`GLOSSARY.md`；架构决策：`docs/adr/`
- 与 CI 一致的常用检查：
  - `uv sync --locked`
  - `uv run --no-sync ruff check --no-cache src tests packaging bootstrap.py launcher.py`
  - `uv run --no-sync python -m pytest -q`
  - 对 `src/web/static/js/*.js` 与 `tests/web/js/*` 逐个执行 `node --check`

## Agent skills

### Issue tracker

GitHub Issues (via the `gh` CLI) on `deadlyedge/jav-sub`. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles mapped to their label strings. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root plus ADRs in `docs/adr/`. See `docs/agents/domain.md`.

# thesis-rag

基于 Python 的面向私有文档的检索增强知识库问答系统。

当前状态：M6.5 完成（2026-12-12 重打包，120 项测试通过）：拒答分级清理（纯拒答统一为「资料未提及」，混合答案保留正文并清除出处），扩充拒答句式，修复「出处：【无】」残留。一键启动、浏览器验收、冷启动、归档校验与打包均已完成。

## 结构

```
app/
  core/      loaders.py splitter.py embedder.py store.py retriever.py llm.py chain.py config.py schema.py logging.py
  api/       main.py service.py
  ui/        streamlit_app.py
  cli.py     命令行入口
tests/       test_api.py test_chain.py test_cli.py test_config.py test_formatting.py test_imports.py test_llm.py test_loaders.py test_logging.py test_matrix.py test_retriever.py test_service.py test_service_paths.py test_splitter.py test_store.py test_ui_app.py test_ui_client.py
scripts/     start.ps1 run_all.py package.ps1 archive_sha256.ps1 browser_check.py eval.py matrix.py perf.py
data/        uploads/ chroma/
```

## 环境

- Windows，Python 3.11（建议使用独立虚拟环境或 conda 环境）
- 本地模型：Ollama 0.40.16 + qwen2.5:7b
- 解释器路径不同？设置环境变量 `KB_PYTHON` 指向 `python.exe`，或把 `python` 加入 PATH；`scripts/start.ps1` 会优先使用 `KB_PYTHON`，否则从 PATH 中查找 `python`。

安装依赖（两步，顺序不能反）：

```powershell
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
```

安装后验证：

```powershell
python -c "import torch, fastapi, multipart, httpx; print(torch.__version__)"
```

`requirements-torch.txt` 固定从 PyTorch CPU 源安装；`requirements.txt` 不含 torch，可单独在清华源解析。

## 配置

```powershell
Copy-Item .env.example .env
```

默认使用 Ollama 本地 qwen2.5:7b，嵌入模型 BAAI/bge-m3 跑在 CPU，生成温度默认 `0.0`（与论文实验口径一致）。云端 API 默认关闭。

BGE-M3 首次使用会下载约 2.2GB，走 `HF_ENDPOINT` 指定的镜像；断网环境需提前在联网机器准备好缓存。

离线运行：`scripts/start.ps1` 默认设置 `HF_HUB_OFFLINE=1`，不再访问 HuggingFace。首次下载模型时加 `-Online`：

```powershell
.\scripts\start.ps1 -Ui -Online
```

准备完成后去掉 `-Online` 即为完全离线运行。

## 使用（CLI）

模型已缓存后，建议先设离线，避免 CLI 每次启动访问 HuggingFace：

```powershell
$env:HF_HUB_OFFLINE='1'
```

首次下载模型时不要设该变量，或在已联网环境准备好缓存。

```powershell
# 入库（默认复制到 data/uploads）
python -m app.cli ingest docs/样例.pdf

# 提问
python -m app.cli query "迟到超过15分钟怎么处理？"

# 列表 / 删除
python -m app.cli list
python -m app.cli remove <doc_id>

# 对账与重建
python -m app.cli reconcile
python -m app.cli rebuild
```

`reconcile` 会迁移旧索引（补 doc_id、改相对路径）并清理磁盘上已删除文件的索引；`rebuild` 清空索引并按 `data/uploads` 重新入库。M0 时期按绝对路径入库的数据升级时直接执行 `rebuild`。

## HTTP API

一键启动 API 与界面：

```powershell
.\scripts\start.ps1 -All
```

默认 API `http://127.0.0.1:8000`、UI `http://127.0.0.1:8501`；`-Port` / `-UiPort` 可改端口。首次下载模型加 `-Online`，之后默认离线。启动失败会打印日志位置，Ctrl+C 退出时两个进程一并停止。

只启动 API：

```powershell
.\scripts\start.ps1 -Api
```

默认单 worker、不加 `--reload`；多 worker 会各自打开 Chroma/SQLite，单机单用户请保持单 worker。需要热重载时加 `-Reload`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 探测 Ollama 可达性、模型是否存在、集合维度 |
| GET | `/documents` | 文档列表 |
| POST | `/documents` | 上传 PDF/DOCX/MD/TXT，默认 50MB 上限，后缀白名单 |
| DELETE | `/documents/{doc_id}` | 删除索引，可选 `?delete_file=true` |
| POST | `/chat` | 问答，返回答案、实际引用的 `citations` 与全部上下文 `context_sources`；`stream=true` 走 SSE |
| POST | `/rebuild` | 清空并按 uploads 重建，可用于换模型后的恢复 |
| POST | `/reconcile` | 迁移旧索引并清理缺失文件 |
| GET/PUT | `/settings` | 查看/修改 topK、阈值、后端、模型等运行参数 |

错误响应统一为 `{"error": code, "message": text}`；Ollama 未启动或模型缺失返回 503，超时 504。

`/health` 每次调用都会实时探测 Ollama（2 秒超时）；cloud 模式检查 API Key 是否配置。SSE 正常结束和错误结束都带 `done: true`；`done` 事件同时带 `citations` 与 `context_sources`。拒答时 `unsupported=true` 且 `citations`、`context_sources` 均为空，`answer` 为去掉出处的终稿。

示例：

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents -F "file=@docs/样例.md"

$body = [Text.Encoding]::UTF8.GetBytes('{"question":"这个制度怎么规定？"}')
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat `
  -ContentType 'application/json; charset=utf-8' -Body $body
```

## 界面（Streamlit）

```powershell
.\scripts\start.ps1 -Api
.\scripts\start.ps1 -Ui
```

- 知识库：多文件上传、文档列表、按 doc_id 删除、重建索引与对账。
- 问答：topK/阈值可调，支持 SSE 流式输出；引用出处只列答案实际引用的片段，回答未标注引用时回退展示参考片段（`context_sources`），显示文件名、页码/片段号与 score，多轮会话保存在当前页面。
- 设置：查看/修改 topK、阈值、生成后端、本地模型、云端 Key；保存后 topK/阈值同步为问答页默认值，修改仅当前进程有效。
- 后端地址默认 `http://127.0.0.1:8000`，可用环境变量 `KB_API_URL` 覆盖。

界面错误按后端 `error` 码展示，例如 `model_missing`、`embedding_mismatch`。

主题配置在 `.streamlit/config.toml`，随包发布；演示时可设环境变量 `KB_HIDE_TOPBAR=1` 隐藏顶部栏，默认保留 Rerun。

## 评测与性能

```powershell
$env:HF_HUB_OFFLINE='1'
python scripts/eval.py
python scripts/perf.py
```

- 语料：`data/eval/corpus/`（8 份文档），题目：`data/eval/questions.jsonl`（44 道，覆盖单跳、多跳、表格、否定、无答案）。
- 题目字段：`id`、`type`（single/multi/table/negative/unanswerable）、`answerable`、`match`（any/all）、`question`、`expected_sources`、`expected_keywords`。
- 结果写入 `data/eval_results/`（已加入 `.gitignore`）：`eval_raw.jsonl`、`eval_summary.json`、`perf_results.json`。
- `perf.py` 默认跑 1/5/20 三档文档规模、两轮，输出入库、检索、生成与端到端延迟。
- `eval.py` 支持 `--fresh`、块大小、嵌入模型和 topK 参数；指标含 recall、usable_recall、上下文引用、答案引用、拒答、关键词和延迟。
- 浏览器验收：`python scripts\browser_check.py --url http://127.0.0.1:8501`（需 `pip install -r requirements-dev.txt`，使用本机 Edge）。
- 归档校验：`powershell scripts/archive_sha256.ps1 -Root <归档目录> -Label before`，历史写入 `docs/experiments/archive-sha256-history.csv`。

## 对比实验（M5）

```powershell
$env:HF_HUB_OFFLINE='1'
python scripts/matrix.py
```

12 组配置：块大小 300/600/1000 × BGE-M3/BGE-Small × topK 3/5，固定重叠 100、temperature 0，独立数据目录重建索引。结果在 `docs/experiments/`：

- `m5_matrix.csv` / `m5_matrix.json`：汇总指标。
- `raw/<config>.jsonl`：每题原始记录。
- `m5-report.md`：方法、结果、结论和限制。

综合推荐 300 字符块 + topK 5：BGE-M3 召回 1.000、上下文引用 0.969、答案引用 0.938、关键词 0.932，p50 1.20s；BGE-Small 答案引用 0.969，入库快约 10 倍。块大小 1000 时答案引用降到 0.844-0.875。

## 打包

```powershell
.\scripts\package.ps1
```

产物在 `dist/`：`thesis-rag-<时间>.zip` 与 `SHA256SUMS.txt`。包内不含 `.git`、向量库、上传文件、评测结果和运行日志；换机解压后按本 README 安装依赖、启动即可。

## 数据与索引

- 文件：`data/uploads/`，入库时自动复制，重名不同内容自动加后缀。
- 索引键：`doc_id = md5(相对 data 的路径)`，`path` 存相对路径，迁移目录后不失效。
- 向量库：`data/chroma/`，collection metadata 记录 `embed_model` 与 `dim`；不一致会报错，需手动 `rebuild`。
- 换任何嵌入模型（即使维度相同）都应执行 `rebuild`，否则旧向量与当前模型语义不一致。
- 切换模型后的恢复流程：`python -m app.cli rebuild` → `python -m app.cli list` 确认 → 再 `query`。
- 阈值：`KB_MIN_SCORE` 以余弦相似度为准，默认 0.35，0 关闭；过滤日志在 INFO 级别输出。

## 冒烟验证

```powershell
python -m compileall -q app
python -c "from app.core import splitter, loaders, embedder, store, retriever, llm, chain"
python -m pytest -q
```

## 启动

```powershell
.\scripts\start.ps1 -Api
.\scripts\start.ps1 -Ui
```

API 健康检查：`http://127.0.0.1:8000/health`

## 里程碑

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| M0 | 骨架、依赖、核心模块 | 完成 |
| M1 | 核心功能与 CLI | 完成 |
| M2 | FastAPI 接口 | 完成 |
| M3 | Streamlit 界面 | 完成 |
| M4 | 本地模型与离线验收 | 完成 |
| M5 | 对比实验 | 完成 |
| M6 | 打包与复现 | 完成 |

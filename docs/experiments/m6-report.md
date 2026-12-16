# M6 打包与验收记录

日期：2026-11-14
环境：RTX 4060 Laptop 8GB / Ollama 0.40.16 + qwen2.5:7b / BGE-M3 本地缓存 / Python 3.11

## 一键启动

```powershell
.\scripts\start.ps1 -All
```

- 默认 API `127.0.0.1:8000`、UI `127.0.0.1:8501`；`-Port` / `-UiPort` 可改端口。
- 启动逻辑在 `scripts/run_all.py`：先起 API，轮询 `/health`，再起 Streamlit 并绑定 `--server.address 127.0.0.1`，轮询 `/_stcore/health`；任一失败打印日志，退出时终止两个子进程。
- 实测：UI 2 秒内就绪；`netstat` 显示 8032 与 8515 均监听 `127.0.0.1`，无 `0.0.0.0`。
- `-Online` 用于首次联网下载模型；默认 `HF_HUB_OFFLINE=1`。

## 浏览器验收

脚本：`scripts/browser_check.py`（Playwright + 本机 Edge）。

| 页面 | 操作 | 结果 |
| --- | --- | --- |
| 知识库 | 打开页面 | 正常渲染，截图 `m6-ui-kb.png` |
| 知识库 | 上传 `browser-upload.md` | 列表出现该文档，截图 `m6-ui-upload.png` |
| 问答 | 提问「迟到20分钟怎么处理？」 | 流式输出「迟到超过15分钟记旷工半天」，带出处，截图 `m6-ui-chat.png` |
| 设置 | 打开设置页 | 显示 topK、阈值、生成后端等，截图 `m6-ui-settings.png` |

另用 Streamlit AppTest 连真实后端跑过：首页无异常，提交同一问题后出现答案与「[1] 考勤制度.md 第 1 段 · score 0.6458」。

## 冷启动

```powershell
ollama stop qwen2.5:7b
# 启动 API 后连续两次提问
```

- 停模型后第一次提问：12.12s（BGE-M3 加载、Ollama 模型加载、检索与生成）。
- 第二次提问：0.73s。
- 环境为 `HF_HUB_OFFLINE=1`，嵌入从本地缓存加载。

## 归档只读

脚本：`scripts/archive_sha256.ps1 -Root '<归档目录>' -Label before`，历史写入 `archive-sha256-history.csv`。

- 131 个文件、10.8GB。
- 运行前后树哈希均为 `CC200540DD47B6AE75629F0FA92ABBCAD0A8A28A65BAEF6C8B57D05A0A87C29E`。
- 结论：未变化。详见 `archive-sha256.txt` 与历史 CSV。

## 打包

```powershell
.\scripts\package.ps1
```

> 以下 4 条为 M6.2（2026-11-14 21:24 包）时点记录，保留作里程碑证据。**当前交付包以 `04-交付包\SHA256SUMS.txt` 为准**；本文件不写当前包的哈希（包内文档写死自身哈希必然自相矛盾）。

- 产物：`dist/thesis-rag-20261114-2124.zip`（约 177KB）
- SHA256：`8B087AC318C0E31BA4CC796C6E1C0ECCA8BE06738D35F4AFB51948D110229C1B`
- 校验文件：`dist/SHA256SUMS.txt`，与 zip 实际哈希一致。
- 解包后 83 个文件；确认无 `data/eval_results/`、无 `data/*.log`、无 `data/chroma/`、无 `data/uploads/`、无 `.streamlit/`，保留 `data/eval/corpus/` 与 `requirements-dev.txt`。

## 干净目录复现

解压新包到临时目录，用同一 conda 环境执行：

- `compileall app tests scripts`：退出码 0。
- `pytest -q`：84 passed。
- 以空 `data-test` 启动 API：`/health` 返回 ok，集合维度 1024。

## M6.3 界面美化

- 主题：浅色底、深青主色，字体使用系统中文字体栈，卡片圆角与边框统一。
- 知识库：顶部统计卡片（文档数、片段数、嵌入模型、服务状态），上传区与索引维护改成卡片，空库显示引导文案。
- 问答：消息卡片化；引用改为卡片列表，显示文件、第 N 段、score 和进度条，默认展开。
- 侧边栏：状态徽章（正常/降级/连不上）加模型信息。
- Streamlit 默认英文上传控件通过 CSS 改为「选择文件」，隐藏英文说明；`toolbarMode="minimal"`。
- Streamlit 1.66 有 `[ui] hideTopBar` 隐藏选项，但官方说明它不隐藏右上角主菜单；因此改用环境变量 `KB_HIDE_TOPBAR=1` 注入 CSS 隐藏 `stHeader`，默认关闭。
- 主题在 `.streamlit/config.toml`，已纳入打包；`.gitignore` 只忽略 `.streamlit/secrets.toml`。
- 浏览器截图（`m6-ui-empty/kb/upload/chat/settings.png`）和 AppTest 均通过，86 项测试通过（新增 2 条 UI 状态测试）。
- 上传成功后自动重跑，统计卡与文档列表立即刷新；`m6-ui-kb.png` 含文档表格行。
- 本次包：`thesis-rag-<时间>.zip`，SHA256 以 `04-交付包\SHA256SUMS.txt` 为准；解压后 118 项测试通过。

## 本次修复

- 打包排除改为绝对路径并在复制后二次清理，增加残留断言；旧包含 34MB 评测数据和运行日志的问题已消除。`.streamlit/` 也加入排除。
- Streamlit 明确绑定 `127.0.0.1`，不再监听 `0.0.0.0`。
- Playwright 验收脚本和归档哈希脚本已纳入 `scripts/`；`browser_check.py` 上传样例改写到临时目录，问题改为样例文档内容并支持正则期望；`archive_sha256.ps1` 对尾部斜杠做 TrimEnd。
- 新增 `requirements-dev.txt`，固定 Playwright 版本。

## 限制

- 浏览器验收由 Playwright 驱动系统 Edge 完成，不是人工逐页点击；删除和重建按钮未在浏览器里点，相关逻辑由 AppTest、CLI 和 API 测试覆盖。
- 问答截图抓取在流式输出中途。
- 冷启动没有物理断网，靠 `HF_HUB_OFFLINE=1` 和本机 Ollama；模型缓存是预热的。
- 包内不含向量库和上传文件，换机需重新建库。
- `m5` 标签曾从 `49c1361` 移到 `ac85d20`；后续里程碑修正应追加 `m5.1` 这类标签，不再移动已有里程碑标签。

## M6.5 拒答健壮性修复（2026-12-12）

- 背景：演示中发现「未来学年」「能否保研」等不可答题，模型偶发绕答并带出处。
- 改动：
  - `app/core/formatting.py`：拒答正则补充「未直接提及 / 未明确提及 / 未找到 / 没有提到 / 无法回答 / 资料中没有 / 没有相关」等；引用判据识别「【无…】」；新增统一拒答文案 `UNSUPPORTED_ANSWER`。
  - `app/api/service.py`、`app/api/main.py`：判为拒答时**分级清理**——纯拒答（去空白后 ≤20 字）统一为「资料未提及。」；混合答案保留正文、仅去掉出处（流式 done 分支同样处理），两种情形都清空引用。
  - `app/core/chain.py`：系统提示词增加「禁止推测，禁止按相邻学年、相近内容推断」。
- 验证：全量 120 项测试通过；干净个人档案库实测两例不可答题均返回「资料未提及。」且引用为空，可答题仍正常带引用。
- 说明：分级清理避免了「整段替换」把混合答案里的正确部分一并丢掉（如 q18 的住宿标准），也保证代码行为与 `m5_matrix.csv` 的评测口径一致。
- 当前包名与 SHA256 以 `04-交付包\SHA256SUMS.txt` 为准，本文件不写自身哈希。

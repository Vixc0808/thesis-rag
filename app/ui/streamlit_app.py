import html
import os

import streamlit as st

from app.ui import client

st.set_page_config(page_title="私有文档知识库问答", layout="wide")

APP_CSS = """
<style>
:root {
    --kb-primary: #1F4E5F;
    --kb-ink: #16323C;
    --kb-muted: #5A6B75;
    --kb-line: #E1E8EE;
    --kb-bg: #F5F7FA;
    --kb-card: #FFFFFF;
}
html, body, [class*="css"] {
    font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", system-ui, sans-serif;
}
.stApp { background: var(--kb-bg); }
.block-container { padding-top: 2.2rem; padding-bottom: 3.2rem; max-width: 1180px; }
h1, h2, h3 { color: var(--kb-ink); letter-spacing: 0.01em; }
h1 { font-weight: 700; }
p, li, .stMarkdown { line-height: 1.75; }
.kb-subtitle {
    color: var(--kb-muted);
    font-size: 0.98rem;
    margin-top: -0.5rem;
    margin-bottom: 1.4rem;
}
[data-testid="stSidebar"] { background: #EDF3F6; border-right: 1px solid #D8E2E8; }
[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
.status-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.status-ok { background: #DCF2E6; color: #176A45; }
.status-warn { background: #FFF1D6; color: #8A5A00; }
.status-bad { background: #FBE0E0; color: #8C2F2F; }
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 6px 0 18px;
}
.stat-card {
    background: var(--kb-card);
    border: 1px solid var(--kb-line);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(16, 42, 51, 0.04);
}
.stat-label { color: #6A7A84; font-size: 0.78rem; letter-spacing: 0.04em; }
.stat-value {
    color: var(--kb-ink);
    font-size: 1.24rem;
    font-weight: 700;
    margin-top: 4px;
    word-break: break-all;
}
.stat-hint { color: #82919A; font-size: 0.72rem; margin-top: 2px; }
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #B9CBD5;
    border-radius: 14px;
    padding: 10px 14px;
}
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"] button { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button * { display: none !important; }
[data-testid="stFileUploaderDropzone"] button::after {
    content: "选择文件";
    font-size: 0.9rem;
    font-weight: 500;
}
[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid var(--kb-line);
    border-radius: 14px;
    padding: 10px 14px;
    box-shadow: 0 1px 2px rgba(16, 42, 51, 0.03);
}
[data-testid="stChatMessage"] p { line-height: 1.75; }
.citation-card {
    background: #F7FAFC;
    border: 1px solid #DCE6EC;
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 6px;
    font-size: 0.9rem;
}
.citation-index { color: var(--kb-primary); font-weight: 700; margin-right: 6px; }
.citation-score { float: right; color: var(--kb-muted); font-size: 0.82rem; }
.citation-path { color: #8A99A2; font-size: 0.75rem; margin-top: 2px; }
.kb-empty {
    background: var(--kb-card);
    border: 1px dashed #C6D5DE;
    border-radius: 14px;
    padding: 18px 20px;
    color: var(--kb-muted);
}
.kb-empty strong { color: var(--kb-primary); }
[data-testid="stExpander"] { border: 1px solid var(--kb-line); border-radius: 12px; background: #FFFFFF; }
[data-testid="stAlert"] { border-radius: 12px; }
footer { visibility: hidden; }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)
if os.getenv("KB_HIDE_TOPBAR", "0") == "1":
    st.markdown(
        "<style>header[data-testid='stHeader']{display:none;}</style>",
        unsafe_allow_html=True,
    )

st.title("私有文档知识库问答系统")
st.markdown(
    '<div class="kb-subtitle">本地 Ollama · BGE-M3 · Chroma ｜ 私有文档问答与出处溯源</div>',
    unsafe_allow_html=True,
)


def show_error(exc: client.APIError) -> None:
    st.error(f"[{exc.code}] {exc.message}")


def status_pill(label: str, css_class: str) -> None:
    st.markdown(
        f'<span class="status-pill {css_class}">{label}</span>',
        unsafe_allow_html=True,
    )


def stat_card(column, label: str, value: str, hint: str = "") -> None:
    column.markdown(
        f'<div class="stat-card"><div class="stat-label">{html.escape(label)}</div>'
        f'<div class="stat-value">{html.escape(value)}</div>'
        f'<div class="stat-hint">{html.escape(hint)}</div></div>',
        unsafe_allow_html=True,
    )


def render_citations(
    citations: list[dict], context_sources: list[dict] | None = None
) -> None:
    if citations:
        label = "引用出处"
        items = citations
    elif context_sources:
        label = "参考片段（回答未标注引用出处）"
        items = context_sources
    else:
        return
    with st.expander(f"{label} · {len(items)} 条", expanded=True):
        for item in items:
            index = item.get("index", "")
            file_name = html.escape(str(item.get("file", "")))
            location = html.escape(str(item.get("location", "")))
            path = html.escape(str(item.get("path", "")))
            try:
                score = float(item.get("score", 0))
            except (TypeError, ValueError):
                score = 0.0
            score = max(0.0, min(score, 1.0))
            st.markdown(
                f'<div class="citation-card"><span class="citation-index">[{index}]</span>'
                f"<b>{file_name}</b> · {location}"
                f'<span class="citation-score">score {score:.3f}</span>'
                f'<div class="citation-path">{path}</div></div>',
                unsafe_allow_html=True,
            )
            st.progress(score)


@st.cache_data(ttl=10)
def cached_health(api_base: str) -> dict:
    return client.health()


health_status = None
with st.sidebar:
    st.markdown("### 服务状态")
    try:
        health_status = cached_health(client.base_url())
        if health_status["status"] == "ok":
            status_pill("正常", "status-ok")
        else:
            status_pill("降级", "status-warn")
            reasons = health_status.get("reasons", [])
            if reasons:
                st.caption("原因：" + ", ".join(reasons))
        st.caption(f"生成模型 · {health_status.get('ollama_model', '')}")
        st.caption(f"嵌入模型 · {health_status.get('embed_model', '')}")
    except client.APIError as exc:
        status_pill("连不上", "status-bad")
        show_error(exc)
    except Exception:
        status_pill("连不上", "status-bad")
        st.error("无法连接后端，请先启动 API")
    st.divider()
    st.caption("单机单用户 · 文档留在本机")

documents = []
documents_error = None
try:
    documents = client.list_documents()
except client.APIError as exc:
    documents_error = exc

settings = None
settings_error = None
try:
    settings = client.get_settings()
except client.APIError as exc:
    settings_error = exc

tab_kb, tab_chat, tab_settings = st.tabs(["知识库", "问答", "设置"])

with tab_kb:
    upload_notice = st.session_state.pop("upload_notice", None)
    if upload_notice:
        st.success(upload_notice)
    service_label = "正常" if health_status and health_status["status"] == "ok" else (
        "降级" if health_status else "连不上"
    )
    embed_model = health_status.get("embed_model", "—") if health_status else "—"
    chunk_total = sum(int(item.get("chunks", 0)) for item in documents)
    stat_columns = st.columns(4)
    stat_card(stat_columns[0], "文档数", str(len(documents)), "已入库文件")
    stat_card(stat_columns[1], "片段数", str(chunk_total), "检索单元")
    stat_card(stat_columns[2], "嵌入模型", embed_model, "本地 CPU")
    stat_card(stat_columns[3], "服务状态", service_label, "Ollama + Chroma")

    with st.container(border=True):
        st.subheader("上传文档")
        uploads = st.file_uploader(
            "支持 PDF / DOCX / MD / TXT，单文件不超过 50MB",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
        )
        if st.button("上传", disabled=not uploads):
            notices: list[str] = []
            with st.spinner("解析与向量化中..."):
                for item in uploads:
                    try:
                        result = client.upload_document(
                            item.name,
                            item.getvalue(),
                            item.type or "application/octet-stream",
                        )
                        notices.append(
                            f"{result['source']}：片段 {result['chunks']}"
                            + (
                                f"（{result['reason']}）"
                                if result.get("reason")
                                else ""
                            )
                        )
                    except client.APIError as exc:
                        show_error(exc)
            if notices:
                st.session_state["upload_notice"] = "；".join(notices)
                st.rerun()

    st.subheader("文档列表")
    if documents_error is not None:
        show_error(documents_error)
    if documents:
        st.dataframe(
            [
                {
                    "文件": item["file"],
                    "片段": item["chunks"],
                    "状态": "存在" if item["exists"] else "缺失",
                    "路径": item["path"],
                    "doc_id": item["doc_id"],
                }
                for item in documents
            ],
            width="stretch",
        )
        labels = {
            f"{item['file']} · {item['doc_id'][:8]}": item for item in documents
        }
        choice = st.selectbox("选择要删除的文档", list(labels))
        delete_file = st.checkbox("同时删除磁盘文件")
        if st.button("删除"):
            with st.spinner("删除中..."):
                try:
                    client.delete_document(labels[choice]["doc_id"], delete_file)
                    st.toast("已删除")
                    st.rerun()
                except client.APIError as exc:
                    show_error(exc)
    else:
        st.markdown(
            '<div class="kb-empty"><strong>知识库为空</strong><br>'
            "先在上方上传 PDF、DOCX、MD 或 TXT，再到「问答」页提问。"
            "答案会标出文件名、页码/片段号和相似度。</div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("索引维护")
        if st.session_state.get("maintenance"):
            st.json(st.session_state["maintenance"])
        col_rebuild, col_reconcile = st.columns(2)
        with col_rebuild:
            if st.button("重建索引"):
                with st.spinner("重建中..."):
                    try:
                        result = client.rebuild()
                        st.session_state["maintenance"] = {
                            "action": "rebuild",
                            **result,
                        }
                        if result.get("errors"):
                            st.warning(
                                "以下文件被跳过："
                                + ", ".join(e["file"] for e in result["errors"])
                            )
                        st.rerun()
                    except client.APIError as exc:
                        show_error(exc)
        with col_reconcile:
            if st.button("对账"):
                with st.spinner("对账中..."):
                    try:
                        result = client.reconcile()
                        st.session_state["maintenance"] = {
                            "action": "reconcile",
                            **result,
                        }
                        st.rerun()
                    except client.APIError as exc:
                        show_error(exc)

with tab_chat:
    st.subheader("知识库问答")
    col_topk, col_score, col_stream = st.columns(3)
    default_top_k = int(settings["top_k"]) if settings else 5
    default_min_score = float(settings["min_score"]) if settings else 0.35
    top_k = col_topk.number_input(
        "topK", min_value=1, max_value=20, value=default_top_k, key="chat_top_k"
    )
    min_score = col_score.number_input(
        "相似度阈值",
        min_value=0.0,
        max_value=1.0,
        value=default_min_score,
        step=0.05,
        key="chat_min_score",
    )
    use_stream = col_stream.checkbox("流式输出", value=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("incomplete"):
                st.warning("生成中断，本条回答不完整，未计入后续对话历史。")
            render_citations(
                message.get("citations", []), message.get("context_sources", [])
            )

    question = st.chat_input("输入问题")
    if question:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.messages
            if not item.get("incomplete")
        ][-12:]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            text = ""
            citations: list[dict] = []
            context_sources: list[dict] = []
            error = ""
            with st.spinner("检索与生成中..."):
                try:
                    if use_stream:
                        for event in client.stream_chat(
                            question, history, int(top_k), float(min_score)
                        ):
                            if event.get("delta"):
                                text += event["delta"]
                                placeholder.markdown(text)
                            if event.get("error"):
                                raise client.APIError(
                                    event["error"], event.get("message", "")
                                )
                            if event.get("done"):
                                if event.get("answer") is not None:
                                    text = event["answer"]
                                    placeholder.markdown(text)
                                citations = event.get("citations", [])
                                context_sources = event.get("context_sources", [])
                                break
                    else:
                        result = client.chat(
                            question, history, int(top_k), float(min_score)
                        )
                        text = result["answer"]
                        citations = result.get("citations", [])
                        context_sources = result.get("context_sources", [])
                        placeholder.markdown(text)
                except client.APIError as exc:
                    error = f"[{exc.code}] {exc.message}"
                    show_error(exc)
            render_citations(citations, context_sources)
        content = text if text else error
        message_record = {
            "role": "assistant",
            "content": content,
            "citations": citations,
            "context_sources": context_sources,
        }
        if error:
            message_record["incomplete"] = True
        st.session_state.messages.append(message_record)

with tab_settings:
    st.subheader("运行设置")
    settings_notice = st.session_state.pop("settings_notice", None)
    if settings_notice:
        st.success(settings_notice)
    updated_settings = st.session_state.pop("settings_updated", None)
    if updated_settings:
        st.json(updated_settings)
    if settings_error is not None:
        show_error(settings_error)

    if settings:
        with st.container(border=True):
            with st.form("settings_form"):
                new_top_k = st.number_input(
                    "topK",
                    min_value=1,
                    max_value=20,
                    value=int(settings["top_k"]),
                    key="settings_top_k",
                )
                new_min_score = st.number_input(
                    "相似度阈值",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(settings["min_score"]),
                    step=0.05,
                    key="settings_min_score",
                )
                backends = ["ollama", "cloud"]
                new_backend = st.selectbox(
                    "生成后端",
                    backends,
                    index=backends.index(settings["llm_backend"])
                    if settings["llm_backend"] in backends
                    else 0,
                    key="settings_backend",
                )
                new_model = st.text_input(
                    "本地模型", value=settings["ollama_model"], key="settings_model"
                )
                new_key = st.text_input(
                    "云端 API Key（仅切换到 cloud 时填写）",
                    type="password",
                    key="settings_key",
                )
                clear_key = st.checkbox(
                    "清空云端 API Key（需先把后端切回 Ollama）",
                    key="settings_clear_key",
                )
                submitted = st.form_submit_button("保存")
            if submitted:
                if clear_key and new_backend == "cloud":
                    st.error("当前是云端后端，不能清空 Key：请先切回 Ollama 再清空。")
                else:
                    try:
                        updated = client.update_settings(
                            top_k=int(new_top_k),
                            min_score=float(new_min_score),
                            llm_backend=new_backend,
                            ollama_model=new_model,
                            cloud_api_key="" if clear_key else (new_key or None),
                        )
                        st.session_state.pop("chat_top_k", None)
                        st.session_state.pop("chat_min_score", None)
                        st.session_state.pop("settings_key", None)
                        st.session_state.pop("settings_clear_key", None)
                        st.session_state["settings_notice"] = (
                            "已保存（仅当前进程有效，重启回到 .env）"
                        )
                        st.session_state["settings_updated"] = updated
                        st.rerun()
                    except client.APIError as exc:
                        show_error(exc)
            st.caption("修改只影响当前进程；持久化请改 .env 后重启。")

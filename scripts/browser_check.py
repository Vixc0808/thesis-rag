import argparse
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Playwright 浏览器验收：上传、问答、设置")
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "experiments"))
    parser.add_argument("--expect", default="周五|星期五")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    upload_dir = Path(tempfile.mkdtemp(prefix="thesis-rag-browser-"))
    sample = upload_dir / "browser-upload.md"
    sample.write_text(
        "# 浏览器验收\n浏览器上传测试内容：蓝色工牌每周五领取。",
        encoding="utf-8",
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(args.url, wait_until="load", timeout=60000)
        page.wait_for_selector("text=私有文档知识库问答系统", timeout=60000)

        page.get_by_role("tab", name="知识库").click()
        page.wait_for_selector("text=上传文档", timeout=30000)
        if page.locator("text=知识库为空").count():
            page.screenshot(path=str(out_dir / "m6-ui-empty.png"), full_page=True)

        page.set_input_files("input[type=file]", str(sample))
        page.get_by_role("button", name="上传").click()
        page.wait_for_selector(r"text=/browser-upload\.md：片段/", timeout=180000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(out_dir / "m6-ui-kb.png"), full_page=True)
        page.screenshot(path=str(out_dir / "m6-ui-upload.png"), full_page=True)

        page.get_by_role("tab", name="问答").click()
        chat = page.get_by_placeholder("输入问题")
        chat.fill("蓝色工牌什么时候领取？")
        chat.press("Enter")
        page.wait_for_selector(f"text=/{args.expect}/", timeout=180000)
        page.wait_for_selector("text=引用出处", timeout=180000)
        expander = page.locator('[data-testid="stExpander"]').first
        if expander.count():
            try:
                expander.locator("summary").first.click()
            except Exception:
                pass
            page.evaluate(
                "() => document.querySelectorAll('[data-testid=\"stExpander\"] details')"
                ".forEach((item) => { item.open = true; })"
            )
            try:
                page.wait_for_selector(".citation-card", timeout=30000)
            except Exception:
                pass
        page.screenshot(path=str(out_dir / "m6-ui-chat.png"), full_page=True)

        page.get_by_role("tab", name="设置").click()
        page.wait_for_selector("text=生成后端", timeout=30000)
        page.screenshot(path=str(out_dir / "m6-ui-settings.png"), full_page=True)

        print("title:", page.title())
        print("tabs:", page.get_by_role("tab").all_inner_texts())
        print("expect:", args.expect, "found")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

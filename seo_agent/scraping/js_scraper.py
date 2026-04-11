import asyncio
from playwright.async_api import async_playwright

async def _scrape_js_page(url: str, browser) -> dict:
    page = await browser.new_page()
    await page.set_extra_http_headers({"Accept-Language": "en-US,en;q=0.9"})
    await page.set_viewport_size({"width": 1280, "height": 800})
    await page.goto(url, wait_until="networkidle", timeout=30_000)
    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    await page.wait_for_timeout(2000)

    title      = await page.title()
    paragraphs = await page.eval_on_selector_all("p", "els => els.map(e => e.innerText)")
    links      = await page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")

    await page.close()
    return {"url": url, "title": title, "paragraphs": paragraphs, "links": links}

async def _run(urls: list[str]) -> list[dict]:
    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for url in urls:
            try:
                data = await _scrape_js_page(url, browser)
                results.append(data)
                print(f"[OK] {url}")
            except Exception as e:
                print(f"[ERR] {url} — {e}")
        await browser.close()
    return results

def scrape_js_pages(urls: list[str]) -> list[dict]:
    """Sync wrapper so main.py stays simple."""
    return asyncio.run(_run(urls))
"""End-to-end checks against a running Compose project and installed Chrome."""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 1000})
    page.goto("http://127.0.0.1:8000/")
    page.click("#run")
    page.wait_for_function("document.querySelector('#prob').textContent === '31.4%'")
    page.click("#dist")
    assert page.locator("#title").inner_text() == "Score distribution"
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.locator("#score").press("End")
    page.click("#run")
    page.wait_for_function("document.querySelector('#requests').textContent === '2'")
    assert page.locator("#prob").inner_text() not in ("31.4%", "—")
    assert page.request.get("http://127.0.0.1:5000/health").ok
    assert page.request.get("http://127.0.0.1:8000/docs").ok
    browser.close()

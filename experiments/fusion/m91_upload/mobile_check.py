"""Exercise the local site with a touch viewport and browser file chooser."""

from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def check():
    photos = sorted(Path("data/joint/J02/inputs").resolve().glob("*.jpg"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(
            viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
        )
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith("http://127.0.0.1:7891/")
                else route.abort()
            ),
        )
        page.goto("http://127.0.0.1:7891/")
        page.tap("#custom")
        page.select_option("#mode", "joint")
        with page.expect_file_chooser() as picker:
            page.tap("#album")
        picker.value.set_files(photos[:3])
        page.tap("#thumbs button")
        assert page.locator("#thumbs img").count() == 2
        page.select_option("#mode", "dewarp")
        assert page.locator("#fusion").is_hidden()
        with page.expect_file_chooser() as picker:
            page.tap("#shoot")
        picker.value.set_files(photos[0])
        page.wait_for_function(
            "document.querySelector('#thumbs figcaption').textContent.includes('×')"
        )
        print(page.inner_text("#thumbs"), flush=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.select_option("#dewarp", "model")
        page.tap("#run")
        page.wait_for_selector("#run:enabled", timeout=90000)
        print(page.inner_text("#status"), flush=True)
        assert page.locator("#comparison img").count() == 2
        with page.expect_download() as dl:
            page.locator("#links a").first.tap()
        with Image.open(dl.value.path()) as im:
            print(im.size, im.format)
            im.verify()
        dl.value.delete()
        page.tap("#clear")
        assert (
            page.locator("#thumbs img,#comparison img,#extra img,#links a").count() == 0
        )
        page.tap("#eval")
        assert "M5" in page.inner_text("#evaluation")
        browser.close()
        print("PASS")


if __name__ == "__main__":
    check()

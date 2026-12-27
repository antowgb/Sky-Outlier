"""Minimal browser test (Playwright) for the static ``web/`` observatory.

Skipped automatically when Playwright or a Chromium/Chrome binary is unavailable (offline dev
machines); CI installs both via the ``e2e`` extra and ``playwright install chromium``.
"""

from __future__ import annotations

import functools
import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from sky_outlier.export import ExportConfig, export_static_bundle
from sky_outlier.ingest import CutoutRecord
from sky_outlier.schema_check import validate_catalog
from sky_outlier.verify import CatalogMatch, VerificationResult

sync_api = pytest.importorskip("playwright.sync_api")
if TYPE_CHECKING:
    from playwright.sync_api import Browser
REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA = "0" * 64


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serve the repo's ``web/`` under /web and a temporary export bundle under /bundle."""

    bundle_dir: Path

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/bundle/"):
            return str(self.bundle_dir / clean.removeprefix("/bundle/"))
        return str(REPO_ROOT / clean.lstrip("/"))

    def log_message(self, format: str, *args: object) -> None:
        return


def _record(tmp_path: Path, name: str, ra: float, masked: float = 0.0) -> CutoutRecord:
    png = tmp_path / f"{name}.png"
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(png)
    return CutoutRecord(
        object_id=name,
        ra_deg=ra,
        dec_deg=2.0,
        survey="ls-dr10",
        pixscale_arcsec=0.262,
        size_px=224,
        raw_sha256=_SHA,
        sha256=_SHA,
        raw_path=tmp_path / f"{name}.fits",
        cache_path=png,
        masked_fraction=masked,
    )


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    tmp = tmp_path_factory.mktemp("web_e2e")
    records = [
        _record(tmp, "alpha-known", 10.0),
        _record(tmp, "beta-novel", 20.0),
        _record(tmp, "gamma-unqueried", 30.0),
        _record(tmp, "delta-masked", 40.0, masked=0.5),
    ]
    verifications = [
        VerificationResult(
            object_id="alpha-known",
            status="catalogued",
            verified_sources=("ned",),
            matches=(
                CatalogMatch(
                    catalog="NED", identifier="NGC 0001", object_type="G", separation_arcsec=1.2
                ),
            ),
        ),
        VerificationResult(
            object_id="beta-novel", status="uncatalogued", verified_sources=("simbad", "ned")
        ),
    ]
    out = tmp / "bundle"
    manifest = export_static_bundle(records, verifications, ExportConfig(output_dir=out))
    assert validate_catalog(manifest.catalog_json_path) == []

    handler = functools.partial(_Handler, directory=str(REPO_ROOT))
    _Handler.bundle_dir = out
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_api.sync_playwright() as pw:
        launched = None
        for kwargs in ({}, {"channel": "chrome"}):
            try:
                launched = pw.chromium.launch(**kwargs)
                break
            except sync_api.Error:
                continue
        if launched is None:
            pytest.skip("No Chromium/Chrome binary available for Playwright.")
        try:
            yield launched
        finally:
            launched.close()


def test_observatory_loads_bundle_and_never_labels_unverified_as_uncatalogued(
    site: str, browser: Browser
) -> None:
    page = browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(f"{site}/web/index.html?bundle={site}/bundle/catalog.json")
    page.wait_for_function(
        "document.getElementById('loading-state').hidden === true", timeout=15000
    )

    assert page.locator("#error-state").is_hidden()
    assert "4 cutouts" in page.locator("#bundle-meta").inner_text()
    assert page.locator("#count-all").inner_text() == "4"
    assert page.locator("#count-catalogued").inner_text() == "1"
    # Only the cutout whose SIMBAD/NED query succeeded may be 'uncatalogued'.
    assert page.locator("#count-uncatalogued").inner_text() == "1"
    assert page.locator("#count-abstained").inner_text() == "2"

    page.locator("#open-directory-btn").click()
    assert page.locator("#directory-modal").is_visible()
    assert page.locator("#directory-grid > *").count() == 4
    page.locator("#search-input").fill("alpha")
    assert page.locator("#directory-grid > *").count() == 1
    assert page.locator("#directory-grid .coverage-badge").inner_text() == "NED only"
    page.locator("#search-input").fill("beta")
    assert page.locator("#directory-grid .coverage-badge").count() == 0
    assert errors == []
    page.close()


def test_observatory_reports_error_for_missing_bundle(site: str, browser: Browser) -> None:
    page = browser.new_page()
    page.goto(f"{site}/web/index.html?bundle={site}/bundle/does-not-exist.json")
    page.wait_for_selector("#error-state:not([hidden])", timeout=15000)
    assert "catalog.json" in page.locator("#error-message").inner_text()
    page.close()


def test_sky_view_centres_the_selected_cutout(site: str, browser: Browser) -> None:
    page = browser.new_page(reduced_motion="reduce")
    page.goto(f"{site}/web/index.html?bundle={site}/bundle/catalog.json")
    page.wait_for_function(
        "document.getElementById('loading-state').hidden === true", timeout=15000
    )
    box = page.locator("#cosmos-canvas").bounding_box()
    assert box is not None

    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

    page.wait_for_selector("#hover-card:not([hidden])", timeout=5000)
    assert page.locator("#hover-id").inner_text() == page.locator("#detail-id").inner_text()
    page.close()


def test_labels_can_be_downloaded_as_feedback_json(site: str, browser: Browser) -> None:
    page = browser.new_page()
    page.goto(f"{site}/web/index.html?bundle={site}/bundle/catalog.json")
    page.wait_for_function(
        "document.getElementById('loading-state').hidden === true", timeout=15000
    )
    selected = page.locator("#detail-id").inner_text()
    assert page.locator("#download-feedback-btn").is_disabled()

    page.locator("#label-artifact-btn").click()
    with page.expect_download() as download:
        page.locator("#download-feedback-btn").click()

    saved = Path(download.value.path()).read_text(encoding="utf-8")
    assert json.loads(saved) == [{"object_id": selected, "label": "artifact"}]
    page.close()

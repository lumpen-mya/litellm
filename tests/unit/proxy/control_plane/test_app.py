import tempfile
from datetime import timedelta
from itertools import repeat
from os import utime
from pathlib import Path
from typing import Final

import jwt
import pytest
from anyio import Path as AsyncPath
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from pydantic import SecretStr
from starlette.staticfiles import StaticFiles

from litellm._version import version
from litellm.proxy.control_plane.app import LicenseRequired, create_app
from litellm.proxy.control_plane.audit.pipeline import Batch, Delivered, DeliveryResult
from litellm.proxy.control_plane.auth.dependencies import get_token_verifier
from litellm.proxy.control_plane.auth.jwt import PyJwkClientLookup, SessionTokenCodec, build_token_verifier
from litellm.proxy.control_plane.auth.login import LOCKOUT_FAILURES, LoginService, LoginThrottle
from litellm.proxy.control_plane.auth.rbac import VIEWER_ROLE, build_principal
from litellm.proxy.control_plane.auth.router import get_login_service
from litellm.proxy.control_plane.container import InvalidRolePolicy, build_container
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from litellm.proxy.middleware.per_request_root_path_middleware import PerRequestRootPathMiddleware
from litellm.proxy.ui_static import mount_admin_ui

MASTER_KEY: Final = "01234567890123456789012345678901"


class Licensed:
    def is_premium(self) -> bool:
        return True


class Unlicensed:
    def is_premium(self) -> bool:
        return False


class BrokenCloseSink:
    name: Final = "broken"

    async def deliver(self, batch: Batch) -> DeliveryResult:
        return Delivered(len(batch))

    async def close(self) -> None:
        raise RuntimeError("sink refused to close")


class ShutdownCounter(SpanProcessor):  # mutable-ok: counts provider shutdowns for assertions
    def __init__(self) -> None:
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1


def _settings(**overrides: object) -> ControlPlaneSettings:
    return ControlPlaneSettings.model_validate(
        {"LITELLM_MASTER_KEY": MASTER_KEY, "UI_USERNAME": "admin", "UI_PASSWORD": "pw", **overrides}
    )


def _client(settings: ControlPlaneSettings | None = None) -> TestClient:
    return TestClient(create_app(build_container(settings or _settings()), Licensed()))


@pytest.fixture
def control_plane_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LITELLM_UI_PATH", str(tmp_path))
    (tmp_path / "litellm-control-plane-ui.txt").write_text("control_plane_api\n", encoding="utf-8")
    (tmp_path / "index.html").touch()
    (tmp_path / "_next").mkdir()
    return tmp_path


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_app_refuses_to_build_without_a_valid_license() -> None:
    with pytest.raises(LicenseRequired):
        create_app(build_container(_settings()), Unlicensed())


def test_health_routes_need_no_credentials() -> None:
    client: Final = _client()
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"))
def test_ui_discovery_advertises_the_configured_control_plane_api(path: str, control_plane_export: Path) -> None:
    response: Final = _client(_settings(api_prefix="/control/v1")).get(path, headers={"Origin": "https://other.test"})
    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert body["mode"] == "control_plane_api"
    assert body["control_plane_api_prefix"] == "/control/v1"
    assert body["litellm_version"] == (None if version == "unknown" else version)
    assert body["is_control_plane"] is False
    assert body["workers"] == []
    assert body["proxy_base_url"] is None
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("root", ("", "/control"))
def test_control_plane_does_not_serve_unmarked_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.setenv("LITELLM_UI_PATH", str(tmp_path))
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (tmp_path / "index.html").write_text("<html>Legacy home</html>", encoding="utf-8")
    (tmp_path / "login.html").write_text("<html>Legacy login</html>", encoding="utf-8")
    (tmp_path / "_next").mkdir()
    (tmp_path / "_next" / "dashboard.js").touch()
    client: Final = _client()
    for prefix in {"", root}:
        for path in (
            "/ui/",
            "/ui/login/",
            "/_next/dashboard.js",
            "/.well-known/litellm-ui-config",
            "/litellm/.well-known/litellm-ui-config",
        ):
            assert client.get(prefix + path).status_code == 404
    proxy: Final = FastAPI()
    mount_admin_ui(proxy)
    assert TestClient(proxy).get("/ui/login/").text == "<html>Legacy login</html>"


def test_control_plane_serves_the_dashboard_export(control_plane_export: Path) -> None:
    tmp_path: Final = control_plane_export
    (tmp_path / "index.html").write_text("<html>Dashboard home</html>", encoding="utf-8")
    (tmp_path / "login.html").write_text("<html>Dashboard login</html>", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text("export {};", encoding="utf-8")
    client: Final = _client()
    assert client.get("/ui/").text == "<html>Dashboard home</html>"
    login: Final = client.get("/ui/login/")
    assert login.text == "<html>Dashboard login</html>"
    assert login.headers["X-Frame-Options"] == "DENY"
    assert login.headers["Content-Security-Policy"] == "frame-ancestors 'none'"
    assert client.get("/_next/dashboard.js").text == "export {};"
    assert client.get("/litellm-asset-prefix/_next/dashboard.js").text == "export {};"


@pytest.mark.parametrize("request_prefix", ("", "/gateway"))
def test_control_plane_ui_uses_server_root_path(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, request_prefix: str
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/gateway")
    (tmp_path / "index.html").write_text(
        '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>', encoding="utf-8"
    )
    assets: Final = tmp_path / "_next"
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    (assets / "dashboard.mjs").write_text(script, encoding="utf-8")
    (assets / "dashboard.js.map").write_text('{"file":"/litellm-asset-prefix/_next/dashboard.js"}', encoding="utf-8")
    client: Final = _client()
    html: Final = client.get(f"{request_prefix}/ui/")
    assert html.status_code == 200
    assert html.text == '<script src="/gateway/_next/dashboard.js"></script>'
    rewritten: Final = 'fetch("/gateway/.well-known/litellm-ui-config");'
    assert client.get(f"{request_prefix}/_next/dashboard.js").text == rewritten
    assert client.get(f"{request_prefix}/_next/dashboard.mjs").text == rewritten
    assert client.get(f"{request_prefix}/_next/dashboard.js.map").json() == {"file": "/gateway/_next/dashboard.js"}
    discovery: Final = client.get(f"{request_prefix}/.well-known/litellm-ui-config")
    assert discovery.status_code == 200
    assert discovery.json()["server_root_path"] == "/gateway"
    assert discovery.json()["control_plane_api_prefix"] == "/api/v1"
    assert client.get(f"{request_prefix}/litellm/.well-known/litellm-ui-config").json() == discovery.json()
    docs: Final = client.get("/api/v1/docs")
    assert 'data-openapi-url="/api/v1/openapi.json"' in docs.text


def test_proxy_and_control_plane_serve_their_own_roots_from_a_shared_export(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    html: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")

    proxy: Final = FastAPI(root_path="/proxy")
    mount_admin_ui(proxy)
    proxy_client: Final = TestClient(proxy)
    assert proxy_client.get("/proxy/ui/").text == '<script src="/proxy/_next/dashboard.js"></script>'
    assert proxy_client.get("/proxy/_next/dashboard.js").text == 'fetch("/proxy/.well-known/litellm-ui-config");'

    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    control_client: Final = _client()
    assert control_client.get("/control/ui/").text == '<script src="/control/_next/dashboard.js"></script>'
    assert control_client.get("/control/_next/dashboard.js").text == 'fetch("/control/.well-known/litellm-ui-config");'
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == html
    assert (assets / "dashboard.js").read_text(encoding="utf-8") == script


@pytest.mark.parametrize("startup_root", ("", "/api"))
def test_proxy_ui_static_representation_uses_only_the_startup_root(
    control_plane_export: Path, startup_root: str
) -> None:
    html: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    files: Final = control_plane_export / "_next"
    (control_plane_export / "index.html").write_text(html)
    (files / "dashboard.js").write_text(script)
    app: Final = FastAPI(root_path=startup_root)
    mount_admin_ui(app)
    app.add_middleware(PerRequestRootPathMiddleware, root_paths=("/tenant-a", "/tenant-b"))
    client: Final = TestClient(app)
    expected_html: Final = html.replace("/litellm-asset-prefix", startup_root) if startup_root else html
    expected_script: Final = (
        script.replace("/litellm/.well-known", f"{startup_root}/.well-known") if startup_root else script
    )
    first: Final = client.get("/tenant-a/_next/dashboard.js")
    for prefix in ("/tenant-a", "/tenant-b"):
        assert client.get(f"{prefix}/ui/").text == expected_html
        response = client.get(f"{prefix}/_next/dashboard.js")
        assert response.text == expected_script
        assert response.headers["etag"] == first.headers["etag"]
        assert (
            client.get(f"{prefix}/_next/dashboard.js", headers={"If-None-Match": first.headers["etag"]}).status_code
            == 304
        )
    assert (control_plane_export / "index.html").read_text() == html
    assert (files / "dashboard.js").read_text() == script
    if not startup_root:
        baseline: Final = FastAPI()
        baseline.mount("/_next", StaticFiles(directory=files))
        assert first.headers["etag"] == TestClient(baseline).get("/_next/dashboard.js").headers["etag"]


def test_control_plane_discovery_uses_the_asgi_request_root_path(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    app: Final = create_app(build_container(_settings()), Licensed())
    response: Final = TestClient(app, root_path="/mounted").get("/mounted/.well-known/litellm-ui-config")
    assert response.status_code == 200
    assert response.json()["server_root_path"] == "/mounted"


def test_control_plane_ui_uses_its_asgi_mount_prefix(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    asset_path: Final = "/litellm-asset-prefix/_next/dashboard.js"
    discovery_path: Final = "/litellm/.well-known/litellm-ui-config"
    html: Final = f'<script src="{asset_path}"></script>'
    script: Final = f'fetch("{discovery_path}");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    (assets / "legacy.js").write_bytes(b"// legacy code page \xa0")
    app: Final = create_app(build_container(_settings()), Licensed())
    parent: Final = FastAPI()
    parent.mount("/mounted", app)
    client: Final = TestClient(parent)
    unmounted: Final = TestClient(app)

    original: Final = unmounted.get("/ui/")
    response: Final = client.get("/mounted/ui/", headers={"If-None-Match": original.headers["etag"]})
    assert response.status_code == 200, response.text
    assert response.text == '<script src="/mounted/_next/dashboard.js"></script>'
    assert client.get(asset_path).status_code == 404
    assert client.get("/mounted/_next/dashboard.js").text == 'fetch("/mounted/.well-known/litellm-ui-config");'
    assert client.get("/mounted/_next/legacy.js").content == b"// legacy code page \xa0"
    assert client.get("/mounted/.well-known/litellm-ui-config").json()["server_root_path"] == "/mounted"
    assert original.text == html
    assert unmounted.get(asset_path).text == script


def test_mounted_ui_revalidates_rewritten_assets(control_plane_export: Path) -> None:
    tmp_path: Final = control_plane_export
    (tmp_path / "index.html").write_text("<html>Dashboard</html>", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    script: Final = assets / "dashboard.js"
    script.write_text('const prefix = "/litellm-asset-prefix";', encoding="utf-8")
    timestamp: Final = 1_700_000_000
    utime(script, (timestamp, timestamp))
    app: Final = create_app(build_container(_settings()), Licensed())
    parent: Final = FastAPI()
    parent.mount("/first", app)
    parent.mount("/second", app)
    client: Final = TestClient(parent)
    path: Final = "/first/_next/dashboard.js"

    response: Final = client.get(path)
    assert response.status_code == 200
    assert response.text == 'const prefix = "/first";'
    assert "etag" in response.headers
    etag: Final = response.headers["etag"]
    last_modified: Final = response.headers["last-modified"]
    head: Final = client.head(path)
    assert head.content == b""
    assert head.headers["etag"] == etag
    assert head.headers["content-length"] == str(len(response.content))

    other: Final = client.get(
        "/second/_next/dashboard.js",
        headers={"If-None-Match": etag, "If-Modified-Since": last_modified},
    )
    assert other.status_code == 200
    assert other.text == 'const prefix = "/second";'
    assert other.headers["etag"] != etag

    revalidated: Final = client.get(path, headers={"If-None-Match": etag})
    assert revalidated.status_code == 304
    assert revalidated.content == b""
    assert revalidated.headers["etag"] == etag
    assert client.head(path, headers={"If-Modified-Since": last_modified}).status_code == 304

    script.write_text('const PREFIX = "/litellm-asset-prefix";', encoding="utf-8")
    utime(script, (timestamp + 1, timestamp + 1))
    updated: Final = client.get(path, headers={"If-None-Match": etag, "If-Modified-Since": last_modified})
    assert updated.status_code == 200
    assert updated.text == 'const PREFIX = "/first";'
    assert updated.headers["etag"] != etag


def test_control_plane_reuses_rewritten_bytes_until_the_asset_changes(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    script: Final = control_plane_export / "_next" / "dashboard.js"
    script.write_text('const prefix = "/litellm-asset-prefix";')
    client: Final = _client()
    url: Final = "/control/_next/dashboard.js"
    first: Final = client.get(url)
    assert first.text == 'const prefix = "/control";'
    original: Final = AsyncPath.read_text

    async def no_asset_read(path: AsyncPath, encoding: str | None = None) -> str:
        if str(path) == str(script):
            pytest.fail("A warm rewritten asset should not read the file")
        return await original(path, encoding=encoding)

    with monkeypatch.context() as context:
        context.setattr(AsyncPath, "read_text", no_asset_read)
        cached: Final = client.get(url, headers={"Range": "bytes=16-23", "If-Range": first.headers["etag"]})
        assert (cached.status_code, cached.content) == (206, b"/control")
    script.write_text('const updatedPrefix = "/litellm-asset-prefix";')
    assert client.get(url).text == 'const updatedPrefix = "/control";'


def test_control_plane_rebases_an_export_already_rewritten_by_a_legacy_proxy(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    html: Final = '<script src="/gateway/_next/dashboard.js"></script>'
    script: Final = 'fetch("/gateway/.well-known/litellm-ui-config");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    client: Final = _client()
    assert client.get("/control/ui/").text == '<script src="/control/_next/dashboard.js"></script>'
    assert client.get("/control/_next/dashboard.js").text == 'fetch("/control/.well-known/litellm-ui-config");'
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == html
    assert (assets / "dashboard.js").read_text(encoding="utf-8") == script


@pytest.mark.parametrize("root", ("", "/control"))
@pytest.mark.parametrize("range_header", ("bytes=0-15", "bytes=999999-"))
def test_mounted_ui_ignores_range_for_not_found_page(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, range_header: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (control_plane_export / ".litellm_ui_ready").touch()
    (control_plane_export / "404.html").write_text(
        '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>', encoding="utf-8"
    )
    client: Final = _client()
    response: Final = client.get(f"{root}/ui/missing/", headers={"Range": range_header})
    assert response.status_code == 404, response.text
    assert response.text == f'<script src="{root or "/litellm-asset-prefix"}/_next/dashboard.js"></script>'
    assert "content-range" not in response.headers


@pytest.mark.parametrize("root", ("", "/gateway"))
@pytest.mark.parametrize(("range_header", "status"), (("bytes=0-15", 206), ("bytes=999999-", 416)))
def test_proxy_ui_preserves_ranges_for_not_found_page(
    control_plane_export: Path, root: str, range_header: str, status: int
) -> None:
    (control_plane_export / ".litellm_ui_ready").touch()
    fallback: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    (control_plane_export / "404.html").write_text(fallback, encoding="utf-8")
    app: Final = FastAPI(root_path=root)
    mount_admin_ui(app)
    response: Final = TestClient(app).get(f"{root}/ui/missing/", headers={"Range": range_header})
    expected: Final = fallback.replace("/litellm-asset-prefix", root) if root else fallback
    assert response.status_code == status, response.text
    if status == 206:
        assert response.headers["content-range"] == f"bytes 0-15/{len(expected)}"
        assert response.text == expected[:16]
    else:
        assert response.headers["content-range"] == f"bytes */{len(expected)}"


def test_mounted_ui_ranges_slice_the_rewritten_asset(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    (tmp_path / "index.html").write_text("Dashboard", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text('const prefix = "/litellm-asset-prefix";', encoding="utf-8")
    client: Final = _client()
    path: Final = "/control/_next/dashboard.js"
    full: Final = client.get(path)
    monkeypatch.setattr(tempfile, "tempdir", str(assets / "nonexistent"))
    partial: Final = client.get(path, headers={"Range": "bytes=16-23", "If-Range": full.headers["etag"]})
    assert partial.status_code == 206, partial.text
    assert partial.content == b"/control"
    assert partial.headers["content-range"] == f"bytes 16-23/{len(full.content)}"
    assert partial.headers["etag"] == full.headers["etag"]
    unsatisfiable: Final = client.get(path, headers={"Range": "bytes=100-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(full.content)}"
    assert client.get(path, headers={"Range": "bytes=invalid"}).status_code == 400
    full_after_mismatch: Final = client.get(path, headers={"Range": "bytes=16-23", "If-Range": '"different"'})
    assert (full_after_mismatch.status_code, full_after_mismatch.content) == (200, full.content)
    head: Final = client.head(path, headers={"Range": "bytes=16-23"})
    assert (head.status_code, head.headers["content-length"], head.content) == (206, "8", b"")
    multi: Final = client.get(path, headers={"Range": "bytes=0-4,16-23"})
    assert multi.status_code == 206
    boundary: Final = multi.headers["content-type"].split("boundary=")[1]
    assert (
        multi.content
        == (
            f"--{boundary}\r\nContent-Type: {full.headers['content-type']}\r\n"
            f"Content-Range: bytes 0-4/{len(full.content)}\r\n\r\n"
            f"const\r\n--{boundary}\r\nContent-Type: {full.headers['content-type']}\r\n"
            f"Content-Range: bytes 16-23/{len(full.content)}\r\n\r\n"
            f"/control\r\n--{boundary}--"
        ).encode()
    )


def test_control_plane_root_matching_api_prefix_preserves_existing_api_routes(
    control_plane_export: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/api/v1")
    client: Final = _client()
    assert client.get("/api/v1/openapi.json").status_code == 200
    assert client.get("/api/v1/dataplanes").status_code == 401
    assert client.get("/api/v1/.well-known/litellm-ui-config").json()["server_root_path"] == "/api/v1"
    assert client.get("/.well-known/litellm-ui-config").json()["server_root_path"] == "/api/v1"


@pytest.mark.parametrize(
    ("root", "api_prefix", "marked"),
    (
        ("/edge", "/edge/scalar", False),
        ("/edge", "/edge/swagger", False),
        ("/edge", "/edge/ui", True),
        ("", "/ui", True),
    ),
)
def test_existing_api_routes_take_precedence_over_ui_and_reference_assets(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, api_prefix: str, marked: bool
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    if not marked:
        (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    client: Final = _client(_settings(api_prefix=api_prefix))
    for suffix, status in (
        ("/openapi.json", 200),
        ("/docs", 200),
        ("/swagger", 200),
        ("/auth/me", 401),
        ("/dataplanes", 401),
    ):
        response: Final = client.get(f"{api_prefix}{suffix}")
        assert response.status_code == status, response.text
        assert "x-frame-options" not in response.headers
        assert "content-security-policy" not in response.headers
    if marked:
        assert client.get(f"{root}/ui/").headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize(("root", "api_prefix"), (("/scalar", "/reference.js"), ("/swagger", "/swagger-ui-bundle.js")))
@pytest.mark.parametrize(("method", "status"), (("GET", 200), ("HEAD", 200), ("TRACE", 405)))
@pytest.mark.parametrize("slash", ("", "/"))
def test_existing_reference_mount_wins_over_bare_api_prefix(
    monkeypatch: pytest.MonkeyPatch, root: str, api_prefix: str, method: str, status: int, slash: str
) -> None:
    baseline: Final = _client(_settings(api_prefix=api_prefix))
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    mounted: Final = _client(_settings(api_prefix=api_prefix))
    expected: Final = baseline.request(method, root + api_prefix + slash, follow_redirects=False)
    response: Final = mounted.request(method, root + api_prefix + slash, follow_redirects=False)
    assert expected.status_code == status
    assert response.status_code == status, response.text
    assert response.content == expected.content
    assert response.headers.get("allow") == expected.headers.get("allow")
    assert response.headers.get("content-type") == expected.headers.get("content-type")


@pytest.mark.parametrize("alias", ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"))
@pytest.mark.parametrize("incoming_root", ("", "/gateway"))
def test_control_plane_discovery_slash_does_not_redirect(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, alias: str, incoming_root: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/gateway")
    client: Final = _client()
    assert client.get(incoming_root + alias).json()["server_root_path"] == "/gateway"
    response: Final = client.get(incoming_root + alias + "/", follow_redirects=False)
    assert response.status_code == 404, response.text
    assert "location" not in response.headers


def test_control_plane_existing_routes_keep_their_headers() -> None:
    client: Final = _client()
    for path in ("/readyz", "/api/v1/swagger", "/api/v1/openapi.json", "/api/v1/dataplanes"):
        response: Final = client.get(path)
        assert response.status_code in (200, 401), response.text
        assert "x-frame-options" not in response.headers
        assert "content-security-policy" not in response.headers
        assert "x-content-type-options" not in response.headers


@pytest.mark.parametrize(
    ("root", "prefix"),
    (("", "/ui"), ("", "/_next"), ("/gateway", "/gateway/scalar"), ("/gateway", "/gateway/swagger")),
)
def test_existing_api_slash_redirect_wins_over_static_routes(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, prefix: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    client: Final = _client(_settings(api_prefix=prefix))
    response: Final = client.get(f"{prefix}/dataplanes/?limit=2", follow_redirects=False)
    assert response.status_code == 307, response.text
    assert response.headers["location"] == f"http://testserver{prefix}/dataplanes?limit=2"
    assert "x-frame-options" not in response.headers


@pytest.mark.parametrize("suffix", ("dataplanes", "docs", "swagger"))
def test_existing_api_method_mismatch_keeps_allow_under_ui(control_plane_export: Path, suffix: str) -> None:
    response: Final = _client(_settings(api_prefix="/ui")).request("TRACE", f"/ui/{suffix}")
    assert response.status_code == 405, response.text
    assert set(response.headers["allow"].split(", ")) == ({"GET"} if suffix == "dataplanes" else {"GET", "HEAD"})
    assert "x-frame-options" not in response.headers


@pytest.mark.parametrize(
    ("root_path", "api_prefix"),
    (("", "/api/v1"), ("/gateway", "/fleet/v1"), ("", "/scalar"), ("", "/swagger")),
)
def test_control_plane_viewers_use_local_assets_and_their_own_schema(root_path: str, api_prefix: str) -> None:
    app: Final = create_app(build_container(_settings(api_prefix=api_prefix)), Licensed())
    client: Final = TestClient(app, root_path=root_path)
    api_url: Final = f"{root_path}{api_prefix}"
    schema_url: Final = f"{api_url}/openapi.json"
    scalar_bundle: Final = f"{root_path}/scalar/scalar-1.81.0.js"
    swagger_bundle: Final = f"{root_path}/swagger/swagger-ui-bundle.js"

    scalar: Final = client.get(f"{api_url}/docs")
    assert scalar.status_code == 200
    assert f'src="{scalar_bundle}"' in scalar.text
    assert f'src="{root_path}/scalar/reference.js"' in scalar.text
    assert f'data-openapi-url="{schema_url}"' in scalar.text
    assert f'data-server-url="{root_path or "/"}"' in scalar.text
    assert client.get(scalar_bundle).status_code == 200
    assert client.get(f"{root_path}/scalar/reference.js").status_code == 200

    swagger: Final = client.get(f"{api_url}/swagger")
    assert swagger.status_code == 200
    assert f'src="{swagger_bundle}"' in swagger.text
    assert f"url: '{schema_url}'" in swagger.text
    assert "/lazy/warm/" not in swagger.text
    assert client.get(swagger_bundle).status_code == 200
    assert client.get(f"{root_path}/docs/oauth2-redirect").status_code == 200

    schema: Final = client.get(schema_url)
    assert schema.status_code == 200
    operation: Final = schema.json()["paths"][f"{api_prefix}/auth/me"]["get"]
    assert operation["security"] == [{"ControlPlaneBearer": []}]
    assert client.get(f"{api_url}/auth/me").status_code == 401
    assert client.get(f"{root_path}/redoc").status_code == 404


def test_unknown_path_returns_an_rfc9457_not_found_body() -> None:
    response: Final = _client().get("/api/v1/not-a-route")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == {
        "type": "urn:litellm:error:not-found",
        "title": "Not Found",
        "status": 404,
        "detail": "Not Found",
    }


def test_wrong_method_returns_an_rfc9457_error_and_preserves_allow() -> None:
    response: Final = _client().post("/api/v1/auth/me")
    assert response.status_code == 405
    assert response.headers["content-type"] == "application/problem+json"
    assert "GET" in response.headers["allow"]
    assert response.json() == {
        "type": "urn:litellm:error:method-not-allowed",
        "title": "Method Not Allowed",
        "status": 405,
        "detail": "Method Not Allowed",
    }


def test_jwks_lookup_errors_make_auth_me_return_401_instead_of_500(caplog: pytest.LogCaptureFixture) -> None:
    settings: Final = _settings(oidc_issuer="https://idp.example.test", oidc_audience="control-plane")
    container: Final = build_container(settings)

    class FailingJwksClient:
        def get_signing_key_from_jwt(self, _token: str) -> str:
            raise OSError("JWKS server is unavailable\nforged-auth-log-entry")

    lookup: Final = PyJwkClientLookup(
        None,
        "https://idp.example.test",
        fetch=lambda _url: {"jwks_uri": "https://idp.example.test/keys"},
        client_factory=lambda _url: FailingJwksClient(),
    )
    verifier: Final = build_token_verifier(settings, container.policy, keys=lookup)
    app: Final = create_app(container, Licensed())
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    token: Final = jwt.encode({"iss": "https://idp.example.test", "sub": "alice"}, "secret", algorithm="HS256")
    with caplog.at_level("DEBUG", logger="LiteLLM Proxy"):
        response: Final = TestClient(app, raise_server_exceptions=False).get("/api/v1/auth/me", headers=_bearer(token))
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"
    assert "forged-auth-log-entry" not in caplog.text


def test_missing_bearer_is_401_error_json_with_a_challenge() -> None:
    response: Final = _client().get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["www-authenticate"].startswith("Bearer ")
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


def test_garbage_bearer_is_401() -> None:
    response: Final = _client().get("/api/v1/auth/me", headers=_bearer("nope"))
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid bearer credentials."


def test_missing_and_non_bearer_credentials_are_audited_as_authentication_failures() -> None:
    client: Final = _client()
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Basic dTpw"}).status_code == 401
    records: Final = client.get("/api/v1/audit/ocsf", headers=_bearer(MASTER_KEY)).json()["items"]
    assert [(record["class_uid"], record["actor"]["user"]["uid"], record["status_detail"]) for record in records] == [
        (3002, "anonymous", "missing bearer"),
        (3002, "anonymous", "missing bearer"),
    ]


def test_master_key_is_a_fleet_wide_cp_admin() -> None:
    body: Final = _client().get("/api/v1/auth/me", headers=_bearer(MASTER_KEY)).json()
    assert body["roles"] == ["admin"]
    assert body["dataplanes"] is None
    assert body["token_kind"] == "master_key"
    assert "dataplanes:write" in body["scopes"]


def test_login_mints_a_session_that_me_accepts() -> None:
    client: Final = _client()
    login: Final = client.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})
    assert login.status_code == 200, login.text
    assert (login.headers["cache-control"], login.headers["pragma"]) == ("no-store", "no-cache")
    token: Final = login.json()
    assert token["token_type"] == "bearer" and token["expires_in"] == _settings().session_ttl_seconds
    me: Final = client.get("/api/v1/auth/me", headers=_bearer(token["access_token"])).json()
    assert (me["subject"], me["roles"], me["token_kind"]) == ("admin", ["admin"], "session")


def test_login_throttle_is_client_scoped_and_includes_retry_after() -> None:
    settings: Final = _settings()
    container: Final = build_container(settings)
    clock: Final = iter(repeat(1000.0))
    password: Final = settings.ui_password
    assert password is not None
    login_service: Final = LoginService(
        sessions=SessionTokenCodec(
            MASTER_KEY,
            settings.session_issuer,
            timedelta(seconds=settings.session_ttl_seconds),
            container.policy,
        ),
        policy=container.policy,
        ttl_seconds=settings.session_ttl_seconds,
        admin_username=settings.ui_username,
        admin_password=password.get_secret_value(),
        throttle=LoginThrottle(lambda: next(clock)),
    )
    app: Final = create_app(container, Licensed())
    app.dependency_overrides[get_login_service] = lambda: login_service
    with (
        TestClient(app, client=("198.51.100.1", 50000)) as client_a,
        TestClient(app, client=("198.51.100.2", 50000)) as client_b,
    ):
        failures: Final = tuple(
            client_a.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
            for _ in range(LOCKOUT_FAILURES)
        )
        assert tuple(response.status_code for response in failures) == (401,) * LOCKOUT_FAILURES
        locked: Final = client_a.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})
        success: Final = client_b.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})

    assert locked.status_code == 429
    assert locked.headers["retry-after"] == "300"
    assert success.status_code == 200, success.text


@pytest.mark.parametrize("body", [{"username": "admin", "password": "wrong"}, {"username": "root", "password": "pw"}])
def test_wrong_credentials_are_401(body: dict[str, str]) -> None:
    response: Final = _client().post("/api/v1/auth/login", json=body)
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


@pytest.mark.parametrize(
    "body",
    [
        {"username": "ádmin", "password": "pw"},
        {"username": "admin", "password": "päss"},
    ],
)
def test_non_ascii_login_credentials_are_401(body: dict[str, str]) -> None:
    response: Final = _client().post("/api/v1/auth/login", json=body)
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


def test_non_ascii_bearer_is_401() -> None:
    response: Final = _client().get("/api/v1/auth/me", headers={"Authorization": b"Bearer caf\xe9"})
    assert response.status_code == 401


def test_login_is_disabled_when_no_admin_user_is_configured() -> None:
    settings: Final = ControlPlaneSettings.model_validate({"LITELLM_MASTER_KEY": MASTER_KEY})
    response: Final = _client(settings).post("/api/v1/auth/login", json={"username": "", "password": ""})
    assert response.status_code == 422
    assert _client(settings).post("/api/v1/auth/login", json={"username": "a", "password": "b"}).status_code == 401


def test_invalid_login_body_is_422_error_json() -> None:
    response: Final = _client().post("/api/v1/auth/login", json={"username": "admin"})
    assert response.status_code == 422
    assert response.json()["type"] == "urn:litellm:error:invalid-request-body"


def test_oversized_control_plane_request_is_rejected_before_json_parsing() -> None:
    response: Final = _client().post(
        "/api/v1/auth/login",
        content=b'{"username":"admin","password":"' + b"x" * (1100 * 1024) + b'"}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["type"] == "urn:litellm:error:request-too-large"


def test_session_scopes_are_reported_and_clamped_to_the_role() -> None:
    settings: Final = _settings()
    container: Final = build_container(settings)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(hours=1), container.policy)
    viewer: Final = build_principal(
        container.policy, "v", None, frozenset({VIEWER_ROLE}), None, frozenset({"eu"}), "session"
    )
    body: Final = _client(settings).get("/api/v1/auth/me", headers=_bearer(codec.mint(viewer))).json()
    assert body["dataplanes"] == ["eu"]
    assert "proxy:write" not in body["scopes"] and "usage:read" in body["scopes"]


def test_master_key_setting_is_a_secret() -> None:
    assert isinstance(_settings().master_key, SecretStr)
    assert MASTER_KEY not in repr(_settings())


def test_custom_roles_from_settings_are_honoured_on_me() -> None:
    settings: Final = _settings(roles={"finops": {"scopes": ["usage:read"], "inherits": ["usage_viewer"]}})
    container: Final = build_container(settings)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(hours=1), container.policy)
    finops: Final = build_principal(container.policy, "f", None, frozenset({"finops"}), None, frozenset(), "session")
    client: Final = TestClient(create_app(container, Licensed()))
    body: Final = client.get("/api/v1/auth/me", headers=_bearer(codec.mint(finops))).json()
    assert (body["roles"], body["scopes"]) == (["finops"], ["usage:read"])


def test_a_role_granting_an_unknown_scope_fails_startup() -> None:
    with pytest.raises(InvalidRolePolicy, match="unknown scope 'nope'"):
        build_container(_settings(roles={"x": {"scopes": ["nope"]}}))


def test_a_role_inheriting_an_unknown_role_fails_startup() -> None:
    with pytest.raises(InvalidRolePolicy, match="inherits unknown role 'ghost'"):
        build_container(_settings(roles={"x": {"inherits": ["ghost"]}}))


def test_tracing_shuts_down_even_when_an_audit_sink_fails_to_close() -> None:
    counter: Final = ShutdownCounter()
    provider: Final = TracerProvider()
    provider.add_span_processor(counter)
    container: Final = build_container(_settings(), tracer_provider=provider, audit_sinks=(BrokenCloseSink(),))
    with TestClient(create_app(container, Licensed())):
        pass
    assert counter.shutdowns == 1

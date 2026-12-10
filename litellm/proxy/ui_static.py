import hashlib
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path as SyncPath
from secrets import token_hex
from typing import Final
from urllib.parse import quote

from anyio import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.responses import FileResponse, MalformedRangeHeader, PlainTextResponse, RangeNotSatisfiable, Response
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Scope

from litellm._logging import verbose_proxy_logger
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import LITELLM_UI_CONFIG_PATH, UI_CONFIG_PATH

_PACKAGED_UI_PATH: Final = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_experimental", "out")
_ASSET_PREFIX: Final = "/litellm-asset-prefix"
_REWRITABLE_ASSETS: Final = (".html", ".js", ".mjs", ".css", ".json", ".map", ".txt", ".svg", ".webmanifest")
_INDEX_ASSET_ROOT: Final = re.compile(r"""\b(?:src|href)=["'](/[^"'?#\s]*?)/_next/""")


def _has_content(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    try:
        with os.scandir(path) as entries:
            return any(entries)
    except OSError:
        return False


def _valid_ui_directory(path: str) -> bool:
    return os.path.exists(os.path.join(path, "index.html")) and os.path.isdir(os.path.join(path, "_next"))


def _is_pre_restructured(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    if os.path.exists(os.path.join(path, ".litellm_ui_ready")):
        return True
    if not os.path.exists(os.path.join(path, "index.html")):
        return False
    try:
        with os.scandir(path) as entries:
            return any(
                entry.is_dir()
                and not entry.name.startswith("_")
                and os.path.exists(os.path.join(entry.path, "index.html"))
                for entry in entries
            )
    except OSError:
        return False


def _select_ui_path() -> str:
    non_root: Final = os.getenv("LITELLM_NON_ROOT", "").lower() == "true"
    default_path: Final = "/var/lib/litellm/ui" if non_root else _PACKAGED_UI_PATH
    runtime_path: Final = os.getenv("LITELLM_UI_PATH", default_path)
    if runtime_path == _PACKAGED_UI_PATH:
        return _PACKAGED_UI_PATH
    if _has_content(runtime_path):
        return runtime_path
    try:
        os.makedirs(runtime_path, exist_ok=True)
        if not _has_content(runtime_path) and _has_content(_PACKAGED_UI_PATH):
            shutil.copytree(_PACKAGED_UI_PATH, runtime_path, dirs_exist_ok=True)
            return runtime_path
    except (OSError, shutil.Error) as exc:
        verbose_proxy_logger.warning("Failed to populate UI at %s: %s", runtime_path, exc)
    verbose_proxy_logger.warning("Falling back to packaged UI at %s", _PACKAGED_UI_PATH)
    return _PACKAGED_UI_PATH


def _with_server_root(content: str, root_path: str) -> str:
    return content.replace(_ASSET_PREFIX, root_path).replace(LITELLM_UI_CONFIG_PATH, f"{root_path}{UI_CONFIG_PATH}")


def _legacy_ui_root(path: str) -> str:
    try:
        html: Final = (SyncPath(path) / "index.html").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    roots: Final = {match[1] for match in _INDEX_ASSET_ROOT.finditer(html)}
    if len(roots) != 1 or _ASSET_PREFIX in roots:
        return ""
    root: Final = next(iter(roots))
    return "" if root.startswith("//") else root


def get_ui_root_path(scope: Mapping[str, object]) -> str:
    root_path: Final = scope.get("root_path")
    return root_path if isinstance(root_path, str) else ""


class _MountedUIFiles(StaticFiles):
    def __init__(self, mount_path: str, directory: str, *, html: bool = False, legacy_root: str = "") -> None:
        super().__init__(directory=directory, html=html)
        self.mount_path: Final = mount_path
        self.legacy_urls: Final = (
            re.compile(rf"(?<![\w./%-]){re.escape(legacy_root)}(?=/_next/|{re.escape(UI_CONFIG_PATH)})")
            if legacy_root
            else None
        )

    async def get_response(self, path: str, scope: Scope) -> Response:
        root: Final = get_ui_root_path(scope).removesuffix(self.mount_path).rstrip("/")
        if (not root.startswith("/") or root.startswith("//")) and self.legacy_urls is None:
            return await super().get_response(path, scope)
        headers: Final = Headers(scope=scope)
        conditional_headers: Final = (b"if-none-match", b"if-modified-since")
        response: Final = await super().get_response(
            path, {**scope, "headers": [(key, value) for key, value in headers.raw if key not in conditional_headers]}
        )
        if not isinstance(response, FileResponse):
            return response
        if not str(response.path).endswith(_REWRITABLE_ASSETS):
            if response.status_code == 200 and self.is_not_modified(response.headers, headers):
                return NotModifiedResponse(response.headers)
            return response
        encoded_root: Final = quote(root)
        mounted_etag: Final = hashlib.sha256(f"{response.headers['etag']}:{encoded_root}".encode()).hexdigest()
        mounted_headers: Final = Headers({**response.headers, "etag": f'"{mounted_etag}"'})
        if response.status_code == 200 and self.is_not_modified(mounted_headers, headers):
            return NotModifiedResponse(mounted_headers)
        rewritten: Final = await _rewrite_mounted_asset(
            response,
            encoded_root,
            scope=scope,
            legacy_urls=self.legacy_urls,
            mounted_headers=mounted_headers,
        )
        if rewritten is not None:
            return rewritten
        return FileResponse(
            response.path,
            status_code=response.status_code,
            headers=mounted_headers,
            media_type=response.media_type,
            stat_result=response.stat_result,
        )


def _slice_rewritten_asset(response: FileResponse, body: bytes, headers: Headers, scope: Scope) -> Response:
    request_headers: Final = Headers(scope=scope)
    http_range: Final = request_headers.get("range")
    if_range: Final = request_headers.get("if-range")
    method: Final[object] = scope.get("method")
    head: Final = method == "HEAD"
    if http_range is None or (if_range is not None and if_range not in (headers["etag"], headers["last-modified"])):
        return Response(b"" if head else body, status_code=response.status_code, headers=headers)

    size: Final = len(body)
    try:
        ranges: Final = response._parse_range_header(http_range, size)  # pyright: ignore[reportPrivateUsage]  # Match Starlette's file range parsing.
    except MalformedRangeHeader as exc:
        return PlainTextResponse(exc.content, status_code=400)
    except RangeNotSatisfiable:
        return PlainTextResponse(status_code=416, headers={"content-range": f"bytes */{size}"})

    if len(ranges) == 1:
        start, end = ranges[0]
        return Response(
            b"" if head else body[start:end],
            status_code=206,
            headers={**headers, "content-range": f"bytes {start}-{end - 1}/{size}", "content-length": str(end - start)},
        )

    boundary: Final = token_hex(13)
    length, part_header = response.generate_multipart(ranges, boundary, size, headers["content-type"])
    parts: Final = (
        b"" if head else b"".join(part_header(start, end) + body[start:end] + b"\r\n" for start, end in ranges)
    )
    return Response(
        b"" if head else parts + f"--{boundary}--".encode(),
        status_code=206,
        headers={
            **headers,
            "content-type": f"multipart/byteranges; boundary={boundary}",
            "content-length": str(length),
        },
    )


async def _rewrite_mounted_asset(
    response: FileResponse,
    root_path: str,
    *,
    scope: Scope,
    legacy_urls: re.Pattern[str] | None,
    mounted_headers: Headers,
) -> Response | None:
    try:
        content: Final = await Path(response.path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    rebased: Final = (
        legacy_urls.sub(
            lambda match: root_path or (_ASSET_PREFIX if content.startswith("/_next/", match.end()) else "/litellm"),
            content,
        )
        if legacy_urls is not None
        else content
    )
    rewritten: Final = _with_server_root(rebased, root_path) if root_path else rebased
    if rewritten == content:
        return None
    encoded: Final = rewritten.encode("utf-8")
    rewritten_headers: Final = Headers({**mounted_headers, "content-length": str(len(encoded))})
    return _slice_rewritten_asset(response, encoded, rewritten_headers, scope)


def restructure_ui_html_files(path: str) -> None:
    for root, _, files in os.walk(path):
        first_segment = os.path.relpath(root, path).split(os.sep, 1)[0]
        if first_segment in {"_next", "litellm-asset-prefix"}:
            continue
        for filename in files:
            if not filename.endswith(".html") or filename == "index.html":
                continue
            file_path = os.path.join(root, filename)
            target_dir = os.path.splitext(file_path)[0]
            os.makedirs(target_dir, exist_ok=True)
            try:
                os.replace(file_path, os.path.join(target_dir, "index.html"))
            except FileNotFoundError:
                continue


def mount_admin_ui(app: FastAPI) -> str:
    path: Final = _select_ui_path()
    try:
        if path != _PACKAGED_UI_PATH and not _valid_ui_directory(_PACKAGED_UI_PATH):
            verbose_proxy_logger.error("Packaged UI at %s is invalid or incomplete.", _PACKAGED_UI_PATH)
        if not _valid_ui_directory(path):
            verbose_proxy_logger.error("Selected UI path %s is invalid or incomplete.", path)
        assets: Final = os.path.join(path, "_next")
        legacy_root: Final = _legacy_ui_root(path)
        for mount, directory, name in (
            ("/_next", assets, "next_static"),
            (f"{_ASSET_PREFIX}/_next", assets, "next_static"),
            ("/ui", path, "ui"),
        ):
            app.mount(mount, _MountedUIFiles(mount, directory, html=name == "ui", legacy_root=legacy_root), name=name)
        if not _is_pre_restructured(path):
            if os.access(path, os.W_OK):
                restructure_ui_html_files(path)
            else:
                verbose_proxy_logger.warning("Cannot restructure UI at %s: path is not writable.", path)
    except Exception:
        verbose_proxy_logger.exception("Unable to prepare the Admin UI static export")
    return path

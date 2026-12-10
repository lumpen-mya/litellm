import hashlib
import os
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path as SyncPath
from secrets import token_hex
from tempfile import TemporaryDirectory
from typing import Final
from urllib.parse import quote

from anyio import Path
from cachetools import LRUCache
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.responses import FileResponse, MalformedRangeHeader, PlainTextResponse, RangeNotSatisfiable, Response
from starlette.routing import Match, Mount
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.proxy.middleware.security_headers_middleware import SecurityHeadersMiddleware
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import LITELLM_UI_CONFIG_PATH, UI_CONFIG_PATH

_PACKAGED_UI_PATH: Final = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_experimental", "out")
_ASSET_PREFIX: Final = "/litellm-asset-prefix"
_CONTROL_PLANE_UI_MARKER: Final = "litellm-control-plane-ui.txt"
_REWRITABLE_ASSETS: Final = (".html", ".js", ".mjs", ".css", ".json", ".map", ".txt", ".svg", ".webmanifest")
_PROXY_BINARY_ASSETS: Final = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".eot")
_MAX_REWRITTEN_BYTES: Final = 32 * 1024 * 1024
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
    def __init__(
        self,
        mount_path: str,
        directory: str,
        *,
        html: bool = False,
        legacy_root: str = "",
    ) -> None:
        super().__init__(directory=directory, html=html)
        self.mount_path: Final = mount_path
        self.rewritten_assets: Final[LRUCache[tuple[str, int, int, str], bytes | None]] = LRUCache(
            maxsize=_MAX_REWRITTEN_BYTES, getsizeof=_cached_asset_size
        )
        self.legacy_urls: Final = (
            re.compile(rf"(?<![\w./%-]){re.escape(legacy_root)}(?=/_next/|{re.escape(UI_CONFIG_PATH)})")
            if legacy_root
            else None
        )

    async def get_response(self, path: str, scope: Scope) -> Response:
        root: Final = get_ui_root_path(scope).removesuffix(self.mount_path).rstrip("/")
        if (not root.startswith("/") or root.startswith("//")) and self.legacy_urls is None:
            return _preserve_file_status(await super().get_response(path, scope))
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
            return _preserve_file_status(response)
        encoded_root: Final = quote(root)
        mounted_etag: Final = hashlib.sha256(f"{response.headers['etag']}:{encoded_root}".encode()).hexdigest()
        mounted_headers: Final = Headers({**response.headers, "etag": f'"{mounted_etag}"'})
        if response.status_code == 200 and self.is_not_modified(mounted_headers, headers):
            return NotModifiedResponse(mounted_headers)
        rewritten: Final = await self._rewritten_body(response, encoded_root)
        if rewritten is not None:
            rewritten_headers: Final = Headers({**mounted_headers, "content-length": str(len(rewritten))})
            if response.status_code != 200:
                return Response(
                    b"" if scope.get("method") == "HEAD" else rewritten,
                    status_code=response.status_code,
                    headers=rewritten_headers,
                )
            return _slice_rewritten_asset(response, rewritten, rewritten_headers, scope)
        return _preserve_file_status(
            FileResponse(
                response.path,
                status_code=response.status_code,
                headers=mounted_headers,
                media_type=response.media_type,
                stat_result=response.stat_result,
            )
        )

    async def _rewritten_body(self, response: FileResponse, root: str) -> bytes | None:
        path: Final = os.fspath(response.path)
        stat: Final = response.stat_result
        if stat is None:
            return await _rewrite_mounted_asset(path, root, self.legacy_urls)
        key: Final = (path, stat.st_mtime_ns, stat.st_size, root)
        try:
            return self.rewritten_assets[key]
        except KeyError:
            body: Final = await _rewrite_mounted_asset(path, root, self.legacy_urls)
            if _cached_asset_size(body) <= _MAX_REWRITTEN_BYTES:
                self.rewritten_assets[key] = body
            return body


class _ControlPlaneUiMount(Mount):
    def __init__(self, path: str, files: _MountedUIFiles, name: str, api_matches: Callable[[Scope], bool]) -> None:
        super().__init__(path, SecurityHeadersMiddleware(files), name=name)
        self.api_matches: Final = api_matches

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child_scope = super().matches(scope)
        if match is Match.FULL and self.api_matches(scope):
            return Match.NONE, {}
        return match, child_scope


class _NonSuccessFileResponse(FileResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers: Final = [(key, value) for key, value in Headers(scope=scope).raw if key != b"range"]
        await super().__call__({**scope, "headers": headers}, receive, send)


def _preserve_file_status(response: Response) -> Response:
    if not isinstance(response, FileResponse) or response.status_code == 200:
        return response
    return _NonSuccessFileResponse(
        response.path, status_code=response.status_code, headers=response.headers, stat_result=response.stat_result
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


def _cached_asset_size(body: bytes | None) -> int:
    return 1024 + (len(body) if body is not None else 0)


async def _rewrite_mounted_asset(path: str, root_path: str, legacy_urls: re.Pattern[str] | None) -> bytes | None:
    try:
        content: Final = await Path(path).read_text(encoding="utf-8")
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
    return rewritten.encode("utf-8") if rewritten != content else None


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


def _prepare_proxy_export(path: str, root: str) -> TemporaryDirectory[str]:
    export: Final = TemporaryDirectory(prefix="litellm-ui-")
    try:
        shutil.copytree(path, export.name, dirs_exist_ok=True)
        for directory, _, files in os.walk(export.name):
            for filename in files:
                if filename.endswith(_PROXY_BINARY_ASSETS):
                    continue
                asset = SyncPath(directory) / filename
                try:
                    content = asset.read_text(encoding="utf-8")
                    asset.write_text(_with_server_root(content, root), encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
    except BaseException:
        export.cleanup()
        raise
    return export


def mount_admin_ui(app: FastAPI) -> str:
    path: Final = _select_ui_path()
    root: Final = app.root_path
    if root and root != "/" and os.access(path, os.W_OK):
        try:
            export: Final = _prepare_proxy_export(path, root)
        except OSError:
            verbose_proxy_logger.exception("Unable to prepare the ordinary proxy UI export")
        else:
            app.state.proxy_ui_export = export
            _mount_ui_at_path(app, export.name)
            return path
    _mount_ui_at_path(app, path)
    return path


def mount_control_plane_ui(app: FastAPI, api_matches: Callable[[Scope], bool]) -> bool:
    path: Final = _select_ui_path()
    if not os.path.isfile(os.path.join(path, _CONTROL_PLANE_UI_MARKER)) or not _valid_ui_directory(path):
        return False
    return _mount_ui_at_path(app, path, api_matches=api_matches)


def _mount_ui_at_path(app: FastAPI, path: str, *, api_matches: Callable[[Scope], bool] | None = None) -> bool:
    try:
        if path != _PACKAGED_UI_PATH and not _valid_ui_directory(_PACKAGED_UI_PATH):
            verbose_proxy_logger.error("Packaged UI at %s is invalid or incomplete.", _PACKAGED_UI_PATH)
        if not _valid_ui_directory(path):
            verbose_proxy_logger.error("Selected UI path %s is invalid or incomplete.", path)
        assets: Final = os.path.join(path, "_next")
        legacy_root: Final = _legacy_ui_root(path) if api_matches is not None else ""
        for mount, directory, name in (
            ("/_next", assets, "next_static"),
            (f"{_ASSET_PREFIX}/_next", assets, "next_static"),
            ("/ui", path, "ui"),
        ):
            if api_matches is None:
                app.mount(mount, StaticFiles(directory=directory, html=name == "ui"), name=name)
            else:
                files = _MountedUIFiles(mount, directory, html=name == "ui", legacy_root=legacy_root)
                app.router.routes.append(_ControlPlaneUiMount(mount, files, name, api_matches))
        if not _is_pre_restructured(path):
            if os.access(path, os.W_OK):
                restructure_ui_html_files(path)
            else:
                verbose_proxy_logger.warning("Cannot restructure UI at %s: path is not writable.", path)
    except Exception:
        verbose_proxy_logger.exception("Unable to prepare the Admin UI static export")
        return False
    return True

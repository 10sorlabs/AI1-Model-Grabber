from __future__ import annotations

import asyncio
import configparser
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, SecretStr, field_validator

from launcher import remote


SOURCE_ROOT = Path(
    os.getenv("LAUNCHER_SOURCE_ROOT", Path(__file__).resolve().parents[1])
).resolve()
STATIC_DIR = SOURCE_ROOT / "launcher" / "static"
CATALOG_PATH = Path(
    os.getenv("WORKFLOW_CATALOG", SOURCE_ROOT / "catalog" / "workflows.json")
).resolve()
COMFYUI_DIR = Path(
    os.getenv("COMFYUI_DIR", "/workspace/runpod-slim/ComfyUI")
).resolve()
CUSTOM_NODES_DIR = COMFYUI_DIR / "custom_nodes"
VIGGLE_REMAKE_NODE_NAME = "ComfyUI-Viggle-Remake"
VIGGLE_REMAKE_REPO = "https://huggingface.co/Viggle/Viggle-Remake"
VIGGLE_REMAKE_HF_REPO_ID = "Viggle/Viggle-Remake"
VIGGLE_REMAKE_INCLUDE = "comfyui/ComfyUI-Viggle-Remake/*"
VIGGLE_REMAKE_SOURCE_DIR = PurePosixPath("comfyui/ComfyUI-Viggle-Remake")
COMFYUI_VENV = COMFYUI_DIR / ".venv-cu128"
COMFYUI_LOCAL_URL = os.getenv("COMFYUI_LOCAL_URL", "http://127.0.0.1:8188").rstrip("/")
# A one-way latch. Initial readiness is different from an intentional later reboot:
# RunPod and the bootstrap page must not expose the real launcher before ComfyUI has
# answered once, but a normal Manager restart must not make the whole container look
# unhealthy again. The process is single-worker, and duplicate opening probes are safe.
_INITIAL_COMFYUI_READY = False
# One spelling, used both to pin `origin` and to ask what master is. Two literals could
# drift, and a drifted pair compares this pod against a different repository's master -
# which either skips an update that was needed or never skips at all, silently.
COMFYUI_UPSTREAM = "https://github.com/Comfy-Org/ComfyUI.git"
DEFAULT_HF_TOKEN_FILE = Path("/opt/10sorlabs/secrets/hf_token")
DEFAULT_CIVITAI_TOKEN_FILE = Path("/opt/10sorlabs/secrets/civitai_token")

# Workflow-card estimates use measured transfer baselines, not marketing best cases.
# 57 MB/s is the supplied average for a standard Krea 2 download. RapidCache has
# repeatedly measured 800-2000 MB/s recently and 300-950 MB/s across the older pod
# sample, so 600 MB/s is deliberately conservative while still representative.
DEFAULT_DOWNLOAD_BYTES_PER_SECOND = 57_000_000
RAPIDCACHE_DOWNLOAD_BYTES_PER_SECOND = 600_000_000

SAGEATTENTION_PROFILE = "sageattention-cu128-hopper-blackwell"
SAGEATTENTION_VERSION = "2.2.0"
SAGEATTENTION_ARCHITECTURES = "9.0;10.0;12.0"

MINIMAX_H3_CU130_PROFILE = "minimax-h3-cu130"
MINIMAX_H3_MANAGER_SECURITY_LEVEL = "weak"
MINIMAX_H3_CU130_PACKAGES = (
    "torch==2.10.0+cu130",
    "torchvision==0.25.0+cu130",
    "torchaudio==2.10.0+cu130",
)
MINIMAX_H3_NGX_UBUNTU_REVISION = "0ubuntu0.24.04.1"
MINIMAX_H3_NGX_INSTALL_DIR = Path("/usr/local/lib")
MINIMAX_H3_NGX_TEMP_ROOT = Path("/tmp")
PYTORCH_CU130_INDEX = "https://download.pytorch.org/whl/cu130"
CUDA_13_MINIMUM_DRIVER_MAJOR = 580

# Resolved once; a file may only use the parallel downloader when this is present.
ARIA2C_PATH = shutil.which("aria2c")
# Cleared for the rest of the process the first time an aria2c build refuses
# --checksum, so an unexpected option can never break more than one download.
ARIA2C_SUPPORTS_CHECKSUM = True
if ARIA2C_PATH is None:
    print(
        "10sorLabs launcher: aria2c is not installed; "
        "every file will download on a single connection.",
        flush=True,
    )

# Hosts each credential may be sent to. The catalog can come from a remote API, so a
# token is never applied on the strength of the file spec's `auth` field alone.
AUTH_HOSTS = {
    "huggingface": ("huggingface.co",),
    "civitai": ("civitai.com",),
    "github": ("github.com", "objects.githubusercontent.com"),
}

# Current built-in model locations from ComfyUI's folder_paths.py, plus the two
# legacy physical directories that ComfyUI still searches for compatible files.
DEFAULT_MODEL_FOLDERS = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "text_encoders",
    "clip",
    "clip_vision",
    "loras",
    "vae",
    "vae_approx",
    "controlnet",
    "upscale_models",
    "latent_upscale_models",
    "embeddings",
    "style_models",
    "model_patches",
    "audio_encoders",
    "background_removal",
    "frame_interpolation",
    "geometry_estimation",
    "optical_flow",
    "detection",
    "classifiers",
    "photomaker",
    "gligen",
    "hypernetworks",
    "diffusers",
    "configs",
    "datasets",
)


class InstallCancelled(Exception):
    pass


@dataclass
class JobState:
    status: str = "idle"
    workflow_id: str | None = None
    title: str | None = None
    stage: str = "idle"
    message: str = "Choose a workflow to begin."
    current_file: str | None = None
    file_index: int = 0
    file_count: int = 0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    file_downloaded_bytes: int = 0
    file_total_bytes: int = 0
    bytes_per_second: float = 0
    percent: float = 0
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    comfy_url: str = ""
    restart_required: bool = False
    comfy_restarted: bool = False
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        result = asdict(self)
        result["percent"] = round(max(0, min(100, self.percent)), 1)
        result["bytes_per_second"] = round(max(0, self.bytes_per_second), 1)
        return result


class CustomModelRequest(BaseModel):
    url: str
    location: str


class CustomNodeRequest(BaseModel):
    url: str


class AccountLoginRequest(BaseModel):
    """Both fields default and coerce so no validation error can echo the password.

    Without the defaults, pydantic reports a missing field with the whole parent dict
    as `input`, so POSTing {"password": "..."} alone returns the password verbatim in
    the 422 body. Without the before-validator, a wrong-typed password is echoed the
    same way. With both, no field-level 422 is reachable.

    A body that is not an object at all (e.g. POST '"hunter2"') still produces a 422
    echoing the raw body. Left as-is deliberately: only a caller sending the password
    as the whole body can trigger it, the response goes only to that caller, and there
    is no CORS policy that would let a browser read it cross-origin. Closing it would
    mean hand-parsing JSON on the auth route or degrading 422s everywhere else.
    """

    email: str = ""
    password: SecretStr = SecretStr("")

    @field_validator("email", "password", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> str:
        # From HTTP this is always raw JSON, but a SecretStr built in Python would
        # otherwise stringify to '**********' - the same trap the route unwrap avoids.
        if isinstance(value, SecretStr):
            return value.get_secret_value()
        return "" if value is None else str(value)


@dataclass
class CustomModelState:
    id: str
    url: str = field(repr=False)
    source_host: str = ""
    location: str = ""
    filename: str = "Resolving filename..."
    status: str = "queued"
    message: str = "Waiting in download queue."
    downloaded_bytes: int = 0
    total_bytes: int = 0
    bytes_per_second: float = 0
    percent: float = 0
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_host": self.source_host,
            "location": self.location,
            "filename": self.filename,
            "status": self.status,
            "message": self.message,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "bytes_per_second": round(max(0, self.bytes_per_second), 1),
            "percent": round(max(0, min(100, self.percent)), 1),
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }


@dataclass
class CustomNodeState:
    id: str
    url: str = field(repr=False)
    source_host: str = "github.com"
    name: str = "Resolving repository..."
    status: str = "queued"
    message: str = "Waiting in install queue."
    percent: float = 0
    error: str | None = None
    restart_required: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_host": self.source_host,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "percent": round(max(0, min(100, self.percent)), 1),
            "error": self.error,
            "restart_required": self.restart_required,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def validate_custom_model_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url or len(url) > 8192:
        raise RuntimeError("Enter a valid model download URL.")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise RuntimeError("Model links must use http:// or https://.")
    return url


def validate_model_location(raw_location: str) -> tuple[str, Path]:
    location = raw_location.strip().replace("\\", "/").strip("/")
    if not location or len(location) > 180:
        raise RuntimeError("Choose a valid model location.")

    relative = PurePosixPath(location)
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise RuntimeError("The custom model location is not safe.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]*", part) for part in relative.parts):
        raise RuntimeError(
            "Folder names may contain letters, numbers, spaces, dots, dashes and underscores."
        )

    models_dir = (COMFYUI_DIR / "models").resolve()
    destination = (models_dir / Path(*relative.parts)).resolve()
    if not destination.is_relative_to(models_dir):
        raise RuntimeError("The model location must stay inside ComfyUI/models.")
    return relative.as_posix(), destination


_UNRESOLVED: Any = object()
_scratch_dir: Any = _UNRESOLVED


def _exists_or_denied(path: Path) -> bool:
    """exists(), except that a path we may not stat answers False instead of raising.

    EACCES is not in pathlib's ignore list, so Path.exists() propagates PermissionError
    rather than returning False. Both callers below are walking up to the nearest ancestor
    they can judge, and a directory we cannot stat is one we cannot judge - so for that
    walk the honest answer is "keep walking".

    Found by CI on its first run against this branch: the runner is not root, /root is
    0700, and the walk over /root/.10sorlabs-scratch took the whole resolve down. Every
    local run passed because it ran as root.
    """
    try:
        return path.exists()
    except OSError:
        return False


def _resolve_scratch_dir() -> Path | None:
    """Inspect only - this never creates anything. See scratch_dir()."""
    anchor = COMFYUI_DIR
    while not _exists_or_denied(anchor) and anchor != anchor.parent:
        anchor = anchor.parent
    try:
        models_device = anchor.stat().st_dev
    except OSError:
        return None

    candidates: list[Path] = []
    override = os.getenv("LCT_SCRATCH_DIR", "").strip()
    if override:
        candidates.append(Path(override))
    candidates.append(Path("/root/.10sorlabs-scratch"))
    candidates.append(Path(tempfile.gettempdir()) / "10sorlabs-scratch")

    for candidate in candidates:
        # The candidate itself usually does not exist yet, so judge its nearest existing
        # ancestor: that is the filesystem it would be created on.
        probe = candidate
        while not _exists_or_denied(probe) and probe != probe.parent:
            probe = probe.parent
        try:
            if probe.stat().st_dev == models_device:
                continue
            if not os.access(probe, os.W_OK):
                continue
        except OSError:
            continue
        return candidate
    return None


def scratch_dir() -> Path | None:
    """A directory on a different device from the models tree, or None. Cached.

    Downloading straight into COMFYUI_DIR caps at ~25 MB/s on a pod whose /workspace is
    MooseFS over FUSE, against 460 MB/s to container disk - same URL, same binary, same
    pod, measured. Connection count makes no difference there: 24 MB/s on one connection
    against 26 MB/s on sixteen. So this is a property of the destination, not of how
    aria2c writes, and which property of the FUSE write path is responsible is not
    established. Nothing here should be written as though it were.

    A different device is the whole test. On a pod with no network volume the models tree
    is already local, and staging would buy a second copy of every byte for nothing.

    Resolved on first use rather than at import, and it creates nothing: importing this
    module must not touch the filesystem.
    """
    global _scratch_dir
    if _scratch_dir is _UNRESOLVED:
        _scratch_dir = _resolve_scratch_dir()
    return _scratch_dir


def scratch_partial_for(destination: Path, expected_size: int) -> Path | None:
    """Where to download this file, or None to write beside its destination.

    Container disk on a stock RunPod template is small, and a 20 GB model must still
    install on a pod that cannot stage it. This is a speed optimisation and must never be
    the difference between a download working and failing.

    The name is derived from the destination rather than random, so a resumed download
    finds the same .part and aria2c's --continue still means something.
    """
    root = scratch_dir()
    if root is None or expected_size <= 0:
        return None
    try:
        # First actual use, deliberately not at import.
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
    except OSError:
        return None
    margin = max(2 * 1024**3, expected_size // 10)
    if free < expected_size + margin:
        return None
    stem = hashlib.sha256(str(destination).encode("utf-8")).hexdigest()[:16]
    return root / f"{stem}-{destination.name}.part"


def sweep_scratch(max_age_seconds: float = 24 * 60 * 60) -> int:
    """Clear litter left by an install that was killed rather than cancelled.

    Container disk survives a pod restart within a session, so a SIGKILL, an OOM or a pod
    stop leaves a staged .part that nothing else removes - cancel deliberately keeps them,
    because the panel promises "Partial downloads can resume later".

    The age bound is what keeps that promise: nothing is in flight at boot, but a launcher
    that crashed and came back a minute ago may still have a resumable 20 GB file on disk.

    Also clears *.placing and .10sorlabs-probe-* from the models tree. That sidecar has
    to live beside its destination for the rename to be atomic, and copy_into_place's
    finally covers an exception but not a kill, so a dead one would sit where ComfyUI
    scans; the probe file is the same story with a smaller footprint.
    """
    removed = 0
    now = time.time()

    def clear(path: Path) -> None:
        nonlocal removed
        try:
            if now - path.stat().st_mtime < max_age_seconds:
                return
            path.unlink()
            removed += 1
        except OSError:
            return

    root = scratch_dir()
    if root is not None and root.is_dir():
        for pattern in ("*.part", "*.part.aria2"):
            for path in root.glob(pattern):
                clear(path)

    models_dir = COMFYUI_DIR / "models"
    if models_dir.is_dir():
        for pattern in ("*.placing", ".10sorlabs-probe-*"):
            for path in models_dir.rglob(pattern):
                clear(path)

    if removed:
        print(
            f"10sorLabs launcher: cleared {removed} stale staging file(s).",
            flush=True,
        )
    return removed


def available_model_locations() -> list[str]:
    locations = list(DEFAULT_MODEL_FOLDERS)
    models_dir = COMFYUI_DIR / "models"
    if models_dir.is_dir():
        for root, directories, _files in os.walk(models_dir, followlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".")]
            root_path = Path(root)
            for name in directories:
                path = root_path / name
                try:
                    relative = path.relative_to(models_dir).as_posix()
                    validate_model_location(relative)
                except (ValueError, RuntimeError):
                    continue
                if relative not in locations:
                    locations.append(relative)
    return locations


def safe_download_filename(raw_name: str) -> str:
    name = unquote(raw_name).replace("\\", "/").rsplit("/", 1)[-1].strip()
    name = name.strip('"\'')
    if not name or name in {".", ".."} or "\x00" in name:
        return "model-download"
    if len(name) > 240:
        suffix = Path(name).suffix[:20]
        name = f"{Path(name).stem[: 240 - len(suffix)]}{suffix}"
    return name


def filename_from_url(url: str) -> str:
    parts = urlsplit(url)
    candidate = Path(parts.path).name
    if not candidate:
        candidate = f"model-{uuid4().hex[:8]}"
    return safe_download_filename(candidate)


def filename_from_response(response: httpx.Response, fallback: str) -> str:
    disposition = response.headers.get("content-disposition", "")
    extended = re.search(r"filename\*\s*=\s*UTF-8''([^;]+)", disposition, re.IGNORECASE)
    regular = re.search(r'filename\s*=\s*"?([^";]+)', disposition, re.IGNORECASE)
    if extended:
        return safe_download_filename(extended.group(1))
    if regular:
        return safe_download_filename(regular.group(1))

    redirected = filename_from_url(str(response.url))
    generic = {"download", "models", "resolve", "main", "model-download"}
    if redirected.lower() not in generic:
        return redirected
    return safe_download_filename(fallback)


def custom_download_request(url: str) -> tuple[str, dict[str, str]]:
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    headers = {"User-Agent": "10sorLabs-Model-Grabber/1.1"}

    if hostname == "huggingface.co" or hostname.endswith(".huggingface.co"):
        token = huggingface_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    elif hostname == "civitai.com" or hostname.endswith(".civitai.com"):
        token = civitai_token()
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if token and "token" not in query:
            query["token"] = token
            url = urlunsplit(
                (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
            )

    return url, headers


def response_sha256(response: httpx.Response) -> str:
    for header in ("x-linked-etag", "x-checksum-sha256", "x-amz-checksum-sha256"):
        value = response.headers.get(header, "").strip().strip('"')
        if re.fullmatch(r"[a-fA-F0-9]{64}", value):
            return value.lower()
    return ""


def validate_custom_node_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url or len(url) > 2048:
        raise RuntimeError("Enter a valid GitHub repository link.")
    parts = urlsplit(url)
    path_parts = [part for part in parts.path.split("/") if part]
    if (
        parts.scheme != "https"
        or (parts.hostname or "").lower() != "github.com"
        or len(path_parts) != 2
    ):
        raise RuntimeError("Custom nodes must use a GitHub repository link.")
    owner, repository = path_parts
    repository = repository.removesuffix(".git")
    safe_part = r"[A-Za-z0-9][A-Za-z0-9._-]*"
    if not re.fullmatch(safe_part, owner) or not re.fullmatch(safe_part, repository):
        raise RuntimeError("The GitHub repository link is not valid.")
    return f"https://github.com/{owner}/{repository}.git"


def custom_node_name(url: str) -> str:
    name = Path(urlsplit(url).path.rstrip("/")).name.removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise RuntimeError("The custom node repository name is not safe.")
    return name


def normalized_git_remote(url: str) -> str:
    normalized = url.strip().rstrip("/").removesuffix(".git")
    if normalized.startswith("https://github.com/"):
        return normalized.lower()
    return normalized


def _validate_catalog(data: dict[str, Any]) -> None:
    workflows = data.get("workflows")
    if not isinstance(workflows, list):
        raise RuntimeError("Workflow catalog must contain a 'workflows' list.")

    seen: set[str] = set()
    for workflow in workflows:
        if not isinstance(workflow, dict):
            raise RuntimeError(f"Workflow entry is not an object: {workflow!r}")
        workflow_id = workflow.get("id")
        if not isinstance(workflow_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", workflow_id):
            raise RuntimeError(f"Invalid workflow id: {workflow_id!r}")
        if workflow_id in seen:
            raise RuntimeError(f"Duplicate workflow id: {workflow_id}")
        seen.add(workflow_id)

        profile = workflow.get("runtime_profile")
        if profile not in {
            None,
            "",
            SAGEATTENTION_PROFILE,
            MINIMAX_H3_CU130_PROFILE,
        }:
            raise RuntimeError(f"Unsupported runtime profile: {profile}")

        manager_security = workflow.get("manager_security_level")
        if manager_security not in {None, "", MINIMAX_H3_MANAGER_SECURITY_LEVEL}:
            raise RuntimeError(
                f"Unsupported ComfyUI-Manager security level: {manager_security}"
            )
        if manager_security and workflow_id != "minimax-h3-v2":
            raise RuntimeError(
                "ComfyUI-Manager security changes are restricted to MiniMax H3 V2."
            )

        files = workflow.get("files", [])
        if not isinstance(files, list):
            raise RuntimeError(f"Workflow {workflow_id} files must be a list.")
        for file_spec in files:
            if not isinstance(file_spec, dict):
                raise RuntimeError(f"Workflow {workflow_id} has an invalid file entry.")
            source_url = str(file_spec.get("url", "")).strip()
            query_names = {
                name.lower()
                for name, _value in parse_qsl(
                    urlsplit(source_url).query, keep_blank_values=True
                )
            }
            if query_names.intersection({"token", "access_token", "api_key"}):
                raise RuntimeError(
                    f"Workflow {workflow_id} contains a permanent credential in a download URL."
                )

        links = workflow.get("model_links", [])
        if not isinstance(links, list):
            raise RuntimeError(f"Workflow {workflow_id} model_links must be a list.")
        for link in links:
            if not isinstance(link, dict):
                raise RuntimeError(f"Workflow {workflow_id} has an invalid model link.")
            source = str(link.get("source", ""))
            destination = str(link.get("destination", ""))
            source_path = PurePosixPath(source)
            destination_path = PurePosixPath(destination)
            if (
                not source
                or source_path.is_absolute()
                or ".." in source_path.parts
                or "\\" in source
                or source_path.parts[0] != "models"
            ):
                raise RuntimeError(f"Workflow {workflow_id} has an unsafe model link source.")
            if (
                not destination
                or destination_path.is_absolute()
                or ".." in destination_path.parts
                or "\\" in destination
                or destination_path.parts[0] != "custom_nodes"
            ):
                raise RuntimeError(
                    f"Workflow {workflow_id} has an unsafe model link destination."
                )
            if source_path.name != destination_path.name:
                raise RuntimeError(f"Workflow {workflow_id} has a renaming model link.")


def load_catalog(fresh: bool = False) -> dict[str, Any]:
    # The API decides which URLs this pod receives; the bundled file is the fallback.
    data = remote.fetch_catalog(fresh=fresh)
    if data is not None:
        try:
            _validate_catalog(data)
        except RuntimeError as exc:
            # A malformed server response means standard speed, not a broken pod.
            print(
                f"10sorLabs launcher: remote catalog rejected ({exc}); "
                f"using the bundled catalog.",
                flush=True,
            )
            data = None

    if data is None:
        try:
            data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RuntimeError(f"Workflow catalog not found: {CATALOG_PATH}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Workflow catalog is invalid JSON: {exc}") from exc
        # A broken image should fail loudly, so the bundled file still raises.
        _validate_catalog(data)

    return data


def public_catalog() -> dict[str, Any]:
    catalog = load_catalog()
    # Strictly an allowlist: url, destination, sha256, size_bytes, auth and parallel
    # are install-time details and must never reach the browser.
    allowed = {
        "id",
        "title",
        "description",
        "badge",
        "accent",
        "thumbnail",
        "estimated_size",
        "disabled",
    }
    def public_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
        result = {key: value for key, value in workflow.items() if key in allowed}
        total_bytes = sum(
            max(0, int(file_spec.get("size_bytes") or 0))
            for file_spec in workflow.get("files", [])
            if isinstance(file_spec, dict)
        )
        if total_bytes:
            minute = 60
            result["download_estimates"] = {
                "total_gb": round(total_bytes / 1_000_000_000, 1),
                "default_minutes": max(
                    1,
                    (total_bytes + DEFAULT_DOWNLOAD_BYTES_PER_SECOND * minute - 1)
                    // (DEFAULT_DOWNLOAD_BYTES_PER_SECOND * minute),
                ),
                "rapidcache_minutes": max(
                    1,
                    (total_bytes + RAPIDCACHE_DOWNLOAD_BYTES_PER_SECOND * minute - 1)
                    // (RAPIDCACHE_DOWNLOAD_BYTES_PER_SECOND * minute),
                ),
            }
        return result

    return {
        "version": catalog.get("version", 1),
        "workflows": [public_workflow(workflow) for workflow in catalog["workflows"]],
    }


def comfy_public_url() -> str:
    explicit = os.getenv("COMFYUI_PUBLIC_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
    if pod_id:
        return f"https://{pod_id}-8188.proxy.runpod.net"
    return ""


def safe_destination(relative_path: str) -> Path:
    if not relative_path or Path(relative_path).is_absolute():
        raise RuntimeError("A download destination must be relative to the ComfyUI directory.")
    destination = (COMFYUI_DIR / relative_path).resolve()
    if not destination.is_relative_to(COMFYUI_DIR):
        raise RuntimeError(f"Unsafe download destination: {relative_path}")
    return destination


def huggingface_token() -> str:
    token = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    if token:
        return token

    token_file = Path(
        os.getenv("HF_TOKEN_FILE", str(DEFAULT_HF_TOKEN_FILE))
    ).expanduser()
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return ""


def civitai_token() -> str:
    token = (
        os.getenv("CIVITAI_TOKEN", "").strip()
        or os.getenv("CIVITAI_API_TOKEN", "").strip()
    )
    if token:
        return token

    token_file = Path(
        os.getenv("CIVITAI_TOKEN_FILE", str(DEFAULT_CIVITAI_TOKEN_FILE))
    ).expanduser()
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return ""


def host_matches(hostname: str, allowed: tuple[str, ...]) -> bool:
    return any(hostname == host or hostname.endswith(f".{host}") for host in allowed)


def should_verify_digest(file_spec: dict[str, Any], expected_size: int) -> bool:
    """Whether this file's sha256 must be checked, over and above its length.

    The RapidCache server mirrors some objects into a bucket it controls, hashes them on
    the way in, and presigns the URL; for those it sends verify: false and we take its
    word. Re-reading gigabytes back off MooseFS to confirm a digest it generated buys
    nothing and costs minutes. Anywhere else the digest stands: it is there to catch a
    mirror we do not control changing under us.

    Only the literal False turns it off. Absent, null, or a string "false" out of a
    hand-edited catalog all mean verify - the same `is` idiom as `parallel`, for the same
    reason. An older server sends no field and we verify; an older launcher ignores the
    field and verifies. Both directions fail toward verifying.

    Note this is deliberately not inferred from `parallel`, even though the two currently
    coincide: every mirrored entry gets both, and nothing else gets either. They mean
    different things - `parallel` is "supports range requests", this is "we published it"
    - and collapsing them would break quietly the first time a third-party host supports
    ranges.

    The length check and the digest are alternatives, and at least one of them always
    runs. A spec that turns the digest off without a size_bytes to check against would
    leave no integrity gate at all, so that combination keeps the digest. Do not delete
    the size check in _verify_and_place on the assumption the digest covers it: when this
    returns False, that check is the only gate there is.
    """
    if file_spec.get("verify") is False and expected_size > 0:
        return False
    return True


def tokenized_request(file_spec: dict[str, Any]) -> tuple[str, dict[str, str]]:
    url = str(file_spec.get("url", "")).strip()
    if not url.startswith(("https://", "http://")):
        raise RuntimeError(f"Invalid URL for {file_spec.get('name', 'download')}")

    auth = file_spec.get("auth", "none")
    headers = {"User-Agent": "10sorLabs-Model-Grabber/1.1"}

    # Bind every credential to its own hosts. Without this a catalog served by the API
    # could name auth "huggingface" on an attacker's URL and be handed the pod's token.
    if auth in AUTH_HOSTS:
        hostname = (urlsplit(url).hostname or "").lower()
        if not host_matches(hostname, AUTH_HOSTS[auth]):
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')}: {auth} credential refused "
                f"for host {hostname or 'unknown'}."
            )

    if auth == "huggingface":
        token = huggingface_token()
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires Hugging Face access."
            )
        headers["Authorization"] = f"Bearer {token}"
    elif auth == "civitai":
        token = civitai_token()
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires CIVITAI_TOKEN."
            )
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        query["token"] = token
        url = urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
        )
    elif auth == "github":
        token = os.getenv("GITHUB_TOKEN")
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires GITHUB_TOKEN."
            )
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/octet-stream"
    elif auth not in {"none", None, ""}:
        raise RuntimeError(f"Unknown authentication type: {auth}")

    return url, headers


def shared_destinations(catalog: dict[str, Any]) -> dict[str, list[str]]:
    """sha256 -> every destination in the catalog that claims it.

    One file can legitimately be listed under two paths: ComfyUI looks for the Qwen
    text encoder in both models/text_encoders and models/clip, so both entries are
    correct and neither can be removed. Installing both workflows would otherwise pull
    the same 8.66 GB twice. The duplicates are across workflows, so this has to be
    built from the whole catalog rather than from one workflow's file list.
    """
    grouped: dict[str, list[str]] = {}
    for workflow in catalog.get("workflows", []):
        if not isinstance(workflow, dict):
            continue
        for file_spec in workflow.get("files", []) or []:
            if not isinstance(file_spec, dict):
                continue
            # Normalised on insert and on lookup: one uppercase entry would disable
            # this silently, and the file would just download twice with no error.
            sha256 = str(file_spec.get("sha256", "")).lower().strip()
            destination = str(file_spec.get("destination", "")).strip()
            if not sha256 or not destination:
                continue
            paths = grouped.setdefault(sha256, [])
            if destination not in paths:
                paths.append(destination)
    return {sha: paths for sha, paths in grouped.items() if len(paths) > 1}


def link_or_copy(source: Path, target: Path) -> bool:
    """Hard link source to target, falling back to a copy. False if neither worked.

    A hard link costs no disk and both paths live under the same ComfyUI models tree,
    so they are on one filesystem. copy2 covers a filesystem that does not support
    links, and returning False rather than raising keeps this a pure optimisation.
    """
    try:
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)
            return True
        except OSError:
            shutil.copy2(source, target)
            return True
    except Exception:
        # Anything at all - out of disk part way through an 8 GB copy included.
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return False


_PROBE_LENGTH = 1024 * 1024
_block_accounting: dict[str, bool] = {}
_block_accounting_logged: set[str] = set()


def _probe_block_accounting(directory: Path) -> bool | None:
    """Does this filesystem count allocated blocks, or derive them from length?

    Writes a 1 MiB sparse file with 512 bytes at the far end and asks how much of it is
    allocated. A filesystem that does real accounting answers with one block; one that
    computes the field from the file's length answers with the whole extent.

    True when the count is real, False when it is derived, None when it could not be
    established at all - an unwritable or full directory. None is not False: it is not
    cached, so a transient failure is retried on the next file.
    """
    try:
        handle, name = tempfile.mkstemp(dir=directory, prefix=".10sorlabs-probe-")
    except OSError:
        return None
    probe = Path(name)
    try:
        os.ftruncate(handle, _PROBE_LENGTH)
        # lseek + write rather than pwrite, which does not exist on Windows.
        os.lseek(handle, _PROBE_LENGTH - 512, os.SEEK_SET)
        os.write(handle, b"\0" * 512)
        # Without this the answer can come from the page cache before the filesystem has
        # had to commit to one, which is the whole question being asked.
        os.fsync(handle)
        stat = os.fstat(handle)
    except OSError:
        return None
    finally:
        os.close(handle)
        probe.unlink(missing_ok=True)

    blocks = getattr(stat, "st_blocks", None)
    if blocks is None:
        # Windows, which has no allocation accounting to be wrong about. written_bytes
        # falls back to the extent there and that is correct, because nothing on Windows
        # runs a real segmented download.
        return True
    return blocks * 512 < stat.st_size


def blocks_are_real(directory: Path) -> bool:
    """Whether written_bytes() can mean anything in this directory. Cached, lazy.

    One probe per directory, on first use - never at import. Only a definite answer is
    cached; a directory that could not be probed is asked again next time.

    Both downgrades are printed once per directory. This project has been caught more
    than once by a silent fallback, and a panel that quietly stops reporting progress is
    exactly the kind of thing nobody notices until it costs a day.
    """
    key = str(directory)
    known = _block_accounting.get(key)
    if known is not None:
        return known

    verdict = _probe_block_accounting(directory)
    if verdict is not None:
        _block_accounting[key] = verdict
    if not verdict and key not in _block_accounting_logged:
        _block_accounting_logged.add(key)
        print(
            f"10sorLabs launcher: {directory} reports allocated blocks derived from the "
            f"file's length, so download progress cannot be measured there; the panel "
            f"will show elapsed time instead."
            if verdict is False
            else f"10sorLabs launcher: could not establish block accounting in "
            f"{directory}, so download progress will not be reported there.",
            flush=True,
        )
    return bool(verdict)


def written_bytes(path: Path) -> int | None:
    """Bytes actually on disk, not the file's extent - or None when nobody can say.

    aria2c -s16 writes sixteen ranges at their own offsets, so the file is sparse and
    st_size reports the extent. st_blocks counts allocated blocks (512-byte units,
    POSIX). This is a stat call - we still never parse aria2c's output.

    None does not mean zero bytes. It means the filesystem under `path` derives st_blocks
    from the file's length, so every number this could return would be the extent wearing
    the block count's clothes. MooseFS does exactly that - mfs_fuse.c:1127,1135,1143
    compute st_blocks as (attrlength+511)/512 - and because aria2c opens its sixteenth
    connection at 15/16 of the file within the first second, the extent pins at 93.75%
    immediately and the panel then climbs at one connection's rate instead of the
    transfer's. It read 94% with 15% downloaded, and cost a day.

    Guarding only for st_blocks being absent was not enough: on Linux getattr always
    succeeds, so that arm is unreachable there and the meaningless value went straight
    through. blocks_are_real() is the guard for it being present but derived.

    Only the aria2c path calls this. The standard-tier downloader counts the bytes it
    writes as it writes them (`current += len(chunk)`), so it is exact on every
    filesystem and must not be "made consistent" with this - that would trade an accurate
    counter for an indeterminate one.
    """
    if not blocks_are_real(path.parent):
        return None
    try:
        stat = path.stat()
    except OSError:
        return 0
    blocks = getattr(stat, "st_blocks", None)
    return blocks * 512 if blocks is not None else stat.st_size


class RateWindow:
    """Throughput over a trailing window rather than since the transfer began.

    A lifetime average freezes its numerator the moment the last byte lands while the
    denominator keeps climbing, so a finished file that is still being checksummed decays
    toward zero and reads as a stall - one pod showed 3.26 GB/s at 9% and 42.9 MB/s at
    10% of the same install, with the network doing nothing differently. Samples older
    than the window are dropped, so this reports what is happening now and settles
    honestly at 0 when nothing is moving.

    Throttled by time rather than capped by count. The httpx loop calls this once per
    1 MiB chunk, which at 1 GB/s is a thousand times a second; bounding the deque by
    length would quietly redefine the window as "the last N MiB" - a quarter of a second
    at that rate - and a window that is not a window is how this class of bug started. At
    a 0.1s floor the window holds at most ~40 samples on its own, and the aria2c poller's
    0.5s tick is never throttled.

    One sample is not a rate, so the first add() reports 0. Seed the window with the
    transfer's own starting point before the loop begins: without that the first reading
    is always 0, and on a file that finishes inside one poll interval it is the only
    reading there is.
    """

    def __init__(self, window: float = 4.0, min_interval: float = 0.1) -> None:
        self._window = window
        self._min_interval = min_interval
        self._samples: deque[tuple[float, int]] = deque()
        self._last = 0.0

    def add(self, now: float, done: int) -> float:
        if self._samples and now - self._samples[-1][0] < self._min_interval:
            return self._last
        self._samples.append((now, done))
        cutoff = now - self._window
        # Keep two, so there is always a span to divide by.
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.popleft()
        oldest_at, oldest_done = self._samples[0]
        span = now - oldest_at
        self._last = max(0.0, (done - oldest_done) / span) if span > 0 else 0.0
        return self._last


class RateSampler:
    """A coarse time series of a transfer's rate, for after the fact.

    RateWindow answers "how fast is it now" for the panel. This answers "what shape did
    the run have" for a bug report - the failure being chased starts near a gigabyte a
    second and collapses to single-digit megabytes, and the collapse is the evidence.

    Throttled by time and hard-capped by count. Once the cap is reached it stops
    appending rather than dropping from the front: the beginning of the run is the part
    that matters, and a deque(maxlen=...) would discard exactly the evidence being
    collected. 360 samples at 10s is an hour of transfer.
    """

    def __init__(self, interval: float = 10.0, max_samples: int = 360) -> None:
        self._interval = interval
        self._max_samples = max_samples
        self._samples: list[tuple[float, float]] = []

    def add(self, elapsed: float, bytes_per_second: float) -> None:
        if len(self._samples) >= self._max_samples:
            return
        if self._samples and elapsed - self._samples[-1][0] < self._interval:
            return
        self._samples.append((elapsed, bytes_per_second))

    def export(self) -> list[list[float]]:
        return [[round(at, 1), round(rate, 1)] for at, rate in self._samples]


class Diagnostics:
    """What each transfer actually did, kept for a support conversation.

    The unexplained problem this exists for is the launcher-vs-shell aria2c gap: shell
    aria2c moved 28 GB to /root at ~1.0 GiB/s while the launcher's own aria2c, same pod,
    same file, same destination, measured 11.6 / 28.9 / 85.4 MB/s across three runs.
    Connection starvation is ruled out (16 sockets confirmed via /proc/PID/fd), as are
    destination, subprocess environment, fd limits, container disk size and code version.

    It has never reproduced on demand. It reproduces on a customer's pod at a moment
    nobody is watching, which makes sampling the blocker rather than analysis.

    Absolute rule: no URLs and no filesystem paths in anything this exports. Catalog URLs
    are presigned R2 links carrying X-Amz-Signature, and this output is going to be
    pasted into a chat window. Hostnames only, and staging is a label rather than a path.
    """

    def __init__(self, history: int = 50) -> None:
        self.files: deque[dict[str, Any]] = deque(maxlen=history)
        self.nodes: deque[dict[str, Any]] = deque(maxlen=history)
        # One per install rather than a rolling log, and cleared by JobController.start().
        self.comfyui_update: dict[str, Any] | None = None
        self.runtime_profile: dict[str, Any] | None = None
        self._in_flight: dict[str, Any] | None = None
        self._sampler: RateSampler | None = None

    def begin_file(
        self,
        *,
        name: str,
        url: str,
        size_bytes: int,
        transport: str,
        staging: str,
        sampler: RateSampler | None = None,
    ) -> dict[str, Any]:
        # A record still open when the next file starts belongs to a transfer that
        # neither finished nor reported an error. File it rather than dropping it.
        if self._in_flight is not None:
            self.finish_file(self._in_flight)
        record = self._blank_file_record(
            name=name, url=url, size_bytes=size_bytes, transport=transport, staging=staging
        )
        self._in_flight = record
        self._sampler = sampler
        return record

    @staticmethod
    def _blank_file_record(
        *,
        name: str,
        url: str,
        size_bytes: int,
        transport: str,
        staging: str,
    ) -> dict[str, Any]:
        """One shape for every file record, whether it was downloaded or not.

        outcome is what the report reads to decide whether a row may be averaged into the
        totals; see _download_note. It starts as "downloaded" because that is what this
        record is for, and only the paths that know better reassign it.
        """
        return {
            "name": name,
            "host": (urlsplit(url).hostname or "unknown").lower(),
            "size_bytes": size_bytes,
            "bytes_transferred": 0,
            "transport": transport,
            "staging": staging,
            "progress_measurable": True,
            "outcome": "downloaded",
            "digest": "",
            "fetch_seconds": 0.0,
            "verify_seconds": 0.0,
            "place_seconds": 0.0,
            "total_seconds": 0.0,
            "average_bytes_per_second": 0.0,
            "rate_samples": [],
            "aria2_lines": [],
            "error": None,
        }

    def record_skipped_file(
        self,
        *,
        name: str,
        url: str,
        size_bytes: int,
        verify_seconds: float = 0.0,
    ) -> None:
        """A file that was already on disk, so nothing was fetched.

        Worth keeping: it is frequently the entire explanation for an install that
        finished in seconds, and before this the report simply had nothing to say about
        those files. It is not a transfer, though, and the outcome is what stops the
        totals and the verdict treating it as one.

        transport is "none" rather than the transport it would have used. storage_kind
        reads the first aria2c record it finds to decide which RunPod storage product
        /workspace is, and this record measured no writes it could answer that with.
        """
        record = self._blank_file_record(
            name=name, url=url, size_bytes=size_bytes, transport="none", staging=""
        )
        record["outcome"] = "already-present"
        record["verify_seconds"] = round(verify_seconds, 1)
        record["total_seconds"] = round(verify_seconds, 1)
        # Same rule as begin_file: a record still open when the next file is filed belongs
        # to a transfer that neither finished nor reported an error.
        if self._in_flight is not None:
            self.finish_file(self._in_flight)
        self.files.appendleft(record)

    def cancel_in_flight(self) -> None:
        """Close the record for a transfer a cancel interrupted.

        Left open, it survives to the next install, where begin_file's flush files it
        carrying the file's full size and no timings at all - the epilogue that sets them
        never ran. That record is what made one live report add an 8.07 GB row at 0.0s to
        a real 8.07 GB download at 28.1s and announce 588 MB/s for a pod that had measured
        295. The bytes reached the size column and nothing reached the clock.
        """
        if self._in_flight is not None:
            self._in_flight["outcome"] = "cancelled"
            self.finish_file(self._in_flight)

    def note_aria2_lines(self, lines: list[str]) -> None:
        if self._in_flight is not None:
            self._in_flight["aria2_lines"] = lines

    def fail_in_flight(self, error: str) -> None:
        if self._in_flight is not None:
            self._in_flight["error"] = error
            self.finish_file(self._in_flight)

    def finish_file(self, record: dict[str, Any]) -> None:
        if self._sampler is not None:
            record["rate_samples"] = self._sampler.export()
        self._in_flight = None
        self._sampler = None
        self.files.appendleft(record)

    def record_node(
        self,
        *,
        name: str,
        clone_seconds: float = 0.0,
        dependencies_seconds: float = 0.0,
        total_seconds: float = 0.0,
        retried_with_isolation: bool = False,
        error: str | None = None,
    ) -> None:
        self.nodes.appendleft(
            {
                "name": name,
                "clone_seconds": round(clone_seconds, 1),
                "dependencies_seconds": round(dependencies_seconds, 1),
                "total_seconds": round(total_seconds, 1),
                "retried_with_isolation": retried_with_isolation,
                "error": error,
            }
        )

    def record_comfyui_update(
        self,
        *,
        workflow_id: str | None = None,
        skipped: bool = False,
        reason: str | None = None,
        fetch_seconds: float = 0.0,
        reset_seconds: float = 0.0,
        requirements_seconds: float = 0.0,
        total_seconds: float = 0.0,
        error: str | None = None,
        in_flight: bool = False,
        phase: str | None = None,
    ) -> None:
        """The one ComfyUI update this install ran. Replaced, not appended.

        in_flight is how an update that is still running reaches the report. It used to be
        recorded only from the finally, so pressing Debug during an update produced a
        report with no COMFYUI UPDATE section at all - measured live, with the panel
        reading "Updating ComfyUI, installing requirements, 2m17s" at the same moment.
        That is the slowest part of a MiniMax install and therefore exactly when somebody
        presses Debug, so the report was silent about the pause it was opened to explain.

        Replaced rather than duplicated for free: this is one attribute, so the call from
        the finally overwrites whatever the in-flight calls left behind.

        Nothing in here can raise, and that is a requirement rather than an observation:
        it is called from a finally that also runs on the failing path, so an exception of
        its own would replace the real one and the user would be shown the wrong error.
        Every value is a float this method rounds or a string the caller already produced
        with str().

        The error is scrubbed here rather than at the caller. git says things like
        "fatal: not a git repository: /workspace/runpod-slim/ComfyUI/.git", and a path in
        the middle of a sentence walks straight past the structural guard on this export,
        which only refuses strings that start with a slash.

        workflow_id is belt-and-braces against misattribution: start() clears this field
        per install, and if some future path forgets to, the record still says whose it is.
        """
        self.comfyui_update = {
            "workflow_id": workflow_id,
            "skipped": skipped,
            "reason": reason,
            "fetch_seconds": round(fetch_seconds, 1),
            "reset_seconds": round(reset_seconds, 1),
            "requirements_seconds": round(requirements_seconds, 1),
            "total_seconds": round(total_seconds, 1),
            "error": redacted_for_export(str(error)) if error else None,
            "in_flight": in_flight,
            # Scrubbed like the error, and for the same reason: the phrases are ours today,
            # but this is the one field here that carries prose to a chat window.
            "phase": redacted_for_export(str(phase)) if phase else None,
        }

    def record_runtime_profile(
        self,
        *,
        profile: str,
        phase: str,
        attempt: int = 0,
        versions: dict[str, str] | None = None,
        sources: dict[str, str] | None = None,
        issues: list[str] | None = None,
        total_seconds: float = 0.0,
        error: str | None = None,
        in_flight: bool = False,
    ) -> None:
        """Keep the CUDA migration visible without exporting paths or package URLs."""
        self.runtime_profile = {
            "profile": profile,
            "phase": redacted_for_export(str(phase)),
            "attempt": max(0, int(attempt)),
            "versions": {
                str(key): redacted_for_export(str(value))
                for key, value in (versions or {}).items()
            },
            "sources": {
                str(key): redacted_for_export(str(value))
                for key, value in (sources or {}).items()
            },
            "issues": [redacted_for_export(str(issue)) for issue in (issues or [])],
            "total_seconds": round(total_seconds, 1),
            "error": redacted_for_export(str(error)) if error else None,
            "in_flight": in_flight,
        }

    def export(self) -> dict[str, Any]:
        in_flight = None
        if self._in_flight is not None:
            in_flight = dict(self._in_flight)
            if self._sampler is not None:
                # Live. /api/diagnostics opened during a stall is the reading we have
                # never once managed to take by hand.
                in_flight["rate_samples"] = self._sampler.export()
        return {
            "launcher_ref": os.getenv("LAUNCHER_GITHUB_REF", ""),
            "aria2c_available": ARIA2C_PATH is not None,
            "aria2c_supports_checksum": ARIA2C_SUPPORTS_CHECKSUM,
            # The cached accessor, which touches nothing. blocks_are_real() is
            # deliberately not called here: it writes a probe file, and the per-record
            # progress_measurable already carries that answer for free.
            "staging_available": scratch_dir() is not None,
            "in_flight": in_flight,
            "comfyui_update": self.comfyui_update,
            "runtime_profile": self.runtime_profile,
            "files": list(self.files),
            "nodes": list(self.nodes),
        }


def file_sha256(path: Path, on_progress: Any = None) -> str:
    """Hash a file, optionally reporting bytes read so far.

    The callback exists so a multi-gigabyte hash does not freeze the panel. It runs on
    whichever thread calls this, which is an asyncio.to_thread worker.
    """
    digest = hashlib.sha256()
    read = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            if on_progress is not None:
                read += len(chunk)
                on_progress(read)
    return digest.hexdigest()


def copy_into_place(
    source: Path,
    destination: Path,
    on_progress: Any = None,
    check_cancelled: Any = None,
) -> None:
    """Copy a staged file onto the models volume, then rename it into position.

    Runs on an asyncio.to_thread worker. Writes to a .placing sidecar and renames that at
    the end: a crash part way through a 20 GB copy must never leave a truncated file at
    the real path, because the "already exists" check at the top of _download_file would
    then trust its length and skip the download for good.

    The sidecar has to live beside the destination rather than in the scratch directory -
    the rename is only atomic within one filesystem, and being on another device is the
    whole reason this function exists.
    """
    size = source.stat().st_size
    try:
        free = shutil.disk_usage(destination.parent).free
    except OSError:
        free = None
    if free is not None and free < size:
        # Worth its own error: without this an ENOSPC would surface only here, after a
        # complete and successful download, having spent every byte twice.
        raise RuntimeError(
            f"Not enough room to place {destination.name}: "
            f"{human_bytes(size)} needed, {human_bytes(free)} free on "
            f"{destination.parent}."
        )

    sidecar = destination.with_name(destination.name + ".placing")
    copied = 0
    try:
        with source.open("rb") as reader, sidecar.open("wb") as writer:
            for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                if check_cancelled is not None:
                    # Raises InstallCancelled, which propagates out of the to_thread
                    # worker to whoever is awaiting it. Without this a 20 GB placement is
                    # a minute of a Cancel button that does nothing.
                    check_cancelled()
                writer.write(chunk)
                copied += len(chunk)
                if on_progress is not None:
                    on_progress(copied)
            # Durability first, and it is why this is not optional. The docstring above
            # explains that a truncated file at the real path is trusted forever by the
            # already-exists check in _download_file - and without this, os.replace
            # renames a file whose contents may be entirely in page cache. A pod stop
            # between the rename and writeback leaves a full-length file with unwritten
            # contents at the real path. Same failure the sidecar exists to prevent,
            # through a different door.
            #
            # It also stops place_seconds lying. One pod reported 2369 MB/s placing a
            # 28 GB file where dd oflag=direct measures 332 MB/s on that class of volume;
            # you cannot beat the device sevenfold, so that was page cache. The unpaid
            # writeback then drained through the next two files, which placed at 25 and
            # 29 MB/s. Expect this number to get larger and more variable. That is the
            # measurement becoming true, not the copy getting slower.
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(sidecar, destination)
    finally:
        # Covers the raise above and any error mid-copy. It does not cover SIGKILL or a
        # pod stop, which is why sweep_scratch also clears *.placing from the models tree.
        sidecar.unlink(missing_ok=True)


def seed_hash_from_partial(digest: Any, path: Path, byte_count: int) -> None:
    """Fold the bytes already on disk into a running hash before a resume.

    Reads exactly byte_count bytes: the Range request continues from that offset, so
    anything past it is not part of what the server is about to append.
    """
    remaining = byte_count
    with path.open("rb") as handle:
        while remaining > 0:
            chunk = handle.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)


def human_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(count) < 1024 or unit == "GB":
            return f"{count:.2f} {unit}" if unit == "GB" else f"{count:.0f} {unit}"
        count /= 1024
    return f"{count:.2f} GB"


def set_manager_security_level(config_path: Path, level: str) -> str:
    """Set Manager's security level without discarding its other configuration.

    Current ComfyUI-Manager stores system-user settings in user/__manager/config.ini.
    A new config is written there before the first post-update restart so Manager does
    not migrate the legacy config and raise a deliberately weak level back to normal.
    The replace is atomic: a stopped pod can leave either the old complete file or the
    new complete file, never a truncated one.
    """
    if level != MINIMAX_H3_MANAGER_SECURITY_LEVEL:
        raise RuntimeError(f"Unsupported ComfyUI-Manager security level: {level}")

    parser = configparser.RawConfigParser()
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                parser.read_file(handle)
        except (OSError, UnicodeError, configparser.Error) as exc:
            raise RuntimeError(
                "ComfyUI-Manager config.ini could not be read safely."
            ) from exc
    if not parser.has_section("default"):
        parser.add_section("default")
    previous = parser.get("default", "security_level", fallback="unset").strip()
    parser.set("default", "security_level", level)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="config.ini.",
        suffix=".tmp",
        dir=config_path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            parser.write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, config_path)
    finally:
        temporary.unlink(missing_ok=True)
    return previous or "unset"


# A gigabyte, and the floor for judging a pod. Anything smaller never escapes the few
# seconds a set of connections takes to reach full speed, so an 80 MB upscaler at 122 MB/s
# is normal and judging on it would flag every healthy pod as broken.
_JUDGEABLE_SIZE = 1024**3
# Both from measured installs, and both from only two runs - say so, so whoever
# recalibrates knows what they are replacing. A healthy pod moved 47.9 GB at 604 MB/s
# (a second sample reached 951); a busy one moved the same workflow at 166 MB/s, and the
# same account on a third pod saw a single stream to GitHub at 6.2 MB/s.
_VERDICT_HEALTHY = 400 * 1024**2
_VERDICT_BUSY = 150 * 1024**2


def storage_kind(report: dict[str, Any]) -> str:
    """Which RunPod storage product /workspace is, read off a progress flag.

    written_bytes() returns None exactly when the filesystem derives st_blocks from a
    file's length instead of real allocation. That is MooseFS behaviour, and RunPod's
    Network volume is MooseFS over FUSE; a local Volume disk reports real blocks. So
    progress_measurable, which exists to stop the panel fabricating a percentage, also
    says which storage the customer bought. That is not obvious and a future reader will
    delete it as dead weight unless this comment stops them.

    It matters because placement measured ~26 MB/s on a Network volume against 332 MB/s
    direct on a Volume disk. Tenfold, on the step that writes every byte of a 44.6 GB
    workflow.

    Only aria2c records carry a real answer. The field defaults to True and is reassigned
    only on that branch, so an httpx record - which is to say every standard-tier install -
    would otherwise report "Volume disk" whatever the pod is actually on, for exactly the
    customer least able to work it out.
    """
    for record in report.get("files", []):
        if record.get("transport") == "aria2c":
            return (
                "Volume disk (local)"
                if record.get("progress_measurable")
                else "Network volume (shared)"
            )
    return "unknown"


def _free_of_total(path: Path | None) -> str:
    if path is None:
        return "unknown"
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return "unknown"
    # Numbers only. The path itself never appears: this is pasted into chat windows.
    return f"{human_bytes(usage.free)} free of {human_bytes(usage.total)}"


# Above this, a "free" figure is the host's storage pool rather than anything the customer
# bought. Two pods reported 284316.37 GB free of 893695.00 GB for /workspace while their
# container disk correctly read 198.21 GB of 200.00 GB. 10 TB is comfortably above the
# largest volume RunPod sells and comfortably below what a shared pool shows, so it
# separates the two without a second measurement.
_SHARED_POOL_FREE = 10 * 1024**4


def _volume_free(path: Path | None) -> str:
    """Free space on the volume, and never a total.

    shutil.disk_usage reports the filesystem the path landed on. For /workspace on a
    Network volume that filesystem is shared host storage, so the total is the provider's
    pool and not the volume the customer configured. A report telling somebody they have
    893 TB is one they stop trusting, including the lines that were right.

    The container disk line keeps its total: it is a real per-pod device and it measured
    correctly on the same two pods.
    """
    if path is None:
        return "unknown"
    try:
        free = shutil.disk_usage(path).free
    except OSError:
        return "unknown"
    if free >= _SHARED_POOL_FREE:
        return (
            f"{human_bytes(free)} free "
            f"(shared storage, so this is the host's pool rather than your volume)"
        )
    return f"{human_bytes(free)} free"


def _download_note(record: dict[str, Any]) -> str | None:
    """What belongs across the timing columns for a file that measured no transfer.

    None means the record is a real, timed download: it prints its numbers and it counts
    towards the totals and the verdict. Anything else is a file whose bytes were never
    fetched or never clocked, and the string is what the row says instead.

    One predicate for both jobs on purpose. A row that prints a note is exactly a row the
    totals leave out, so the two cannot drift apart into a report whose columns and whose
    total disagree about what happened.

    Never "0.0s" and never a rate. A zero in a speed column reads as a failure, and a file
    that was already on disk did not fail - it is usually the reason the install was quick.
    """
    outcome = record.get("outcome")
    if outcome == "already-present":
        return "already present"
    if outcome == "cancelled":
        return "cancelled"
    if record.get("error"):
        return "failed"
    return None


def _verdict_lines(report: dict[str, Any]) -> list[str]:
    files = report.get("files", [])
    # Three tests, and the first is the one that matters. Until it was added, a record
    # that measured no transfer was dropped here only because its average_bytes_per_second
    # is 0.0 and the last test reads that field for truth - an accident, since that test
    # exists to keep a zero out of the mean rather than to classify records. It is why
    # this verdict happened to read 295 MB/s on the live report where the DOWNLOADS total,
    # which had no such filter, read 588. The exclusion is deliberate now and says so.
    judgeable = [
        record
        for record in files
        if _download_note(record) is None
        and int(record.get("size_bytes") or 0) >= _JUDGEABLE_SIZE
        and record.get("average_bytes_per_second")
    ]
    lines: list[str] = []

    if not judgeable:
        lines.append(
            "Not enough data yet. Nothing over 1 GB has finished downloading, and smaller "
            "files are always slower than the pod really is."
        )
    else:
        mean = sum(
            float(record["average_bytes_per_second"]) for record in judgeable
        ) / len(judgeable)
        rate = human_bytes(mean)
        if mean >= _VERDICT_HEALTHY:
            lines.append(f"Downloads averaged {rate}/s. This pod's network is healthy.")
        else:
            harder = "very busy" if mean < _VERDICT_BUSY else "busy"
            lines.append(
                f"Downloads averaged {rate}/s. Normal is 300-950 MB/s. This pod's network "
                f"is {harder}, which is the machine it is running on rather than the "
                f"download service. If it stays here for a few minutes, stopping this pod "
                f"and deploying a new one usually helps."
            )

    if storage_kind(report) == "Network volume (shared)":
        # A trade-off, never "you chose wrong": a Network volume survives termination and
        # can be mounted by several pods, which are real reasons to pick one.
        lines.append(
            "This pod stores its models on a Network volume, which is shared storage. "
            "Saving files to it runs at roughly a tenth of a local Volume disk, whatever "
            "the download speed was. That is the storage type, not the download service."
        )

    for node in report.get("nodes", []):
        if node.get("retried_with_isolation"):
            lines.append(
                f"{node.get('name', 'a custom node')} needed a second install attempt to "
                f"build one of its dependencies. That is normal and it succeeded."
            )

    update = report.get("comfyui_update") or {}
    if update.get("error"):
        lines.append(f"The ComfyUI update did not finish: {update['error']}")

    runtime = report.get("runtime_profile") or {}
    if runtime.get("error"):
        lines.append(f"The CUDA runtime setup did not finish: {runtime['error']}")
    elif runtime.get("issues"):
        lines.append(
            "The CUDA runtime check found: " + "; ".join(runtime.get("issues", []))
        )

    return lines


def render_install_report(report: dict[str, Any], tier: str = "unknown") -> str:
    """The diagnostics, written for a person rather than for us.

    /api/diagnostics stays as it is - JSON, for us. This is the same data laid out for
    somebody about to paste it into a support conversation, which is why it carries a
    verdict in words: the numbers alone have been read as "RapidCache is slow" more than
    once, when what they say is "this pod is busy".

    Same absolute rule as the JSON export, through the same helper: no URLs and no
    filesystem paths. Disk figures are numbers.
    """
    files = report.get("files", [])
    nodes = report.get("nodes", [])
    out: list[str] = []

    out.append("10sorLabs install report")
    out.append(
        f"launcher {report.get('launcher_ref') or 'unknown'}   "
        f"tier {tier or 'unknown'}   "
        f"aria2c {'yes' if report.get('aria2c_available') else 'no'}"
    )
    out.append("")

    out.append("VERDICT")
    for line in _verdict_lines(report):
        out.append(f"  {line}")
    out.append("")

    out.append("POD")
    out.append(f"  storage            {storage_kind(report)}")
    # The first record that actually staged something. files[0] alone would now answer
    # with a skipped record's empty string, and a file nobody downloaded staged nowhere.
    staging = next((record.get("staging") for record in files if record.get("staging")), None)
    out.append(
        f"  staging            {staging or ('container-disk' if report.get('staging_available') else 'beside-destination')}"
    )
    out.append(f"  container disk     {_free_of_total(scratch_dir())}")
    out.append(f"  volume             {_volume_free(COMFYUI_DIR)}")
    out.append("")

    if files:
        out.append("DOWNLOADS")
        out.append(
            f"  {'file':<28}{'size':>10}{'fetch':>9}{'place':>9}{'MB/s':>8}"
        )
        total_bytes = 0
        total_fetch = 0.0
        total_place = 0.0
        # Oldest first here: a report is read top to bottom like the install happened.
        for record in reversed(files):
            size = int(record.get("size_bytes") or 0)
            name = str(record.get("name", ""))[:28]
            note = _download_note(record)
            if note is not None:
                # The three timing columns are 9 + 9 + 8 wide; the note takes all of them.
                out.append(f"  {name:<28}{human_bytes(size):>10}{note:>26}")
                continue
            total_bytes += size
            total_fetch += float(record.get("fetch_seconds") or 0)
            total_place += float(record.get("place_seconds") or 0)
            out.append(
                f"  {name:<28}{human_bytes(size):>10}"
                f"{float(record.get('fetch_seconds') or 0):>8.1f}s"
                f"{float(record.get('place_seconds') or 0):>8.1f}s"
                f"{float(record.get('average_bytes_per_second') or 0) / 1024**2:>8.0f}"
            )
        if total_fetch > 0.001:
            out.append(
                f"  {'total':<28}{human_bytes(total_bytes):>10}"
                f"{total_fetch:>8.1f}s{total_place:>8.1f}s"
                f"{total_bytes / total_fetch / 1024**2:>8.0f}"
            )
        else:
            # Every row was a note, so there is no elapsed time to divide by. Say that
            # rather than print a rate computed from nothing.
            out.append(f"  {'total':<28}{'nothing downloaded':>36}")
        out.append("")

    if nodes:
        out.append("CUSTOM NODES")
        out.append(
            f"  {'node':<28}{'clone':>8}{'deps':>9}{'total':>9}   retried with isolation"
        )
        for node in reversed(nodes):
            out.append(
                f"  {str(node.get('name', ''))[:28]:<28}"
                f"{float(node.get('clone_seconds') or 0):>7.1f}s"
                f"{float(node.get('dependencies_seconds') or 0):>8.1f}s"
                f"{float(node.get('total_seconds') or 0):>8.1f}s"
                f"   {'yes' if node.get('retried_with_isolation') else 'no'}"
            )
        out.append("")

    update = report.get("comfyui_update")
    if update:
        out.append("COMFYUI UPDATE")
        if update.get("in_flight"):
            out.append(
                f"  still running: {update.get('phase') or 'working'}, "
                f"{update.get('total_seconds', 0)}s so far"
            )
            # Whichever steps have already finished. A pause with the fetch and the reset
            # behind it is a pip install, which is where the MiniMax cost actually is.
            for label, key in (
                ("fetched", "fetch_seconds"),
                ("reset", "reset_seconds"),
                ("requirements", "requirements_seconds"),
            ):
                seconds = float(update.get(key) or 0)
                if seconds:
                    out.append(f"  {label} in {seconds}s")
        elif update.get("skipped"):
            reason = str(update.get("reason") or "").replace("-", " ")
            out.append(f"  skipped ({reason}), total {update.get('total_seconds', 0)}s")
        elif update.get("error"):
            out.append(f"  failed: {update['error']}")
        else:
            out.append(
                f"  fetched in {update.get('fetch_seconds', 0)}s, "
                f"reset in {update.get('reset_seconds', 0)}s, "
                f"requirements in {update.get('requirements_seconds', 0)}s, "
                f"total {update.get('total_seconds', 0)}s"
            )
        out.append("")

    runtime = report.get("runtime_profile")
    if runtime:
        out.append("RUNTIME PROFILE")
        state = "still running" if runtime.get("in_flight") else (
            "failed" if runtime.get("error") else "ready"
        )
        out.append(
            f"  {runtime.get('profile', 'unknown')}   {state}   "
            f"phase {runtime.get('phase', 'unknown')}   "
            f"attempt {runtime.get('attempt', 0)}   "
            f"{runtime.get('total_seconds', 0)}s"
        )
        versions = runtime.get("versions") or {}
        if versions:
            out.append(
                "  versions            "
                + ", ".join(f"{name} {version}" for name, version in versions.items())
            )
        sources = runtime.get("sources") or {}
        if sources:
            out.append(
                "  package sources     "
                + ", ".join(f"{name} {source}" for name, source in sources.items())
            )
        for issue in runtime.get("issues") or []:
            out.append(f"  missing/mismatch    {issue}")
        if runtime.get("error"):
            out.append(f"  error               {runtime['error']}")
        out.append("")

    slowest = min(
        (record for record in files if record.get("aria2_lines")),
        key=lambda record: float(record.get("average_bytes_per_second") or 0),
        default=None,
    )
    if slowest is not None:
        out.append("SLOWEST FILE - what aria2c reported")
        for line in slowest["aria2_lines"]:
            out.append(f"  {line}")
        out.append("")

    # Belt and braces over the per-field redaction: everything above came from records
    # that were scrubbed on the way in, and this is the last gate before a chat window.
    return redacted_for_export("\n".join(out).rstrip() + "\n")


def restart_timeout() -> float:
    """How long to wait for ComfyUI to answer again after a reboot.

    Read at call time rather than at import, so a pod can raise it without a rebuild.

    120 was too short and was hardcoded. On a loaded host, ComfyUI importing torch and
    scanning seven node packs off shared storage does not reliably finish inside two
    minutes: a real customer install ended at 100% carrying "did not become ready again
    within two minutes", which reads as a fault and was not one.

    A value that will not parse falls back to the default rather than failing the restart,
    because a typo in a pod template must not be the reason ComfyUI never comes back.
    """
    try:
        return float(os.getenv("COMFYUI_RESTART_TIMEOUT", "") or 300)
    except ValueError:
        return 300.0


def comfy_ready_timeout() -> float:
    """How long a first-start install may wait for the stock ComfyUI service.

    The RunPod base image creates ``ComfyUI/`` before it copies the baked tree and
    creates the venv.  A directory check therefore becomes true near the *start* of
    first-time setup, not at the end.  On a shared volume that setup has taken sixteen
    minutes in a real pod, so the former 600 second default both raced the copy and was
    too short for the thing it meant to bound.
    """
    try:
        return float(os.getenv("COMFYUI_READY_TIMEOUT", "") or 1800)
    except ValueError:
        return 1800.0


async def initial_comfyui_ready() -> bool:
    """Whether stock ComfyUI has completed its first start in this container.

    ``ComfyUI/`` appears near the beginning of the stock image's copy, so neither the
    directory nor the launcher port proves that the service users need is ready.  Latch
    the first successful API response: later Manager reboots are application work, not a
    reason for Docker or RunPod to demote an otherwise healthy container.
    """
    global _INITIAL_COMFYUI_READY
    if _INITIAL_COMFYUI_READY:
        return True

    timeout = httpx.Timeout(connect=1, read=2, write=2, pool=1)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{COMFYUI_LOCAL_URL}/system_stats")
    except httpx.RequestError:
        return False
    if response.status_code != 200:
        return False

    _INITIAL_COMFYUI_READY = True
    return True


def human_duration(seconds: float) -> str:
    """'47s', '4m12s'. Short enough to sit inside a status message."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    return f"{total // 60}m{total % 60:02d}s"


def transfer_phrase(
    verb: str,
    byte_count: int,
    seconds: float,
    note: str = "",
) -> str:
    """'downloaded 13.14 GB in 35.4s (371 MB/s, hashed inline)'"""
    rate = byte_count / seconds if seconds > 0.001 else 0
    suffix = f", {note}" if note else ""
    return (
        f"{verb} {human_bytes(byte_count)} in {seconds:.1f}s "
        f"({human_bytes(rate)}/s{suffix})"
    )


_URL_IN_OUTPUT = re.compile(r"\b(https?)://([^\s/]+)(\S*)")
# A whitespace-delimited token that begins with a slash. The lookbehind is what keeps
# aria2c's own arithmetic intact: the slash in "12GiB/28GiB(42%)" follows a word
# character, and the slash in a path does not.
_PATH_IN_OUTPUT = re.compile(r"(?<!\w)/\S+")
# A commit sha and nothing else. An empty or garbage answer from git must never compare
# equal to another empty one and skip a real update.
# Reached only through .fullmatch - never .match or .search, which would accept a 40-hex
# run inside a longer string and defeat the point.
_ONLY_A_SHA = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


def redacted_for_export(text: str) -> str:
    """URLs and absolute paths out of a string bound for /api/diagnostics."""
    return _PATH_IN_OUTPUT.sub("[path]", _URL_IN_OUTPUT.sub(r"\2/[redacted]", text))


def aria2_report_lines(output: str, limit: int = 40) -> list[str]:
    """The progress summaries and complaints from an aria2c run, URLs stripped.

    notice level prints the URI being fetched, and that URI is a presigned R2 link with a
    signature in its query string. This output is meant to be pasted into a support
    conversation, so the redaction is done here rather than at the caller - one place to
    get right.

    The host survives and the scheme does not, which leaves "cdn.example/[redacted]"
    rather than a URL-shaped string. That is deliberate: the export is guarded by a test
    that walks every string in it and refuses any containing "http", and a guard like
    that is only worth having if nothing is allowed to look like an exception. The host
    is the part with diagnostic value - a WARN naming a host the record does not is a
    redirect, and that is worth seeing. The scheme never told anyone anything.

    Absolute paths go too. aria2c's file-listing summary is dropped by the filter below,
    but a WARN can name the file it could not open, and "no paths in the export" is not
    a rule with exceptions in it.
    """
    kept = [
        redacted_for_export(line).strip()
        for line in output.splitlines()
        if "DL:" in line or "WARN" in line or "ERROR" in line
    ]
    if len(kept) <= limit:
        return kept
    # Both ends, not a tail, and `limit` means the total kept rather than the last N -
    # the only caller takes the default, so that distinction lives here or nowhere.
    #
    # This used to be kept[-limit:]. At --console-log-level=notice these lines arrive
    # about once a second, so on a 123-second transfer we kept 72%->99% and deleted the
    # first 83 seconds - and rate_samples for that same file shows 542 MB/s at t=10.5s
    # decaying to ~200 for the rest. The collapse was in the part we deleted. We built
    # the black box and kept only the last 40 seconds of the flight.
    head = limit // 2
    tail = limit - head
    return [
        *kept[:head],
        f"… {len(kept) - limit} lines omitted …",
        *kept[-tail:],
    ]


_NETWORK_FAILURE_MARKERS = (
    "read timed out",
    "connection",
    "name resolution",
    "network is unreachable",
    "max retries exceeded",
)

_MISSING_BACKEND_MARKERS = (
    "no module named",
    "modulenotfounderror",
    "cmake must be installed",
    "cmake is not installed",
)


def needs_build_isolation(output: str) -> bool:
    """True when a --no-build-isolation build failed for want of a build backend.

    Deliberately narrow, and network failures are checked first and win. A retry with
    isolation restored re-downloads torch and the nvidia stack - on a slow pod that is
    hours - so a false positive here recreates the 46-minute hang this whole change
    exists to remove. When the output is ambiguous, the answer is False.

    A slow index is not a missing backend, and a compile error, a version conflict and a
    404 are all real failures that a second attempt would only make slower.
    """
    lowered = output.lower()
    if any(marker in lowered for marker in _NETWORK_FAILURE_MARKERS):
        return False
    return any(marker in lowered for marker in _MISSING_BACKEND_MARKERS)


def rejects_checksum_option(output: str) -> bool:
    """True when aria2c refused the --checksum option itself.

    Narrow on purpose: the message must name an option-parsing failure *and* mention
    checksum, so a 5xx, a timeout or a genuine mismatch is never mistaken for one.
    """
    lowered = output.lower()
    if "checksum" not in lowered:
        return False
    return any(
        phrase in lowered
        for phrase in (
            "unrecognized option",
            "unrecognised option",
            "unknown option",
            "invalid option",
        )
    )


class CustomModelController:
    def __init__(self) -> None:
        self.items: dict[str, CustomModelState] = {}
        self.pending: deque[str] = deque()
        self.worker_task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        active_statuses = {"queued", "downloading", "error"}
        queue = [
            item.export()
            for item in self.items.values()
            if item.status in active_statuses
        ]
        downloaded = [
            item.export()
            for item in reversed(self.items.values())
            if item.status in {"complete", "skipped"}
        ]
        return {
            "locations": available_model_locations(),
            "queue": queue,
            "downloaded": downloaded,
        }

    async def enqueue(self, raw_url: str, raw_location: str) -> dict[str, Any]:
        url = validate_custom_model_url(raw_url)
        location, _destination = validate_model_location(raw_location)
        item = CustomModelState(
            id=uuid4().hex,
            url=url,
            source_host=(urlsplit(url).hostname or "download").lower(),
            location=location,
            filename=filename_from_url(url),
        )

        async with self.lock:
            self.items[item.id] = item
            self.pending.append(item.id)
            if not self.worker_task or self.worker_task.done():
                self.worker_task = asyncio.create_task(self._drain_queue())
        return item.export()

    async def _drain_queue(self) -> None:
        while True:
            async with self.lock:
                if not self.pending:
                    self.worker_task = None
                    return
                item_id = self.pending.popleft()
            item = self.items[item_id]
            await self._run_item(item)

    def update(self, item: CustomModelState, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(item, key, value)
        item.updated_at = utc_now()

    async def _run_item(self, item: CustomModelState) -> None:
        partial: Path | None = None
        try:
            if not COMFYUI_DIR.exists():
                raise RuntimeError("ComfyUI is not ready yet.")

            location, folder = validate_model_location(item.location)
            folder.mkdir(parents=True, exist_ok=True)
            self.update(
                item,
                status="downloading",
                message="Connecting to the model host...",
                started_at=utc_now(),
                error=None,
            )

            url, headers = custom_download_request(item.url)
            is_huggingface = host_matches(
                (urlsplit(item.url).hostname or "").lower(),
                AUTH_HOSTS["huggingface"],
            )
            sent_huggingface_token = is_huggingface and "Authorization" in headers
            timeout = httpx.Timeout(connect=30, read=None, write=30, pool=30)
            remote_sha = ""
            destination: Path | None = None
            async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
                for attempt in range(2):
                    request_headers = dict(headers)
                    if attempt:
                        request_headers.pop("Authorization", None)
                    async with client.stream(
                        "GET", url, headers=request_headers
                    ) as response:
                        if response.status_code in {401, 403}:
                            if sent_huggingface_token and attempt == 0:
                                # A stale/revoked token can make a public Hub file fail
                                # even though the same URL works anonymously. Retry once
                                # without credentials; gated/private files still fail on
                                # the second request and keep the actionable error below.
                                self.update(
                                    item,
                                    message=(
                                        "Hugging Face rejected the saved token; "
                                        "retrying public access..."
                                    ),
                                )
                                continue
                            if is_huggingface:
                                raise RuntimeError(
                                    "Hugging Face denied access. For a gated or private "
                                    "model, accept its license and provide a valid HF_TOKEN."
                                )
                            raise RuntimeError("Access denied by the model host.")
                        if response.is_error:
                            raise RuntimeError(
                                f"Download failed (HTTP {response.status_code})."
                            )

                        content_type = response.headers.get("content-type", "").lower()
                        if "text/html" in content_type:
                            raise RuntimeError(
                                "The link returned a web page instead of a model file."
                            )

                        filename = filename_from_response(response, item.filename)
                        destination = (folder / filename).resolve()
                        if not destination.is_relative_to(folder.resolve()):
                            raise RuntimeError("The download filename is not safe.")

                        partial = destination.with_name(f"{destination.name}.part")
                        partial.unlink(missing_ok=True)

                        total = int(response.headers.get("content-length", "0") or 0)
                        linked_size = int(
                            response.headers.get("x-linked-size", "0") or 0
                        )
                        if linked_size > 0:
                            total = linked_size
                        remote_sha = response_sha256(response)

                        self.update(
                            item,
                            location=location,
                            filename=filename,
                            total_bytes=total,
                            message=f"Checking {filename}...",
                        )

                        if destination.is_file() and destination.stat().st_size > 0:
                            same_size = total > 0 and destination.stat().st_size == total
                            same_hash = False
                            if same_size and remote_sha:
                                same_hash = (
                                    await asyncio.to_thread(file_sha256, destination)
                                    == remote_sha
                                )
                            if same_size and (same_hash or not remote_sha):
                                self.update(
                                    item,
                                    status="skipped",
                                    message="Model already found — download skipped.",
                                    downloaded_bytes=destination.stat().st_size,
                                    total_bytes=destination.stat().st_size,
                                    bytes_per_second=0,
                                    percent=100,
                                    completed_at=utc_now(),
                                )
                                return

                        started = time.monotonic()
                        downloaded = 0
                        self.update(item, message=f"Downloading {filename}...")
                        with partial.open("wb") as handle:
                            async for chunk in response.aiter_bytes(1024 * 1024):
                                handle.write(chunk)
                                downloaded += len(chunk)
                                elapsed = max(time.monotonic() - started, 0.01)
                                percent = (downloaded / total * 100) if total else 0
                                self.update(
                                    item,
                                    downloaded_bytes=downloaded,
                                    bytes_per_second=downloaded / elapsed,
                                    percent=percent,
                                )
                        break

            if not partial or not partial.exists() or destination is None:
                raise RuntimeError("The model host returned no file data.")
            if item.total_bytes and partial.stat().st_size != item.total_bytes:
                raise RuntimeError("The downloaded file has an unexpected size.")

            if remote_sha:
                self.update(item, message=f"Verifying {item.filename}...", bytes_per_second=0)
                actual_sha = await asyncio.to_thread(file_sha256, partial)
                if actual_sha != remote_sha:
                    raise RuntimeError("The downloaded file failed checksum verification.")

            os.replace(partial, destination)
            self.update(
                item,
                status="complete",
                message="Download complete.",
                downloaded_bytes=destination.stat().st_size,
                total_bytes=destination.stat().st_size,
                bytes_per_second=0,
                percent=100,
                completed_at=utc_now(),
            )
        except httpx.RequestError as exc:
            if partial:
                partial.unlink(missing_ok=True)
            self.update(
                item,
                status="error",
                message="Download failed.",
                error=f"Network error ({type(exc).__name__}).",
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except Exception as exc:
            if partial:
                partial.unlink(missing_ok=True)
            self.update(
                item,
                status="error",
                message="Download failed.",
                error=str(exc),
                bytes_per_second=0,
                completed_at=utc_now(),
            )


class CustomNodeController:
    def __init__(self) -> None:
        self.items: dict[str, CustomNodeState] = {}
        self.pending: deque[str] = deque()
        self.worker_task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        active_statuses = {"queued", "cloning", "installing", "error"}
        return {
            "queue": [
                item.export()
                for item in self.items.values()
                if item.status in active_statuses
            ],
            "downloaded": [
                item.export()
                for item in reversed(self.items.values())
                if item.status in {"complete", "skipped"}
            ],
        }

    async def enqueue(self, raw_url: str) -> dict[str, Any]:
        url = validate_custom_node_url(raw_url)
        item = CustomNodeState(
            id=uuid4().hex,
            url=url,
            source_host=(urlsplit(url).hostname or "github.com").lower(),
            name=custom_node_name(url),
        )
        async with self.lock:
            self.items[item.id] = item
            self.pending.append(item.id)
            if not self.worker_task or self.worker_task.done():
                self.worker_task = asyncio.create_task(self._drain_queue())
        return item.export()

    async def _drain_queue(self) -> None:
        while True:
            async with self.lock:
                if not self.pending:
                    self.worker_task = None
                    return
                item_id = self.pending.popleft()
            await self._run_item(self.items[item_id])

    def update(self, item: CustomNodeState, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(item, key, value)
        item.updated_at = utc_now()

    async def _run_process(
        self,
        *command: str | Path,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        """Bounded like JobController._run_process, but it does not watch a cancel event.

        That is the one place the two contracts differ. The workflow installer's copy
        races self.cancel_event, because that panel has a Cancel button and a git or pip
        step there can run for minutes. These queue items have no such button in the UI,
        so cancellation here would be a feature rather than a fix, and this is a stability
        release.

        This tab reaches the same git and the same pip as the workflow installer, so it
        hung the same way: a user installing ComfyUI-Impact-Pack from the Custom nodes
        tab waited on an unbounded communicate() exactly as the customer's pod did.

        Not hoisted into a shared helper or a mixin here. The two controllers carry
        different state objects and handle their errors differently, and a refactor
        across both call graphs is not reviewable alongside the rest of this change.
        Twenty duplicated lines is the cheaper risk today; folding them together is a
        follow-up on its own.
        """
        process = await asyncio.create_subprocess_exec(
            *(str(part) for part in command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        executable = Path(str(command[0])).name
        started = time.monotonic()
        waiter = asyncio.ensure_future(process.communicate())
        try:
            output, _ = await asyncio.wait_for(asyncio.shield(waiter), timeout)
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - started
            process.terminate()
            try:
                # Shielded so the waiter survives this timeout and can still be awaited
                # after SIGKILL; otherwise the transport is never closed.
                output, _ = await asyncio.wait_for(asyncio.shield(waiter), 5)
            except asyncio.TimeoutError:
                process.kill()
                output, _ = await waiter
            tail = output.decode(errors="replace")[-500:].strip() if output else ""
            raise RuntimeError(
                f"{executable} did not finish within {timeout:.0f}s and was stopped "
                f"after {elapsed:.0f}s. {tail}".strip()
            )
        return process.returncode or 0, output.decode(errors="replace")

    async def _origin_url(self, destination: Path) -> str:
        try:
            returncode, output = await self._run_process(
                "git",
                "-C",
                destination,
                "remote",
                "get-url",
                "origin",
                timeout=60,
            )
        except RuntimeError:
            # A git that hung reading a local config answers the caller's question the
            # same way a git that failed does: this folder cannot be identified as ours.
            return ""
        if returncode:
            return ""
        return output.strip()

    async def _run_item(self, item: CustomNodeState) -> None:
        staging: Path | None = None
        try:
            if not COMFYUI_DIR.exists():
                raise RuntimeError("ComfyUI is not ready yet.")

            CUSTOM_NODES_DIR.mkdir(parents=True, exist_ok=True)
            destination = (CUSTOM_NODES_DIR / item.name).resolve()
            if not destination.is_relative_to(CUSTOM_NODES_DIR.resolve()):
                raise RuntimeError("The custom node destination is not safe.")

            self.update(
                item,
                status="cloning",
                message=f"Checking {item.name}...",
                percent=5,
                started_at=utc_now(),
                error=None,
            )

            if destination.exists():
                existing_origin = await self._origin_url(destination)
                if existing_origin and normalized_git_remote(existing_origin) == normalized_git_remote(item.url):
                    self.update(
                        item,
                        status="skipped",
                        message="Custom node already found — install skipped.",
                        percent=100,
                        completed_at=utc_now(),
                    )
                    return
                raise RuntimeError(
                    f"A folder named {item.name} already exists but does not match this repository."
                )

            staging = (CUSTOM_NODES_DIR / f".10sorlabs-{item.id}.part").resolve()
            if not staging.is_relative_to(CUSTOM_NODES_DIR.resolve()):
                raise RuntimeError("The temporary custom node path is not safe.")
            shutil.rmtree(staging, ignore_errors=True)

            self.update(
                item,
                message=f"Cloning {item.name}...",
                percent=12,
            )
            returncode, output = await self._run_process(
                "git",
                "clone",
                "--filter=blob:none",
                "--single-branch",
                item.url,
                staging,
                timeout=600,
            )
            if returncode:
                raise RuntimeError(
                    f"Git could not clone this custom node: {output[-500:]}"
                )

            self.update(item, percent=74, message="Repository cloned.")
            requirements = staging / "requirements.txt"
            if requirements.is_file():
                self.update(
                    item,
                    status="installing",
                    message="Installing Python requirements...",
                    percent=82,
                )
                python = COMFYUI_VENV / "bin" / "python"
                if not python.exists():
                    python = Path(sys.executable)
                # Same three flags as the workflow installer, for the same reason: this
                # tab installs the same node packs. See _install_custom_node.
                returncode, output = await self._run_process(
                    python,
                    "-m",
                    "pip",
                    "install",
                    "--no-build-isolation",
                    "--timeout",
                    "15",
                    "--retries",
                    "3",
                    "-r",
                    requirements,
                    timeout=1800,
                )
                if returncode and needs_build_isolation(output):
                    print(
                        f"10sorLabs launcher: {item.name}: build backend missing; "
                        f"retrying with build isolation.",
                        flush=True,
                    )
                    returncode, output = await self._run_process(
                        python,
                        "-m",
                        "pip",
                        "install",
                        "--timeout",
                        "15",
                        "--retries",
                        "3",
                        "-r",
                        requirements,
                        timeout=1800,
                    )
                if returncode:
                    raise RuntimeError(
                        f"Custom node requirements failed: {output[-500:]}"
                    )
                self.update(item, percent=96, message="Requirements installed.")

            os.replace(staging, destination)
            staging = None
            self.update(
                item,
                status="complete",
                message="Custom node installed. Restart ComfyUI to load it.",
                percent=100,
                restart_required=True,
                completed_at=utc_now(),
            )
        except Exception as exc:
            if staging:
                shutil.rmtree(staging, ignore_errors=True)
            self.update(
                item,
                status="error",
                message="Custom node installation failed.",
                error=str(exc),
                percent=0,
                completed_at=utc_now(),
            )


@dataclass
class ComfyServiceState:
    status: str = "idle"
    message: str = "ComfyUI is running."
    error: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return asdict(self)


class ComfyServiceController:
    def __init__(self) -> None:
        self.state = ComfyServiceState()
        self.task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def update(self, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.state.updated_at = utc_now()

    async def start(self) -> dict[str, Any]:
        async with self.lock:
            if self.task and not self.task.done():
                return self.state.export()
            self.state = ComfyServiceState(
                status="restarting",
                message="Restarting ComfyUI…",
                started_at=utc_now(),
            )
            self.task = asyncio.create_task(self._restart())
            return self.state.export()

    async def wait(self) -> dict[str, Any]:
        task = self.task
        if task:
            await task
        if self.state.status == "error":
            raise RuntimeError(self.state.error or "ComfyUI restart failed.")
        return self.state.export()

    async def _is_ready(self, client: httpx.AsyncClient) -> bool:
        try:
            response = await client.get(f"{COMFYUI_LOCAL_URL}/system_stats")
            return response.status_code == 200
        except httpx.RequestError:
            return False

    async def _wait_for_manager(self, client: httpx.AsyncClient, bound: float) -> None:
        """Wait through a stock first start instead of turning it into a restart error."""
        started = time.monotonic()
        while True:
            try:
                response = await client.get(f"{COMFYUI_LOCAL_URL}/manager/version")
                if response.status_code == 200:
                    return
            except httpx.RequestError:
                pass

            elapsed = time.monotonic() - started
            if elapsed >= bound:
                raise RuntimeError(
                    "ComfyUI Manager did not become available before the restart "
                    f"(waited {elapsed:.0f}s)."
                )
            self.update(
                message=(
                    "Waiting for ComfyUI to finish starting before the automatic "
                    f"restart… {human_duration(elapsed)}"
                )
            )
            await asyncio.sleep(1)

    async def _restart(self) -> None:
        timeout = httpx.Timeout(connect=3, read=5, write=5, pool=3)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                bound = restart_timeout()
                await self._wait_for_manager(client, bound)

                try:
                    response = await client.post(
                        f"{COMFYUI_LOCAL_URL}/manager/reboot",
                        json={},
                    )
                    if response.status_code >= 400:
                        raise RuntimeError(
                            f"ComfyUI Manager rejected the restart (HTTP {response.status_code})."
                        )
                except httpx.RequestError:
                    # A successful reboot normally closes the current HTTP connection.
                    pass

                started = time.monotonic()
                saw_offline = False
                while time.monotonic() - started < bound:
                    await asyncio.sleep(1)
                    ready = await self._is_ready(client)
                    saw_offline = saw_offline or not ready
                    if ready and (saw_offline or time.monotonic() - started >= 4):
                        mark_comfy_restart_complete()
                        self.update(
                            status="ready",
                            message="ComfyUI restarted and is ready.",
                            error=None,
                            completed_at=utc_now(),
                        )
                        return
            # The elapsed time, not just the bound: a pod that waited 301s and one that
            # fell out of the loop early look identical otherwise.
            raise RuntimeError(
                f"ComfyUI did not come back within {bound:.0f}s "
                f"(waited {time.monotonic() - started:.0f}s)."
            )
        except Exception as exc:
            self.update(
                status="error",
                message="ComfyUI restart failed.",
                error=str(exc),
                completed_at=utc_now(),
            )


class JobController:
    def __init__(self) -> None:
        self.state = JobState(comfy_url=comfy_public_url())
        self.task: asyncio.Task[None] | None = None
        self.cancel_event = asyncio.Event()
        self.lock = asyncio.Lock()
        # sha256 -> other destinations claiming it, from shared_destinations().
        self.shared_destinations: dict[str, list[str]] = {}

    def update(self, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.state.updated_at = utc_now()

    def add_warning(self, warning: str) -> None:
        self.state.warnings.append(warning)
        self.state.updated_at = utc_now()

    async def start(
        self,
        workflow: dict[str, Any],
        shared: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        async with self.lock:
            if self.task and not self.task.done():
                raise HTTPException(status_code=409, detail="A workflow is already installing.")
            if workflow.get("disabled"):
                raise HTTPException(status_code=400, detail="This workflow is not available yet.")

            self.shared_destinations = shared or {}
            self.cancel_event = asyncio.Event()
            # A per-install fact, so it resets with the rest of them. files and nodes keep
            # accumulating on purpose - they are a log - but an update left standing would
            # be read as belonging to whichever workflow ran next, which is the same class
            # of bug as the byte counter a node install used to inherit from a finished
            # download.
            diagnostics.comfyui_update = None
            diagnostics.runtime_profile = None
            self.state = JobState(
                status="running",
                workflow_id=workflow["id"],
                title=workflow.get("title", workflow["id"]),
                stage="preparing",
                message="Preparing workflow…",
                comfy_url=comfy_public_url(),
                started_at=utc_now(),
            )
            self.task = asyncio.create_task(self._run(workflow))
            return self.state.export()

    async def cancel(self) -> dict[str, Any]:
        if self.task and not self.task.done():
            self.cancel_event.set()
            # Chunks were the only interruptible unit when this was written. A git or pip
            # step can be stopped outright now, so the message no longer promises a wait
            # that does not happen.
            self.update(message="Cancelling…")
        return self.state.export()

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise InstallCancelled()

    async def _run(self, workflow: dict[str, Any]) -> None:
        try:
            is_demo = bool(workflow.get("demo"))
            if is_demo:
                await self._run_demo(workflow)
            else:
                await self._install_workflow(workflow)
            if not is_demo:
                self.state.restart_required = True
                self.update(
                    stage="restarting",
                    message="Restarting ComfyUI to load the installed workflow…",
                    current_file=None,
                    percent=99,
                    bytes_per_second=0,
                )
                try:
                    await comfy_service_controller.start()
                    await comfy_service_controller.wait()
                    self.state.restart_required = False
                    self.state.comfy_restarted = True
                except Exception as exc:
                    self.add_warning(f"Automatic ComfyUI restart: {exc}")
            warning_count = len(self.state.warnings)
            incomplete = warning_count > 0
            self.update(
                status="incomplete" if incomplete else "complete",
                stage="incomplete" if incomplete else "complete",
                message=(
                    f"Setup is incomplete: {warning_count} required "
                    f"{'step failed' if warning_count == 1 else 'steps failed'}. "
                    "Review the details below, then retry."
                    if incomplete
                    else (
                        "Workflow ready. ComfyUI restarted automatically."
                        if self.state.comfy_restarted
                        else "Workflow ready."
                    )
                ),
                current_file=None,
                file_downloaded_bytes=self.state.file_total_bytes,
                percent=100,
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except InstallCancelled:
            # Every cancel leaves through here, whether it was caught in the download loop,
            # inside a placement copy on a worker thread, or between files. The record for
            # whatever was in flight has to be closed on the way past: left open it outlives
            # the install and is filed by the next one. See cancel_in_flight.
            diagnostics.cancel_in_flight()
            self.update(
                status="cancelled",
                stage="cancelled",
                message="Installation cancelled. Partial downloads can resume later.",
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except Exception as exc:
            self.update(
                status="error",
                stage="error",
                message="The workflow could not be installed.",
                error=str(exc),
                bytes_per_second=0,
                completed_at=utc_now(),
            )

    async def _run_demo(self, workflow: dict[str, Any]) -> None:
        duration = float(
            os.getenv(
                "DEMO_DURATION_OVERRIDE",
                workflow.get("demo_seconds", 6),
            )
        )
        duration = max(0.1, duration)
        total = int(workflow.get("demo_bytes", 64 * 1024 * 1024))
        steps = max(10, int(duration * 10))
        started = time.monotonic()
        self.update(
            stage="downloading",
            message="Testing the download engine…",
            current_file="placeholder-model.safetensors",
            file_index=1,
            file_count=1,
            total_bytes=total,
            file_total_bytes=total,
        )
        for step in range(steps + 1):
            self.check_cancelled()
            fraction = step / steps
            downloaded = int(total * fraction)
            elapsed = max(time.monotonic() - started, 0.01)
            self.update(
                downloaded_bytes=downloaded,
                file_downloaded_bytes=downloaded,
                bytes_per_second=downloaded / elapsed,
                percent=fraction * 100,
            )
            await asyncio.sleep(duration / steps)

    async def _wait_for_comfyui(self) -> None:
        timeout = comfy_ready_timeout()
        started = time.monotonic()
        request_timeout = httpx.Timeout(connect=2, read=5, write=5, pool=2)
        async with httpx.AsyncClient(timeout=request_timeout) as client:
            while True:
                self.check_cancelled()
                if COMFYUI_DIR.exists():
                    try:
                        response = await client.get(f"{COMFYUI_LOCAL_URL}/system_stats")
                        if response.status_code == 200:
                            return
                    except httpx.RequestError:
                        pass

                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    raise RuntimeError(
                        "Stock ComfyUI did not finish first-time setup "
                        f"within {timeout:.0f}s (waited {elapsed:.0f}s)."
                    )
                self.update(
                    stage="preparing",
                    message=(
                        "Waiting for stock ComfyUI to finish first-time setup… "
                        f"{human_duration(elapsed)}"
                    ),
                )
                await asyncio.sleep(1)

    async def _git_head_sha(self) -> str:
        """The commit ComfyUI is checked out at, or "" if that cannot be established.

        RuntimeError only, and deliberately never a bare Exception: _run_process is about
        to gain an InstallCancelled for a cancel pressed mid-command, and swallowing that
        here would return "" and let the install carry on as though nobody had pressed
        anything. That bug would be invisible until the day it lands.
        """
        try:
            returncode, output = await self._run_process(
                "git", "-C", COMFYUI_DIR, "rev-parse", "HEAD", timeout=60
            )
        except RuntimeError:
            return ""
        if returncode:
            return ""
        # Lowered rather than relying on git emitting lowercase: a comparison that depends
        # on that without saying so is a comment waiting to be wrong.
        candidate = output.strip().lower()
        return candidate if _ONLY_A_SHA.fullmatch(candidate) else ""

    async def _remote_master_sha(self) -> str:
        """What master is at upstream, or "" if that cannot be established.

        Asks COMFYUI_UPSTREAM directly and never consults `origin`, which is what makes
        this answer correct whatever a pod's remote happens to be pointed at - and what
        lets it run before the set-url below.

        30s rather than the 600 the real git commands get: GitHub answers this in under
        two seconds, and on a pod with no network a shorter wait reaches the fetch's real
        error sooner. Timing out here costs nothing but the shortcut.
        """
        try:
            returncode, output = await self._run_process(
                "git", "ls-remote", COMFYUI_UPSTREAM, "master", timeout=30
            )
        except RuntimeError:
            return ""
        if returncode:
            return ""
        lines = output.strip().splitlines()
        candidate = lines[0].split("\t", 1)[0].strip().lower() if lines else ""
        return candidate if _ONLY_A_SHA.fullmatch(candidate) else ""

    async def _update_comfyui(self, *, force: bool = False) -> None:
        # First, above the probes. rev-parse on a missing repository fails, _git_head_sha
        # swallows that into "", and the user would get a confusing downstream failure
        # instead of this accurate one.
        git_directory = COMFYUI_DIR / ".git"
        requirements = COMFYUI_DIR / "requirements.txt"
        if not git_directory.is_dir():
            raise RuntimeError(
                "ComfyUI cannot be updated because its Git repository was not found."
            )

        started = time.monotonic()
        phase = {"text": "checking the installed version"}
        fetch_seconds = 0.0
        reset_seconds = 0.0
        requirements_seconds = 0.0
        skipped = False
        reason: str | None = None
        error: str | None = None
        finished_message = "ComfyUI is up to date."

        def rendered() -> str:
            return (
                f"Updating ComfyUI — {phase['text']}, "
                f"{human_duration(time.monotonic() - started)}"
            )

        def publish() -> None:
            """Put the running update where /api/diagnostics/report can see it.

            Reads the step timings out of the enclosing scope, so it always carries
            whichever of them have been assigned by now. Cannot raise, for the same reason
            the call in the finally cannot: it runs from a ticker task whose exception
            nobody is waiting on.
            """
            diagnostics.record_comfyui_update(
                workflow_id=self.state.workflow_id,
                in_flight=True,
                phase=phase["text"],
                fetch_seconds=fetch_seconds,
                reset_seconds=reset_seconds,
                requirements_seconds=requirements_seconds,
                total_seconds=time.monotonic() - started,
            )

        def step(phrase: str) -> None:
            phase["text"] = phrase
            self.update(message=rendered())
            publish()

        self.update(
            stage="updating",
            message=rendered(),
            bytes_per_second=0,
            # Set once and never advanced anywhere in this method. The download phase that
            # follows computes percent from its own file counter, which starts near zero,
            # so any number claimed here would be handed straight back - and a bar that
            # goes backwards is a bug this file already guards against in the aria2c
            # poller. The elapsed clock in the message does the liveness work instead.
            percent=0,
            # Defensive, not a repair: start() builds a fresh JobState and both fields
            # default to 0, so nothing can reach this phase from a previous install. The
            # node phase needed its own zeroing for a real reason - it inherits a finished
            # download's totals through the same JobState, within one install. There is no
            # such path into here.
            file_downloaded_bytes=0,
            file_total_bytes=0,
        )

        async def tick() -> None:
            while True:
                await asyncio.sleep(1)
                self.update(message=rendered())
                # So the elapsed figure in the report is never more than a second behind
                # the one on the panel. A customer reads both and compares them.
                publish()

        ticker = asyncio.create_task(tick())
        # Before the first step, so an update that stalls in its opening git call is still
        # a section in the report rather than an absence.
        publish()
        try:
            # One local call and one network round trip, both under a second in the normal
            # case. If master has not moved past what this pod already has, the fetch, the
            # reset and the pip install are all work with no output - and the pip install
            # alone measures about two minutes on a pod. Compared against the remote rather
            # than assumed: the base image's ComfyUI is usually current, but "usually" is
            # not something to build a skip on.
            #
            # Skipping pip is safe here, and only here. ComfyUI's requirements.txt can only
            # change when its commit changes, so if HEAD has not moved then the
            # requirements installed for that HEAD - by the base image - are still the
            # right ones. Do not restore an unconditional pip call without moving that
            # invariant with it.
            self.check_cancelled()
            head_before = await self._git_head_sha()
            baked_ref = os.getenv("BAKED_COMFYUI_REF", "").strip().lower()
            if (
                not force
                and head_before
                and _ONLY_A_SHA.fullmatch(baked_ref)
                and head_before == baked_ref
            ):
                # This commit and its requirements were installed together while the image
                # was built. A moving upstream master is not a reason to mutate a rented pod
                # in the middle of a one-click template install. The explicit Force update
                # path bypasses this branch and remains available to advanced users.
                skipped = True
                reason = "image-pinned"
                finished_message = "The tested ComfyUI runtime is already ready."
                return
            step("checking for a newer version")
            self.check_cancelled()
            remote_head = "" if force else await self._remote_master_sha()
            if not force and head_before and remote_head and head_before == remote_head:
                # Returns before set-url, so a pod whose origin points at a fork keeps that
                # configuration. Deliberate and harmless: _remote_master_sha asks upstream
                # directly and never reads origin, so this comparison is correct whatever
                # origin says. Hoisting set-url above this check gives the whole saving
                # back for nothing.
                skipped = True
                reason = "already-up-to-date"
                finished_message = "ComfyUI is already up to date."
                return

            self.check_cancelled()
            step("configuring the official repository")
            returncode, output = await self._run_process(
                "git",
                "-C",
                COMFYUI_DIR,
                "remote",
                "set-url",
                "origin",
                COMFYUI_UPSTREAM,
                timeout=600,
            )
            if returncode:
                raise RuntimeError(f"ComfyUI update failed: {output[-500:]}")

            # fetch and reset are run and timed one at a time rather than through a generic
            # loop: the diagnostics record reports them separately, and a loop has nothing
            # to attribute a duration to. set-url is not timed - it is instant and local.
            self.check_cancelled()
            step("downloading the latest version")
            fetch_started = time.monotonic()
            returncode, output = await self._run_process(
                "git",
                "-C",
                COMFYUI_DIR,
                "fetch",
                "--prune",
                "origin",
                "master",
                timeout=600,
            )
            fetch_seconds = time.monotonic() - fetch_started
            if returncode:
                raise RuntimeError(f"ComfyUI update failed: {output[-500:]}")

            self.check_cancelled()
            step("installing the latest version")
            reset_started = time.monotonic()
            returncode, output = await self._run_process(
                "git",
                "-C",
                COMFYUI_DIR,
                "reset",
                "--hard",
                "origin/master",
                timeout=600,
            )
            reset_seconds = time.monotonic() - reset_started
            if returncode:
                raise RuntimeError(f"ComfyUI update failed: {output[-500:]}")

            if not requirements.is_file():
                raise RuntimeError(
                    "ComfyUI requirements.txt was not found after the update."
                )

            self.check_cancelled()
            head_after = await self._git_head_sha()
            if not force and head_before and head_after and head_before == head_after:
                # The same invariant as the shortcut above, for the case where it could not
                # be taken - a failed ls-remote, say. The reset moved nothing, so the
                # requirements for this commit are already the ones installed.
                skipped = True
                reason = "head-unchanged"
                finished_message = "ComfyUI was already at the latest version."
                return

            step("installing requirements")
            python = COMFYUI_VENV / "bin" / "python"
            if not python.exists():
                python = Path(sys.executable)
            # No --no-build-isolation here. ComfyUI's own requirements are all wheels, there
            # is no measured problem on this path, and an unmeasured change is how this class
            # of bug starts. The two network flags carry no such risk and are worth having.
            requirements_started = time.monotonic()
            pip_args: list[str | Path] = [
                python,
                "-m",
                "pip",
                "install",
                "--timeout",
                "15",
                "--retries",
                "3",
            ]
            if force:
                # The sidebar action is deliberately stronger than a workflow update:
                # even an unchanged ComfyUI checkout must reconcile every dependency.
                # --upgrade keeps packages within ComfyUI's current requirements while
                # replacing older compatible versions left in a long-running pod.
                pip_args.append("--upgrade")
            pip_args.extend(("-r", requirements))
            returncode, output = await self._run_process(
                *pip_args,
                timeout=1800,
            )
            requirements_seconds = time.monotonic() - requirements_started
            if returncode:
                raise RuntimeError(f"ComfyUI requirements failed: {output[-500:]}")
        except Exception as exc:
            # `or` the class name, because str(InstallCancelled()) is "" - and an empty
            # string is falsy, so the recorder would store error: null and this cancelled
            # update would read back as a clean, unskipped success.
            error = str(exc) or exc.__class__.__name__
            raise
        finally:
            # Ticker first, then the record, then the message. A tick that fired after the
            # message would overwrite it, and the record has to be taken on the raising
            # path too - which is why record_comfyui_update cannot itself raise.
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)
            total_seconds = time.monotonic() - started
            diagnostics.record_comfyui_update(
                workflow_id=self.state.workflow_id,
                skipped=skipped,
                reason=reason,
                fetch_seconds=fetch_seconds,
                reset_seconds=reset_seconds,
                requirements_seconds=requirements_seconds,
                total_seconds=total_seconds,
                error=error,
            )
            phases = []
            if reason == "image-pinned":
                phases.append("tested image runtime already ready; no live update needed")
            elif reason == "already-up-to-date":
                phases.append("already up to date; nothing fetched, reset or installed")
            elif reason == "head-unchanged":
                phases.append("reset moved nothing; requirements install skipped")
            if fetch_seconds:
                phases.append(f"fetched in {fetch_seconds:.1f}s")
            if reset_seconds:
                phases.append(f"reset in {reset_seconds:.1f}s")
            if requirements_seconds:
                phases.append(f"requirements in {requirements_seconds:.1f}s")
            if error is not None:
                phases.append("failed")
            print(
                "10sorLabs launcher: ComfyUI update: "
                + "".join(f"{phrase}, " for phrase in phases)
                + f"total {total_seconds:.1f}s",
                flush=True,
            )
            if error is None:
                self.update(
                    stage="updating", message=finished_message, bytes_per_second=0
                )

    async def _configure_manager_security(self, level: str) -> None:
        if level != MINIMAX_H3_MANAGER_SECURITY_LEVEL:
            raise RuntimeError(f"Unsupported ComfyUI-Manager security level: {level}")
        self.update(
            stage="updating",
            message="Configuring ComfyUI-Manager security for MiniMax H3 V2…",
            bytes_per_second=0,
        )
        config_path = COMFYUI_DIR / "user" / "__manager" / "config.ini"
        previous = await asyncio.to_thread(
            set_manager_security_level,
            config_path,
            level,
        )
        print(
            "10sorLabs launcher: ComfyUI-Manager security level changed "
            f"from {previous!r} to {level!r}.",
            flush=True,
        )
        self.update(message="ComfyUI-Manager security configured; continuing setup…")

    async def _install_workflow(self, workflow: dict[str, Any]) -> None:
        await self._wait_for_comfyui()
        files = workflow.get("files", [])
        nodes = workflow.get("custom_nodes", [])
        model_links = workflow.get("model_links", [])
        runtime_profile = str(workflow.get("runtime_profile", "")).strip()
        manager_security_level = str(
            workflow.get("manager_security_level", "")
        ).strip()
        should_update_comfyui = bool(workflow.get("update_comfyui"))
        # Older remote catalogs may already expose this tile without its new profile.
        # The tile id is first-party and fixed, so keep every required bootstrap step
        # attached while a pod is between the launcher update and a catalog refresh.
        workflow_id = workflow.get("id")
        if workflow_id in {"minimax-h3-v2", "h3-motion-control"}:
            runtime_profile = runtime_profile or MINIMAX_H3_CU130_PROFILE
            should_update_comfyui = True
        if workflow_id == "minimax-h3-v2":
            manager_security_level = (
                manager_security_level or MINIMAX_H3_MANAGER_SECURITY_LEVEL
            )
        if (
            not files
            and not nodes
            and not should_update_comfyui
            and not runtime_profile
            and not manager_security_level
        ):
            raise RuntimeError(
                "This workflow does not define files, custom nodes, runtime setup or updates."
            )

        if should_update_comfyui:
            await self._update_comfyui()
        if manager_security_level:
            await self._configure_manager_security(manager_security_level)

        known_total = sum(
            max(0, int(file_spec.get("size_bytes", 0))) for file_spec in files
        )
        completed_bytes = 0
        download_ceiling = 88 if nodes else 99
        self.update(
            stage="downloading",
            message="Downloading workflow files…",
            file_count=len(files),
            total_bytes=known_total,
        )

        timeout = httpx.Timeout(connect=30, read=None, write=30, pool=30)
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
            for index, file_spec in enumerate(files):
                self.check_cancelled()
                name = str(
                    file_spec.get("name")
                    or Path(str(file_spec.get("destination", "file"))).name
                )
                try:
                    downloaded = await self._download_file(
                        client,
                        file_spec,
                        index,
                        len(files),
                        completed_bytes,
                        known_total,
                        download_ceiling,
                    )
                    completed_bytes += downloaded
                except InstallCancelled:
                    raise
                except Exception as exc:
                    # The record for this file is still open. Close it here rather than
                    # inside _download_file: a failure can leave from any of a dozen
                    # points in there, and a try/finally around the whole transfer would
                    # reindent 150 lines to catch what this one line already catches.
                    diagnostics.fail_in_flight(str(exc))
                    self.add_warning(f"{name}: {exc}")
                    self.update(
                        message=f"{name} failed — skipped; continuing setup…",
                        percent=((index + 1) / max(len(files), 1)) * download_ceiling,
                        bytes_per_second=0,
                    )

        if nodes:
            await self._install_custom_nodes(nodes)
        if model_links:
            self.update(stage="installing", percent=98, message="Linking workflow models…")
            await self._apply_model_links(model_links)
        if runtime_profile:
            await self._install_runtime_profile(runtime_profile)

    async def _download_file(
        self,
        client: httpx.AsyncClient,
        file_spec: dict[str, Any],
        index: int,
        file_count: int,
        completed_bytes: int,
        known_total: int,
        download_ceiling: float,
    ) -> int:
        name = str(file_spec.get("name") or Path(file_spec["destination"]).name)
        destination = safe_destination(str(file_spec["destination"]))
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_size = max(0, int(file_spec.get("size_bytes", 0)))
        expected_sha = str(file_spec.get("sha256", "")).lower().strip()
        file_started = time.monotonic()
        source_url = str(file_spec.get("url", ""))

        if destination.exists() and destination.stat().st_size > 0:
            size_matches = not expected_size or destination.stat().st_size == expected_size
            verify_started = time.monotonic()
            # expected_sha, deliberately, and not the enforced_sha computed further down.
            # That costs a full re-hash of every finished file on every later attempt:
            # cancel a Dataset Generator install after the 28 GB file, press the tile
            # again, and it is read end to end before anything else happens - about thirty
            # seconds on a local Volume disk, minutes on a Network volume.
            #
            # It stands because this is the last safety net and its threat model is not
            # the download-time one. should_verify_digest skips the digest for R2-mirrored
            # files because aria2c has just measured those bytes; here the file was
            # written by some earlier run, possibly one that ended uncleanly, and nothing
            # in this process has ever seen it. copy_into_place fsyncs before os.replace
            # and writes through a .placing sidecar, which is a real argument for trusting
            # it - but it is an argument about our own writes, not about whatever is on
            # the volume when we arrive.
            hash_matches = (
                not expected_sha
                or await asyncio.to_thread(
                    file_sha256,
                    destination,
                    self._hash_progress(name, expected_size),
                )
                == expected_sha
            )
            verify_seconds = time.monotonic() - verify_started
            if size_matches and hash_matches:
                completed = destination.stat().st_size
                fraction = (index + 1) / max(file_count, 1)
                self.update(
                    current_file=name,
                    file_index=index + 1,
                    file_downloaded_bytes=completed,
                    file_total_bytes=completed,
                    downloaded_bytes=completed_bytes + completed,
                    percent=fraction * download_ceiling,
                    message=f"{name} already exists — skipped.",
                )
                diagnostics.record_skipped_file(
                    name=name,
                    url=source_url,
                    size_bytes=completed,
                    verify_seconds=verify_seconds,
                )
                self._log_file_timing(
                    name,
                    source_url,
                    [
                        "already present",
                        transfer_phrase("verified", completed, verify_seconds),
                    ],
                    time.monotonic() - file_started,
                )
                return completed

        partial = destination.with_name(destination.name + ".part")

        # The same file can be listed under two destinations, so a second workflow
        # would otherwise re-download gigabytes that are already on disk. Ahead of
        # tokenized_request, so a linkable file needs no token at all.
        twin = self._existing_twin(expected_sha, expected_size, destination)
        if twin is not None:
            self.update(
                stage="downloading",
                message=f"Linking {name} from {twin.name}…",
                current_file=name,
                file_index=index + 1,
                file_downloaded_bytes=0,
                file_total_bytes=expected_size,
                bytes_per_second=0,
            )
            link_started = time.monotonic()
            if await asyncio.to_thread(link_or_copy, twin, partial):
                link_seconds = time.monotonic() - link_started
                verify_started = time.monotonic()
                try:
                    # A twin is already on the volume and link_or_copy hardlinks it, so
                    # this partial is destination-adjacent and the placement is a rename.
                    completed, _ = await self._verify_and_place(
                        partial, destination, expected_size, expected_sha, name
                    )
                except RuntimeError as exc:
                    # A twin that does not verify is worth no more than no twin. Clear
                    # it so the httpx branch cannot resume from a wrong-length .part.
                    print(
                        f"10sorLabs launcher: {name} could not be linked from "
                        f"{twin} ({exc}); downloading it instead.",
                        flush=True,
                    )
                    partial.unlink(missing_ok=True)
                else:
                    print(
                        f"10sorLabs launcher: {name} linked from {twin} "
                        f"instead of downloading it again.",
                        flush=True,
                    )
                    fraction = (index + 1) / max(file_count, 1)
                    self.update(
                        current_file=name,
                        file_index=index + 1,
                        file_downloaded_bytes=completed,
                        file_total_bytes=completed,
                        downloaded_bytes=completed_bytes + completed,
                        percent=fraction * download_ceiling,
                        bytes_per_second=0,
                        message=f"{name} linked from {twin.parent.name} — not downloaded again.",
                    )
                    self._log_file_timing(
                        name,
                        source_url,
                        [
                            f"linked from {twin.parent.name} in {link_seconds:.1f}s",
                            transfer_phrase(
                                "verified",
                                completed,
                                time.monotonic() - verify_started,
                            ),
                        ],
                        time.monotonic() - file_started,
                    )
                    return completed
            else:
                print(
                    f"10sorLabs launcher: could not link {name} from {twin}; "
                    f"downloading it instead.",
                    flush=True,
                )

        url, headers = tokenized_request(file_spec)

        # Never open more than one connection to a file that did not opt in:
        # HuggingFace answers parallel range requests with 403 and collapses to
        # ~394 KiB/s, which is worse than a single stream. `is True` rather than
        # bool(): a catalog carrying "parallel": "false" would otherwise be truthy.
        # Authenticated files stay on httpx as well — credentials passed to aria2c
        # would be visible in the process argv.
        auth = file_spec.get("auth", "none")
        use_aria2 = (
            file_spec.get("parallel") is True
            and auth in (None, "", "none")
            and ARIA2C_PATH is not None
        )

        # Only the aria2c path pays for the digest. aria2c's --checksum is not
        # incremental for an HTTP download - it makes a second full pass over the
        # finished file - and on MooseFS that read-back measured 4m41s against 3.75s for
        # the download itself. The httpx path hashes the bytes as they stream past and
        # hands the digest to _verify_and_place, so verification there is already free
        # and stays on whatever the catalog says.
        #
        # This has to reach _verify_and_place too, not just the aria2c argv: that call
        # takes verified_externally from _download_with_aria2c's return, so dropping only
        # the flag would leave expected_sha set with verified_externally False and hash
        # the file in Python instead - the same read-back, slower.
        enforced_sha = (
            expected_sha
            if (not use_aria2 or should_verify_digest(file_spec, expected_size))
            else ""
        )

        # Download to container disk where writes are cheap, then place the finished file
        # with one sequential copy. Measured on a pod, same URL and same binary: 460 MB/s
        # to /root against 26 MB/s to /workspace, and 24 MB/s there on a single connection
        # too - so this is the destination, not the number of writers. Applies to the
        # httpx branch as well for that reason: one connection is what it already uses.
        #
        # Below the twin branch on purpose. A twin is already on the volume and
        # link_or_copy hardlinks it, so routing that through scratch would turn a free
        # hardlink into a full copy.
        staged_partial = scratch_partial_for(destination, expected_size)
        if staged_partial is not None:
            root = staged_partial.parent
            print(
                f"10sorLabs launcher: {name}: staging on {root} "
                f"({human_bytes(shutil.disk_usage(root).free)} free)",
                flush=True,
            )
            partial = staged_partial
        elif scratch_dir() is not None and expected_size > 0:
            # Only the free-space branch is worth a line. No scratch device at all is a
            # property of the pod, already logged once at resolution.
            root = scratch_dir()
            margin = max(2 * 1024**3, expected_size // 10)
            print(
                f"10sorLabs launcher: {name}: not staging - "
                f"{human_bytes(shutil.disk_usage(root).free)} free on {root}, needs "
                f"{human_bytes(expected_size)} + {human_bytes(margin)} margin. "
                f"Expect ~25 MB/s to the network volume; a larger container disk is the "
                f"fix.",
                flush=True,
            )

        # Bound in one branch each, read by the shared epilogue below.
        verified_externally = False
        inline_digest: str | None = None
        fetch_phrase = ""
        transferred = 0

        sampler = RateSampler()
        record = diagnostics.begin_file(
            name=name,
            # The hostname is taken inside; the URL itself is presigned and never stored.
            url=source_url,
            size_bytes=expected_size,
            transport="aria2c" if use_aria2 else "httpx",
            staging=(
                "container-disk" if staged_partial is not None else "beside-destination"
            ),
            sampler=sampler,
        )

        if use_aria2:
            self.check_cancelled()
            control = partial.with_name(partial.name + ".aria2")
            if partial.exists() and not control.exists():
                # aria2c only resumes a .part it wrote and can verify against its own
                # control file. Without one this came from the httpx path or a crash.
                partial.unlink(missing_ok=True)
            # Same units as the poller: a resumed .part is sparse, so measuring the
            # baseline as an extent here would make the first speed reading negative.
            measured = written_bytes(partial)
            if measured is None:
                # This volume derives st_blocks from length, so there is no block count
                # to baseline against. Take st_size instead - and note that the phrase
                # below then subtracts one extent from another, which on a resume reports
                # near zero rather than the whole file. That understates; using 0 here
                # would report a resumed file's entire extent as fetched this session,
                # and the line right below is what people read while debugging exactly
                # this. Overstating it is the one thing it must not do.
                start_size = partial.stat().st_size if partial.exists() else 0
            else:
                start_size = measured

            self.update(
                stage="downloading",
                message=f"Downloading {name}…",
                current_file=name,
                file_index=index + 1,
                # Zeroed when the volume cannot be measured, so the panel does not flash
                # a resumed file's extent as though it were progress before the first
                # poll tick corrects it. app.js hides the byte line when both are 0.
                file_downloaded_bytes=0 if measured is None else start_size,
                file_total_bytes=0 if measured is None else expected_size,
            )
            record["progress_measurable"] = measured is not None
            fetch_started = time.monotonic()
            verified_externally = await self._download_with_aria2c(
                url,
                partial,
                name,
                index,
                file_count,
                completed_bytes,
                known_total,
                download_ceiling,
                expected_size,
                start_size,
                enforced_sha,
                sampler=sampler,
            )
            fetch_seconds = time.monotonic() - fetch_started
            # Same units as start_size, so a resumed file reports only the new bytes.
            fetched = written_bytes(partial)
            if fetched is None:
                # Both ends of the subtraction from st_size, per start_size above. A
                # finished file's extent is exactly its length on any filesystem, so on
                # the common case - a download that did not resume - this is exact.
                fetched = partial.stat().st_size if partial.exists() else 0
            transferred = max(0, fetched - start_size)
            fetch_phrase = transfer_phrase("aria2c", transferred, fetch_seconds)
        else:
            control = partial.with_name(partial.name + ".aria2")
            if control.exists():
                # This .part belongs to aria2c, and with --file-allocation=none its
                # st_size is the full file length while most of it is holes. Resuming
                # from it would send a Range past the real data and hash a file that is
                # mostly zeroes, so it goes and this path starts clean.
                partial.unlink(missing_ok=True)
                control.unlink(missing_ok=True)
            # Deliberately st_size, not written_bytes(): this is a byte offset for a
            # Range header, and blocks are not an offset. The guard above is what makes
            # extent and bytes written the same number here.
            partial_size = partial.stat().st_size if partial.exists() else 0
            if partial_size:
                headers["Range"] = f"bytes={partial_size}-"

            self.update(
                stage="downloading",
                message=f"Downloading {name}…",
                current_file=name,
                file_index=index + 1,
                file_downloaded_bytes=partial_size,
                file_total_bytes=expected_size,
            )

            started = time.monotonic()
            request_started_at = partial_size
            # started still times the whole transfer for the log line below; this is only
            # what the panel shows, and it must not keep averaging over a stalled tail.
            rate = RateWindow()
            try:
                async with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in {401, 403}:
                        raise RuntimeError(
                            f"Access denied while downloading {name}. Check the required token."
                        )
                    if response.is_error:
                        raise RuntimeError(
                            f"Download failed for {name} (HTTP {response.status_code})."
                        )

                    resumed = response.status_code == 206 and partial_size > 0
                    mode = "ab" if resumed else "wb"
                    if not resumed:
                        partial_size = 0
                        request_started_at = 0

                    # Hash as the bytes stream past rather than reading the finished
                    # file back. Seeded only here, never before the request: a server
                    # that ignores Range answers 200 and the write below truncates, so
                    # seeding earlier would digest bytes that never reach the file.
                    hasher = hashlib.sha256() if expected_sha else None
                    if hasher is not None and resumed:
                        await asyncio.to_thread(
                            seed_hash_from_partial, hasher, partial, partial_size
                        )

                    response_length = int(response.headers.get("content-length", "0") or 0)
                    file_total = expected_size or (partial_size + response_length)
                    current = partial_size
                    # Seeded here rather than beside the constructor: partial_size is
                    # reset to 0 just above when the server ignored our Range, and a
                    # baseline taken before that would read as negative progress.
                    rate.add(time.monotonic(), current)

                    with partial.open(mode) as handle:
                        async for chunk in response.aiter_bytes(1024 * 1024):
                            self.check_cancelled()
                            handle.write(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                            current += len(chunk)
                            speed = rate.add(time.monotonic(), current)
                            file_fraction = current / file_total if file_total else 0
                            overall_fraction = (
                                (index + file_fraction) / max(file_count, 1)
                            )
                            aggregate = completed_bytes + current
                            self.update(
                                file_downloaded_bytes=current,
                                file_total_bytes=file_total,
                                downloaded_bytes=aggregate,
                                total_bytes=known_total or file_total,
                                bytes_per_second=speed,
                                percent=overall_fraction * download_ceiling,
                            )
            except httpx.RequestError as exc:
                raise RuntimeError(
                    f"Network error while downloading {name} ({type(exc).__name__})."
                ) from None

            inline_digest = hasher.hexdigest() if hasher is not None else None
            fetch_seconds = time.monotonic() - started
            transferred = max(0, current - request_started_at)
            fetch_phrase = transfer_phrase(
                "downloaded",
                transferred,
                fetch_seconds,
                note="hashed inline" if inline_digest is not None else "",
            )

        verify_started = time.monotonic()
        completed, place_seconds = await self._verify_and_place(
            partial,
            destination,
            expected_size,
            enforced_sha,
            name,
            digest=None if use_aria2 else inline_digest,
            verified_externally=verified_externally,
        )
        # The placement copy is inside the same window, so take it back out or the
        # verification figure absorbs it and the split stops meaning anything.
        verify_seconds = time.monotonic() - verify_started - place_seconds

        phases = [fetch_phrase]
        if verified_externally:
            phases.append("verified inline by aria2c")
        elif use_aria2 and expected_sha and not enforced_sha:
            # Say it out loud. A digest that stops running and logs nothing is
            # indistinguishable from one that silently broke.
            phases.append("digest skipped (catalog verify: false); length checked")
        elif expected_sha and inline_digest is None:
            # aria2c refused --checksum, so this fell back to a second pass. That is
            # the case the timing split is here to make visible.
            phases.append(transfer_phrase("verified", completed, verify_seconds))
        if place_seconds:
            # The whole justification for staging is that this number is large. Print it
            # on its own: if it comes back near the volume's own ~25 MB/s, staging bought
            # nothing and this change should be reverted rather than tuned.
            phases.append(transfer_phrase("placed", completed, place_seconds))
        self._log_file_timing(
            name, source_url, phases, time.monotonic() - file_started
        )

        record["bytes_transferred"] = transferred
        record["digest"] = (
            "aria2c-inline"
            if verified_externally
            else "skipped-length-only"
            if not enforced_sha
            # Not "second-pass" for the httpx path: it hashed the bytes as they streamed
            # past, and "second pass" is a specific measured thing in this codebase - the
            # 4m41s read-back. Mislabelling it here would mislead exactly the person
            # reading this to find where the time went.
            else "python-inline"
            if inline_digest is not None
            else "python-second-pass"
        )
        record["fetch_seconds"] = round(fetch_seconds, 1)
        record["verify_seconds"] = round(verify_seconds, 1)
        record["place_seconds"] = round(place_seconds, 1)
        record["total_seconds"] = round(time.monotonic() - file_started, 1)
        record["average_bytes_per_second"] = round(
            transferred / fetch_seconds if fetch_seconds > 0.001 else 0.0, 1
        )
        diagnostics.finish_file(record)
        return completed

    def _existing_twin(
        self,
        expected_sha: str,
        expected_size: int,
        destination: Path,
    ) -> Path | None:
        """Another destination for the same sha256 that is already on disk, or None.

        Requires a known size: without one there is nothing cheap to check before
        committing to a copy, so it is safer to download.
        """
        if not expected_sha or not expected_size:
            return None
        for relative in self.shared_destinations.get(expected_sha.lower().strip(), ()):
            try:
                candidate = safe_destination(relative)
            except RuntimeError:
                continue
            if candidate == destination:
                continue
            try:
                if candidate.is_file() and candidate.stat().st_size == expected_size:
                    return candidate
            except OSError:
                continue
        return None

    def _log_file_timing(
        self,
        name: str,
        url: str,
        phases: list[str],
        total_seconds: float,
    ) -> None:
        """One permanent line per file: where it came from, and where the time went.

        Every performance question about this launcher so far has been answered by
        guessing from file mtimes, twice wrongly. The host is the raw hostname rather
        than a hand-written "r2"/"huggingface" label, so a silent fallback shows up as
        the hostname changing.
        """
        host = (urlsplit(url).hostname or "unknown").lower()
        print(
            f"10sorLabs launcher: {name} [{host}]: "
            + ", ".join(phase for phase in phases if phase)
            + f", total {total_seconds:.1f}s",
            flush=True,
        )

    def _hash_progress(self, name: str, total: int) -> Any:
        """A file_sha256 callback that keeps the panel moving during a long hash.

        Called from an asyncio.to_thread worker. update() is plain setattr plus a
        timestamp with no lock, so the worst a concurrent status poll can see is a
        snapshot mixing two ticks - fine for a progress display.
        """
        last = 0.0

        def report(done: int) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last < 0.25:
                return
            last = now
            percent = (done / total * 100) if total else 0
            self.update(
                stage="verifying",
                message=f"Verifying {name}… {percent:.0f}%",
                bytes_per_second=0,
            )

        return report

    def _place_progress(self, name: str, total: int) -> Any:
        """The same idea as _hash_progress, for the copy onto the models volume.

        A staged file has to be copied across devices, and at 540 MB/s that is twelve
        seconds of silence on a 6 GB file and a minute on a 20 GB one. Leaving the panel
        frozen through it is the mistake already made once with the checksum pass.
        """
        last = 0.0
        rate = RateWindow()

        def report(done: int) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last < 0.25:
                return
            last = now
            percent = (done / total * 100) if total else 0
            self.update(
                stage="installing",
                message=f"Placing {name}… {percent:.0f}%",
                file_downloaded_bytes=done,
                bytes_per_second=rate.add(now, done),
            )

        return report

    async def _verify_and_place(
        self,
        partial: Path,
        destination: Path,
        expected_size: int,
        expected_sha: str,
        name: str,
        digest: str | None = None,
        verified_externally: bool = False,
    ) -> tuple[int, float]:
        """Size, checksum, place. Shared by the download and link paths alike.

        Returns (byte count, placement seconds). The second element is only non-zero when
        the file had to be copied across devices; callers use the first as the size.

        The checksum can arrive three ways: already confirmed by aria2c as it wrote,
        supplied as a digest computed from the bytes as they streamed past, or - for a
        file that was written earlier and has settled - read back and hashed here.
        """
        # Deliberately st_size, not written_bytes(): a finished file's extent is exactly
        # its size, while blocks are rounded up and would fail this on every file.
        if expected_size and partial.stat().st_size != expected_size:
            raise RuntimeError(
                f"{name} has the wrong size after download; it was left as a .part file."
            )
        if expected_sha and not verified_externally:
            if digest is None:
                # The panel styles this stage distinctly; it is not a download.
                self.update(
                    stage="verifying",
                    message=f"Verifying {name}…",
                    bytes_per_second=0,
                )
                # A known gap, not an oversight: this runs to completion even after
                # Cancel. file_sha256 is on a to_thread worker and _hash_progress only
                # reports - it never raises - so nothing interrupts it the way
                # copy_into_place's check_cancelled interrupts a placement.
                #
                # Left alone deliberately. It is a rare path now that verify: false skips
                # the digest for files the RapidCache server mirrored itself, and making
                # it interruptible means raising from inside a worker-thread callback -
                # the copy_into_place pattern, which is fine, but it is a change with its
                # own tests and this release is about stability.
                digest = await asyncio.to_thread(
                    file_sha256, partial, self._hash_progress(name, expected_size)
                )
            if digest != expected_sha:
                raise RuntimeError(
                    f"Checksum verification failed for {name}; the .part file was retained."
                )

        place_seconds = 0.0
        try:
            os.replace(partial, destination)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # Staged on container disk, so the rename cannot cross to the models volume.
            # Copy it, and time that separately: it is the one operation this design adds
            # and the only measurement that can tell us whether staging was worth it.
            self.update(
                stage="installing",
                message=f"Placing {name}…",
                bytes_per_second=0,
            )
            place_started = time.monotonic()
            await asyncio.to_thread(
                copy_into_place,
                partial,
                destination,
                self._place_progress(name, expected_size or partial.stat().st_size),
                self.check_cancelled,
            )
            place_seconds = time.monotonic() - place_started
            partial.unlink(missing_ok=True)
        return destination.stat().st_size, place_seconds

    async def _download_with_aria2c(
        self,
        url: str,
        partial: Path,
        name: str,
        index: int,
        file_count: int,
        completed_bytes: int,
        known_total: int,
        download_ceiling: float,
        expected_size: int,
        start_size: int,
        expected_sha: str = "",
        *,
        sampler: RateSampler | None = None,
    ) -> bool:
        """Fetch one file on sixteen connections. True when aria2c verified it itself.

        aria2c's own output is still never parsed for progress - that comes from the
        .part file's size.

        --checksum does NOT remove the second pass, and an earlier version of this
        docstring claimed it did. aria2c downloads the whole file, then walks it again to
        hash it, reporting the two separately:

            [#6a346f 3.0GiB/3.0GiB(100%) CN:0] [Checksum:#6a346f 137MiB/3.0GiB(4%)]

        100% downloaded, no connections open, a checksum counter climbing on its own. It
        buys a mature C implementation over Python's, which is worth having, but the read
        is the cost and the read still happens: on a pod, 12.24 GB landed in 3.75s and
        then spent 4m41s being re-read at 43 MB/s, because /workspace is MooseFS over
        FUSE. That is why the caller may pass expected_sha="" for a file the RapidCache
        server mirrored itself - see should_verify_digest.
        """
        global ARIA2C_SUPPORTS_CHECKSUM

        started = time.monotonic()
        use_checksum = bool(expected_sha) and ARIA2C_SUPPORTS_CHECKSUM

        async def poll_progress() -> None:
            highest = start_size
            rate = RateWindow()
            # Seeded from where the transfer actually began, so the first tick half a
            # second from now has a span to divide by rather than reporting 0.
            rate.add(started, start_size)
            while True:
                await asyncio.sleep(0.5)
                # Returns 0 until aria2c creates the file; the monotonic guard below
                # holds the reading at start_size rather than dropping it to zero.
                current = written_bytes(partial)

                if current is None:
                    # This filesystem derives st_blocks from the file's length, so there
                    # is no honest number to publish - see written_bytes. A precise-
                    # looking wrong one is worse than none: the fabricated 94% cost a
                    # day. Zeros hide the byte line and the rate in app.js, the file
                    # counter survives, and percent stays on the file boundary rather
                    # than advancing on an extent.
                    #
                    # The elapsed time is what keeps this from reading as hung, which is
                    # the failure this whole investigation started from. It is the one
                    # number here that cannot lie, and on a 63 GB workflow it is the
                    # difference between a panel that is quiet and a panel that is dead.
                    self.update(
                        message=(
                            f"Downloading {name}… "
                            f"{human_duration(time.monotonic() - started)} "
                            f"(progress not measurable on this volume)"
                        ),
                        file_downloaded_bytes=0,
                        file_total_bytes=0,
                        bytes_per_second=0,
                        percent=(index / max(file_count, 1)) * download_ceiling,
                    )
                    if sampler is not None:
                        # A flat line of zeros is a meaningful shape for a bug report;
                        # a gap in the series is not.
                        sampler.add(time.monotonic() - started, 0.0)
                    continue

                if expected_size:
                    # Whole-block rounding can overshoot the byte count near the end.
                    # Cap before the max, or one over-rounded tick would pin `highest`
                    # above expected_size and the bar would read past 100% for good.
                    current = min(current, expected_size)
                # ext4 delays allocation, so st_blocks can read lower than the previous
                # tick. A bar that goes backwards looks broken.
                highest = max(highest, current)
                current = highest
                speed = rate.add(time.monotonic(), current)
                file_total = expected_size or current

                if use_checksum and expected_size and current >= expected_size:
                    # Every byte has landed but aria2c has not exited, which on this path
                    # means it is making its checksum pass over the finished file -
                    # minutes on MooseFS. Without this the panel sits at 100% showing a
                    # rate with nothing behind it and looks hung.
                    #
                    # written_bytes rounds up to whole blocks and current is clamped to
                    # expected_size above, so this can fire up to one block early; on a
                    # multi-GB file that is the last instant of the transfer. total_bytes
                    # is left out on purpose - update() writes only what it is given, so
                    # the previous tick's value stands.
                    self.update(
                        stage="verifying",
                        message=f"Verifying {name}…",
                        bytes_per_second=0,
                        file_downloaded_bytes=current,
                        file_total_bytes=file_total,
                        downloaded_bytes=completed_bytes + current,
                        percent=((index + 1) / max(file_count, 1)) * download_ceiling,
                    )
                    continue

                # Without the guard a catalog that omits size_bytes would make
                # file_total equal current on every tick and the bar would read 100%.
                file_fraction = (current / file_total) if expected_size else 0.0
                overall_fraction = (index + file_fraction) / max(file_count, 1)
                aggregate = completed_bytes + current
                self.update(
                    file_downloaded_bytes=current,
                    file_total_bytes=file_total,
                    downloaded_bytes=aggregate,
                    total_bytes=known_total or file_total,
                    bytes_per_second=speed,
                    percent=overall_fraction * download_ceiling,
                )
                if sampler is not None:
                    # The rate RateWindow just computed for the panel, kept instead of
                    # thrown away. Not recomputed: two answers to the same question is
                    # how a diagnostic starts disagreeing with the thing it diagnoses.
                    sampler.add(time.monotonic() - started, speed)

        process = await asyncio.create_subprocess_exec(
            "aria2c",
            "-x16",
            "-s16",
            # aria2c uses at most min(-s, size / -k) pieces, and re-splits an idle
            # connection's work only when the remainder is at least -k. At 100M a 50 MB
            # file got one connection and a 230 MB LoRA got two, so they spent the
            # transfer in TCP slow start; and a straggler with 80 MB left could not be
            # re-split, so fifteen connections idled while one crawled - measured on a
            # pod as 7.70 -> 7.72 -> 7.73 GB with the rate falling 157 -> 78 MB/s.
            # Files at or above 1.6 GB are already capped at 16 by -s16, so this only
            # adds parallelism where there was too little.
            "-k",
            "4M",
            "--continue=true",
            # Without this aria2c creates the file at full size before any bytes
            # arrive, so the progress poll reads it as complete on the first tick -
            # and pre-allocated blocks would make written_bytes() lie too. Write-once
            # model files on a container disk; fragmentation does not matter here.
            "--file-allocation=none",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            # A successful-but-slow download is the exact failure being chased, and its
            # output used to be read only inside `if process.returncode:` - so the one
            # run worth reading always threw everything away. A summary every 30s costs
            # a handful of lines and gives the transfer a shape after the fact.
            "--summary-interval=30",
            "--console-log-level=notice",
            # Costs a full second pass over the finished file, not an inline hash. The
            # caller decides whether that is worth paying; empty expected_sha means no.
            *(["--checksum=sha-256=" + expected_sha] if use_checksum else []),
            "-d",
            str(partial.parent),
            "-o",
            partial.name,
            url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        poller = asyncio.create_task(poll_progress())
        waiter = asyncio.create_task(process.communicate())
        canceller = asyncio.create_task(self.cancel_event.wait())
        try:
            # No timeout here on purpose, and it is a known gap: a genuinely hung aria2c
            # sits in this wait until someone presses Cancel.
            #
            # --lowest-speed-limit was the obvious fix and was deliberately not taken.
            # The reason downloads to the network volume are slow is not yet established,
            # and if it turns out to be a per-connection cap, every connection sitting
            # near the 869-870 KB/s the panel has recorded would trip the flag - turning
            # a slow install into an abort-and-retry loop, on the staged path too. A
            # speed floor cannot be chosen before the floor's cause is known. Adding a
            # timeout of our own instead is a separate decision, not a smaller one.
            await asyncio.wait(
                {waiter, canceller},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not waiter.done():
                process.terminate()
                try:
                    # Shielded so the waiter survives the timeout and can still be
                    # awaited after SIGKILL; otherwise the transport is never closed.
                    await asyncio.wait_for(asyncio.shield(waiter), 5)
                except asyncio.TimeoutError:
                    process.kill()
                    await waiter
                raise InstallCancelled()

            output, _ = waiter.result()
            # Decoded once, for both paths. This used to happen inside the failure
            # branch, which is why a slow success reported nothing at all.
            text = output.decode(errors="replace") if output else ""
            diagnostics.note_aria2_lines(aria2_report_lines(text))
            if process.returncode:
                tail = text[-500:]

                if use_checksum and rejects_checksum_option(text):
                    # This build will not take --checksum. Failing here would break
                    # every file on every pod, so drop the flag for the rest of the
                    # process and fall back to hashing after the download.
                    ARIA2C_SUPPORTS_CHECKSUM = False
                    print(
                        "10sorLabs launcher: this aria2c does not support --checksum; "
                        "falling back to verifying with a second pass.",
                        flush=True,
                    )
                    return await self._download_with_aria2c(
                        url,
                        partial,
                        name,
                        index,
                        file_count,
                        completed_bytes,
                        known_total,
                        download_ceiling,
                        expected_size,
                        start_size,
                        # The flag is already false, so this cannot recurse again.
                        expected_sha="",
                    )

                if process.returncode == 32:
                    # 32 is aria2c's "checksum validation failed": these bytes are known
                    # bad, so neither aria2c nor the httpx branch may resume from them.
                    # Every other non-zero exit - a dropped connection, a timeout, a 5xx,
                    # a retry limit - leaves a legitimately partial file that
                    # --continue=true exists to resume, and deleting that would make a
                    # blip cost a full re-download.
                    partial.unlink(missing_ok=True)
                    partial.with_name(partial.name + ".aria2").unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Checksum verification failed for {name}; "
                        f"the partial download was discarded."
                    )

                raise RuntimeError(
                    f"aria2c failed for {name} (exit {process.returncode}). {tail}".strip()
                )
        finally:
            # The poller must be dead before the caller writes "Verifying…", or its
            # next tick overwrites that message and the stale speed with it.
            for task in (poller, canceller, waiter):
                if not task.done():
                    task.cancel()
            await asyncio.gather(poller, canceller, waiter, return_exceptions=True)

        return use_checksum

    async def _run_process(
        self,
        *command: str | Path,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> tuple[int, str]:
        """Run a command to completion; return (exit code, stdout+stderr).

        Races three things: the process finishing, the timeout, and the user pressing
        Cancel. timeout is in seconds and defaults to None, so it changes no existing
        caller's meaning - only the ones that opt in.

        Cancel had to come here because it was already immediate everywhere else and only
        looked immediate here. aria2c is raced and terminated, copy_into_place checks per
        chunk - but every git clone and every pip install ignored the button, which on a
        real pod is ComfyUI_FaceAnalysis at 136s compiling dlib and the ComfyUI
        requirements at about two minutes. Those are exactly the moments someone presses
        it. A Cancel that sometimes works is worse than one that always takes ten seconds,
        because the user cannot tell which kind they are looking at.

        Expiry raises RuntimeError rather than returning a synthetic non-zero exit code.
        Every caller builds its failure message from the output tail (f"…: {output[-500:]}"),
        so a synthetic code would hand them an empty tail and print a failure with nothing
        in it - for the one failure mode that most needs explaining. A customer's pod sat
        on one line for 46 minutes because nothing here could time out; the message this
        raises is what that pod should have said instead.

        Cancel raises InstallCancelled, which is not a RuntimeError, so the two stay
        distinguishable all the way up: _install_custom_nodes re-raises a cancel and turns
        everything else into a skipped-node warning.

        One thing this does not cover, and it is not a regression: if the whole install
        task is cancelled from outside while this is waiting, the waiter is left pending
        and the child is never signalled. The wait_for(shield(...)) this replaced had the
        same property. The finally below cleans up the canceller and nothing more.
        """
        process = await asyncio.create_subprocess_exec(
            *(str(part) for part in command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
        )
        executable = Path(str(command[0])).name
        started = time.monotonic()
        waiter = asyncio.ensure_future(process.communicate())
        canceller = asyncio.ensure_future(self.cancel_event.wait())
        try:
            # asyncio.wait returns rather than raising when its timeout expires, and
            # leaves whatever it did not see finish alone - so this first await needs no
            # shield. The five-second grace below keeps one, because wait_for does cancel
            # what it is given, and the same waiter still has to be awaited after the
            # signal or the transport is never closed.
            await asyncio.wait(
                {waiter, canceller},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not waiter.done():
                # Both at once means Cancel was pressed on a command already past its
                # bound. Cancel is the more specific event, so it wins and the user is
                # told what they asked for rather than what expired.
                cancelled = canceller.done()
                process.terminate()
                try:
                    output, _ = await asyncio.wait_for(asyncio.shield(waiter), 5)
                except asyncio.TimeoutError:
                    process.kill()
                    output, _ = await waiter
                if cancelled:
                    raise InstallCancelled()
                # Whatever it managed to print before it stopped. A hung pip has usually
                # said something useful ("Collecting torch…"), and this is the only place
                # it can still be read: the caller has no output to build a tail from.
                tail = output.decode(errors="replace")[-500:].strip() if output else ""
                # Unreachable with no timeout - asyncio.wait only returns early when a
                # future completes, so an unfinished waiter means the canceller fired and
                # the raise above already happened. Guarded anyway: that is an argument,
                # not a construction, and f"{None:.0f}" is a TypeError.
                bound = f"{timeout:.0f}s" if timeout is not None else "its bound"
                raise RuntimeError(
                    f"{executable} did not finish within {bound} and was stopped "
                    f"after {time.monotonic() - started:.0f}s. {tail}".strip()
                )

            output, _ = waiter.result()
            return process.returncode or 0, output.decode(errors="replace")
        finally:
            canceller.cancel()
            await asyncio.gather(canceller, return_exceptions=True)

    async def _run_profile_command(
        self,
        label: str,
        *command: str | Path,
        timeout: float,
        env: dict[str, str] | None = None,
    ) -> str:
        returncode, output = await self._run_process(
            *command,
            timeout=timeout,
            env=env,
        )
        if returncode:
            raise RuntimeError(f"{label} failed: {output[-1000:].strip()}")
        return output

    async def _apply_model_links(self, links: list[dict[str, Any]]) -> None:
        """Materialise model aliases needed inside a custom-node checkout.

        The source stays in ComfyUI/models so RapidCache can treat it like every other
        model. A hard link gives a node that insists on its own private ckpt directory
        the path it expects without storing the bytes twice.
        """
        for link in links:
            source = safe_destination(str(link.get("source", "")))
            destination = safe_destination(str(link.get("destination", "")))
            if not source.is_relative_to((COMFYUI_DIR / "models").resolve()):
                raise RuntimeError("A model link source must be inside ComfyUI/models.")
            if not destination.is_relative_to((COMFYUI_DIR / "custom_nodes").resolve()):
                raise RuntimeError(
                    "A model link destination must be inside ComfyUI/custom_nodes."
                )
            if source.name != destination.name:
                raise RuntimeError("A model link may not rename its source file.")
            if not source.is_file():
                raise RuntimeError(f"Model link source is missing: {source.name}")
            if destination.exists() and destination.is_dir():
                raise RuntimeError(f"Model link destination is a directory: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not await asyncio.to_thread(link_or_copy, source, destination):
                raise RuntimeError(f"Could not place {source.name} for its custom node.")

    async def _probe_minimax_cu130_runtime(
        self,
        python: Path,
    ) -> tuple[int, dict[str, Any]]:
        """Describe the Torch stack with stable, non-sensitive diagnostic fields."""
        probe = r'''
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path

expected = {
    "torch": "2.10.0+cu130",
    "torchvision": "0.25.0+cu130",
    "torchaudio": "2.10.0+cu130",
}
versions = {}
sources = {}
issues = []
modules = {}
prefix = Path(sys.prefix).resolve()

for name, wanted in expected.items():
    try:
        module = importlib.import_module(name)
        modules[name] = module
        version = importlib.metadata.version(name)
        versions[name] = version
        origin = Path(module.__file__).resolve()
        sources[name] = "environment" if origin.is_relative_to(prefix) else "outside-environment"
        if version != wanted:
            issues.append(f"{name} is {version}; expected {wanted}")
        if sources[name] != "environment":
            issues.append(f"{name} loads from outside the ComfyUI environment")
    except Exception as exc:
        versions[name] = "missing"
        sources[name] = "unavailable"
        issues.append(f"{name} import failed ({type(exc).__name__})")

torch = modules.get("torch")
torch_cuda = getattr(getattr(torch, "version", None), "cuda", None) if torch else None
versions["cuda-runtime"] = str(torch_cuda or "missing")
if torch_cuda != "13.0":
    issues.append(f"PyTorch CUDA runtime is {torch_cuda or 'missing'}; expected 13.0")

cuda_available = False
if torch is not None:
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        issues.append(f"CUDA availability check failed ({type(exc).__name__})")
if not cuda_available:
    issues.append("PyTorch cannot access a CUDA GPU")

print("10SOR_CU130_DIAGNOSTIC=" + json.dumps({
    "versions": versions,
    "sources": sources,
    "issues": list(dict.fromkeys(issues)),
}, sort_keys=True))
raise SystemExit(1 if issues else 0)
'''.strip()
        try:
            returncode, output = await self._run_process(
                python,
                "-c",
                probe,
                timeout=120,
            )
        except InstallCancelled:
            raise
        except RuntimeError:
            return 1, {
                "versions": {},
                "sources": {},
                "issues": ["the CUDA diagnostic process failed or timed out"],
            }
        prefix = "10SOR_CU130_DIAGNOSTIC="
        for line in reversed(output.splitlines()):
            if not line.startswith(prefix):
                continue
            try:
                payload = json.loads(line[len(prefix) :])
            except json.JSONDecodeError:
                break
            if isinstance(payload, dict):
                return returncode, payload
        return returncode or 1, {
            "versions": {},
            "sources": {},
            "issues": ["the CUDA diagnostic did not return a readable result"],
        }

    async def _minimax_cu130_driver_version(self) -> str:
        returncode, output = await self._run_process(
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
            timeout=60,
        )
        if returncode:
            raise RuntimeError("NVIDIA driver detection failed; nvidia-smi returned an error.")
        first = next((line.strip() for line in output.splitlines() if line.strip()), "")
        match = re.match(r"(\d+)(?:\.(\d+))?", first)
        if not match:
            raise RuntimeError("NVIDIA driver detection returned no usable version.")
        if int(match.group(1)) < CUDA_13_MINIMUM_DRIVER_MAJOR:
            raise RuntimeError(
                f"CUDA 13.0 requires NVIDIA driver {CUDA_13_MINIMUM_DRIVER_MAJOR} or newer; "
                f"this pod reports {first}."
            )
        return first

    async def _probe_minimax_ngx_library(
        self,
        expected_version: str | None = None,
    ) -> str | None:
        """Return the NGX version behind the dynamic linker's cached SONAME.

        ``ldconfig -p`` commonly prints ``.../libnvidia-ngx.so.1`` rather than the
        fully versioned target. Inspect both the cache text and the file behind that
        entry; requiring the version to appear literally in the text rejects a healthy
        repair even though the loader can already find it.
        """
        returncode, output = await self._run_process("ldconfig", "-p", timeout=60)
        if returncode:
            return None
        matches = re.findall(r"libnvidia-ngx\.so\.(\d+\.\d+\.\d+)", output)
        if expected_version and expected_version in matches:
            return expected_version

        destinations = re.findall(
            r"^\s*libnvidia-ngx\.so(?:\.1)?\s+.*?=>\s+(\S+)\s*$",
            output,
            flags=re.MULTILINE,
        )
        for destination_text in destinations:
            destination = Path(destination_text)
            try:
                resolved = destination.resolve(strict=True)
            except OSError:
                continue
            match = re.search(r"libnvidia-ngx\.so\.(\d+\.\d+\.\d+)$", resolved.name)
            if match:
                return match.group(1)

            if expected_version:
                expected = (
                    MINIMAX_H3_NGX_INSTALL_DIR
                    / f"libnvidia-ngx.so.{expected_version}"
                )
                try:
                    if expected.is_file() and os.path.samefile(destination, expected):
                        return expected_version
                except OSError:
                    continue
        return matches[0] if matches else None

    async def _refresh_minimax_ngx_links(self, library_name: str) -> None:
        install_dir = MINIMAX_H3_NGX_INSTALL_DIR
        await self._run_profile_command(
            "NVIDIA NGX soname link",
            "ln",
            "-sfn",
            library_name,
            install_dir / "libnvidia-ngx.so.1",
            timeout=60,
        )
        await self._run_profile_command(
            "NVIDIA NGX linker-name link",
            "ln",
            "-sfn",
            "libnvidia-ngx.so.1",
            install_dir / "libnvidia-ngx.so",
            timeout=60,
        )
        await self._run_profile_command(
            "dynamic linker cache refresh",
            "ldconfig",
            timeout=60,
        )

    async def _ensure_minimax_ngx_library(self, driver_version: str) -> str:
        """Repair the NGX userspace library without installing a driver package.

        RunPod injects the host driver into the container, but some pods omit NGX.
        Installing an Ubuntu NVIDIA package normally would risk replacing unrelated
        driver libraries. Instead, download the package matching nvidia-smi, extract it
        in /tmp, and copy only its versioned libnvidia-ngx shared object.
        """
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", driver_version)
        if not match:
            raise RuntimeError("NVIDIA NGX repair needs a complete driver version.")

        available = await self._probe_minimax_ngx_library(driver_version)
        if available == driver_version:
            return available

        driver_major = match.group(1)
        package = f"libnvidia-gl-{driver_major}-server"
        package_version = f"{driver_version}-{MINIMAX_H3_NGX_UBUNTU_REVISION}"
        library_name = f"libnvidia-ngx.so.{driver_version}"
        install_dir = MINIMAX_H3_NGX_INSTALL_DIR
        installed_library = install_dir / library_name

        self.update(message="Checking the NVIDIA NGX super-resolution library…")
        if not installed_library.is_file():
            try:
                temporary_root = tempfile.TemporaryDirectory(
                    prefix="10sorlabs-ngx-",
                    dir=MINIMAX_H3_NGX_TEMP_ROOT,
                )
            except OSError as exc:
                raise RuntimeError("Could not create the temporary NGX workspace.") from exc

            with temporary_root as temporary_name:
                temporary = Path(temporary_name)
                package_spec = f"{package}={package_version}"
                returncode, output = await self._run_process(
                    "apt-get",
                    "download",
                    package_spec,
                    timeout=1800,
                    cwd=temporary,
                )
                if returncode:
                    self.update(message="Refreshing Ubuntu packages for NVIDIA NGX…")
                    await self._run_profile_command(
                        "Ubuntu package index refresh for NVIDIA NGX",
                        "apt-get",
                        "update",
                        timeout=900,
                    )
                    returncode, output = await self._run_process(
                        "apt-get",
                        "download",
                        package_spec,
                        timeout=1800,
                        cwd=temporary,
                    )
                if returncode:
                    tail = output[-1000:].strip()
                    raise RuntimeError(
                        f"NVIDIA NGX package download failed for {package_spec}: {tail}"
                    )

                packages = sorted(temporary.glob(f"{package}_*.deb"))
                if len(packages) != 1:
                    raise RuntimeError("NVIDIA NGX download produced no unique package.")
                extract_dir = temporary / "extracted"
                await self._run_profile_command(
                    "NVIDIA NGX package extraction",
                    "dpkg-deb",
                    "-x",
                    packages[0],
                    extract_dir,
                    timeout=300,
                )
                candidates = [
                    candidate
                    for candidate in extract_dir.rglob(library_name)
                    if candidate.is_file()
                ]
                if len(candidates) != 1:
                    raise RuntimeError(
                        f"NVIDIA package did not contain exactly one {library_name}."
                    )

                install_dir.mkdir(parents=True, exist_ok=True)
                await self._run_profile_command(
                    "NVIDIA NGX library installation",
                    "install",
                    "-m",
                    "0644",
                    candidates[0],
                    installed_library,
                    timeout=120,
                )

        await self._refresh_minimax_ngx_links(library_name)
        available = await self._probe_minimax_ngx_library(driver_version)
        if available != driver_version:
            raise RuntimeError(
                "NVIDIA NGX library is still unavailable after linker-cache repair."
            )
        self.state.restart_required = True
        return available

    @staticmethod
    def _minimax_cu130_failure_reason(output: str, returncode: int) -> str:
        text = output.lower()
        if "no space left on device" in text:
            return "not enough container disk space for the CUDA 13.0 packages"
        if "resolutionimpossible" in text or "constraint" in text:
            return "pip constraints or dependency resolution blocked the CUDA 13.0 stack"
        if any(
            phrase in text
            for phrase in (
                "read timed out",
                "connection reset",
                "temporary failure",
                "max retries exceeded",
                "network is unreachable",
            )
        ):
            return "the PyTorch CUDA package download was interrupted"
        return f"pip installation exited with status {returncode}"

    async def _install_minimax_cu130_runtime(self) -> None:
        """Install and repair the exact cu130 stack required by MiniMax H3 V2.

        The RunPod image deliberately exposes system packages inside ComfyUI's venv and
        pins its base cu128 stack through PIP_CONSTRAINT. That is why this routine both
        removes the two constraint variables for its child pip and verifies where every
        imported module came from. Two attempts are enough: the second is a clean
        reinstall for a partial or shadowed first install, not an unbounded download loop.
        """
        started = time.monotonic()
        if os.name != "posix":
            error = "The MiniMax H3 CUDA 13.0 profile requires a Linux pod."
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="environment preflight failed",
                issues=[error],
                total_seconds=time.monotonic() - started,
                error=error,
            )
            raise RuntimeError(error)

        python = COMFYUI_VENV / "bin" / "python"
        if not python.exists():
            error = "The ComfyUI Python environment is missing."
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="environment preflight failed",
                issues=[error],
                total_seconds=time.monotonic() - started,
                error=error,
            )
            raise RuntimeError(error)

        self.update(stage="installing", message="Checking CUDA 13.0 compatibility…")
        try:
            driver_version = await self._minimax_cu130_driver_version()
        except RuntimeError as exc:
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="driver preflight failed",
                issues=[str(exc)],
                total_seconds=time.monotonic() - started,
                error=str(exc),
            )
            raise
        try:
            ngx_version = await self._ensure_minimax_ngx_library(driver_version)
        except RuntimeError as exc:
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="NGX library repair failed",
                versions={"nvidia-driver": driver_version, "nvidia-ngx": "missing"},
                issues=[str(exc)],
                total_seconds=time.monotonic() - started,
                error=str(exc),
            )
            raise
        probe_code, probe = await self._probe_minimax_cu130_runtime(python)
        versions = dict(probe.get("versions") or {})
        versions["nvidia-driver"] = driver_version
        versions["nvidia-ngx"] = ngx_version
        sources = dict(probe.get("sources") or {})
        issues = [str(issue) for issue in (probe.get("issues") or [])]
        diagnostics.record_runtime_profile(
            profile=MINIMAX_H3_CU130_PROFILE,
            phase="checking installed packages",
            versions=versions,
            sources=sources,
            issues=issues,
            total_seconds=time.monotonic() - started,
            in_flight=probe_code != 0,
        )

        profile_dir = COMFYUI_DIR / ".10sorlabs" / "runtime-profiles"
        marker = profile_dir / f"{MINIMAX_H3_CU130_PROFILE}.json"
        signature = {
            "profile": MINIMAX_H3_CU130_PROFILE,
            "packages": list(MINIMAX_H3_CU130_PACKAGES),
            "index": "pytorch-cu130",
        }

        if probe_code == 0 and not issues:
            profile_dir.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="verified",
                versions=versions,
                sources=sources,
                total_seconds=time.monotonic() - started,
            )
            self.update(message="PyTorch CUDA 13.0 runtime is already ready.")
            return

        install_env = os.environ.copy()
        install_env.pop("PIP_CONSTRAINT", None)
        install_env.pop("PIP_BUILD_CONSTRAINT", None)
        install_env["PYTHONNOUSERSITE"] = "1"
        last_reason = "the installed packages did not match the required CUDA stack"

        for attempt in (1, 2):
            self.check_cancelled()
            retrying = attempt == 2
            self.update(
                message=(
                    "Repairing the PyTorch CUDA 13.0 stack…"
                    if retrying
                    else "Installing the PyTorch CUDA 13.0 stack…"
                )
            )
            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="repairing packages" if retrying else "installing packages",
                attempt=attempt,
                versions=versions,
                sources=sources,
                issues=issues,
                total_seconds=time.monotonic() - started,
                in_flight=True,
            )

            command: list[str | Path] = [
                python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "--upgrade",
                "--timeout",
                "60",
                "--retries",
                "3",
            ]
            if retrying:
                command.extend(("--force-reinstall", "--ignore-installed"))
            command.extend(MINIMAX_H3_CU130_PACKAGES)
            command.extend(("--index-url", PYTORCH_CU130_INDEX))

            try:
                returncode, output = await self._run_process(
                    *command,
                    timeout=3600,
                    env=install_env,
                )
            except InstallCancelled:
                raise
            except RuntimeError as exc:
                returncode, output = 1, str(exc)

            if returncode:
                last_reason = self._minimax_cu130_failure_reason(output, returncode)

            probe_code, probe = await self._probe_minimax_cu130_runtime(python)
            versions = dict(probe.get("versions") or {})
            versions["nvidia-driver"] = driver_version
            versions["nvidia-ngx"] = ngx_version
            sources = dict(probe.get("sources") or {})
            issues = [str(issue) for issue in (probe.get("issues") or [])]
            if returncode and last_reason not in issues:
                issues.insert(0, last_reason)

            if probe_code == 0 and not issues:
                profile_dir.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
                diagnostics.record_runtime_profile(
                    profile=MINIMAX_H3_CU130_PROFILE,
                    phase="verified",
                    attempt=attempt,
                    versions=versions,
                    sources=sources,
                    total_seconds=time.monotonic() - started,
                )
                self.state.restart_required = True
                self.update(message="PyTorch CUDA 13.0 runtime installed and verified.")
                return

            diagnostics.record_runtime_profile(
                profile=MINIMAX_H3_CU130_PROFILE,
                phase="diagnosing before retry" if attempt == 1 else "verification failed",
                attempt=attempt,
                versions=versions,
                sources=sources,
                issues=issues,
                total_seconds=time.monotonic() - started,
                in_flight=attempt == 1,
            )
            if attempt == 1:
                self.update(message="CUDA diagnostics found a mismatch; retrying once…")

        detail = "; ".join(issues[:4]) or last_reason
        error = f"CUDA 13.0 runtime is incomplete after two attempts: {detail}"
        diagnostics.record_runtime_profile(
            profile=MINIMAX_H3_CU130_PROFILE,
            phase="verification failed",
            attempt=2,
            versions=versions,
            sources=sources,
            issues=issues,
            total_seconds=time.monotonic() - started,
            error=error,
        )
        raise RuntimeError(error)

    async def _install_runtime_profile(self, profile: str) -> None:
        """Install one vetted native runtime profile from a catalog identifier.

        This is intentionally an allowlist, not a remotely supplied shell hook. The
        catalog may select a reviewed profile; it cannot make a pod execute arbitrary
        commands. SageAttention is compiled on the rented GPU because the launcher is
        live-updated independently of the Docker image and because its CUDA extension
        must contain the architectures promised by this tile.
        """
        if profile == MINIMAX_H3_CU130_PROFILE:
            await self._install_minimax_cu130_runtime()
            return
        if profile != SAGEATTENTION_PROFILE:
            raise RuntimeError(f"Unsupported runtime profile: {profile}")
        if os.name != "posix":
            raise RuntimeError("The SageAttention runtime profile requires a Linux pod.")

        python = COMFYUI_VENV / "bin" / "python"
        if not python.exists():
            python = Path("python3.12")

        compatibility_check = """
import torch
if not torch.cuda.is_available():
    raise SystemExit("no CUDA GPU is available")
capability = torch.cuda.get_device_capability()
if capability not in {(9, 0), (10, 0), (12, 0)}:
    raise SystemExit(f"unsupported GPU compute capability {capability[0]}.{capability[1]}")
cuda_version = tuple(int(part) for part in (torch.version.cuda or "0").split(".")[:2])
if cuda_version < (12, 8):
    raise SystemExit(f"CUDA 12.8 or newer is required; torch reports {torch.version.cuda}")
print(torch.cuda.get_device_name(), capability, torch.__version__, torch.version.cuda)
""".strip()
        self.update(stage="installing", message="Checking GPU support for SageAttention…")
        await self._run_profile_command(
            "SageAttention GPU compatibility check",
            python,
            "-c",
            compatibility_check,
            timeout=60,
        )

        profile_dir = COMFYUI_DIR / ".10sorlabs" / "runtime-profiles"
        marker = profile_dir / f"{SAGEATTENTION_PROFILE}.json"
        signature = {
            "sageattention": SAGEATTENTION_VERSION,
            "architectures": SAGEATTENTION_ARCHITECTURES,
            "onnxruntime_gpu": "1.22.0",
            "opencv_contrib_python": "4.13.0.92",
        }
        verify = """
import importlib.metadata
import cv2
import onnxruntime
import sageattention
import triton
assert importlib.metadata.version("sageattention") == "2.2.0"
assert importlib.metadata.version("onnxruntime-gpu") == "1.22.0"
assert importlib.metadata.version("opencv-contrib-python") == "4.13.0.92"
assert "CUDAExecutionProvider" in onnxruntime.get_available_providers()
from sageattention import sageattn
print(sageattention.__file__, triton.__version__)
""".strip()
        try:
            marked = json.loads(marker.read_text(encoding="utf-8")) == signature
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            marked = False
        if marked:
            returncode, _ = await self._run_process(python, "-c", verify, timeout=60)
            if returncode == 0:
                self.update(message="SageAttention runtime is already ready.")
                return

        self.update(message="Installing the CUDA 12.8 build toolchain…")
        await self._run_profile_command(
            "apt package index update",
            "apt-get",
            "update",
            timeout=900,
        )
        await self._run_profile_command(
            "CUDA build dependency installation",
            "apt-get",
            "install",
            "-y",
            "--no-install-recommends",
            "git",
            "build-essential",
            "ninja-build",
            "cuda-nvcc-12-8",
            "cuda-cudart-dev-12-8",
            "libcublas-dev-12-8",
            "libcusparse-dev-12-8",
            "libcusolver-dev-12-8",
            timeout=1800,
        )

        self.update(message="Preparing the ComfyUI Python environment…")
        await self._run_profile_command(
            "Python build dependency installation",
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--upgrade",
            "pip",
            "setuptools",
            "wheel",
            "packaging",
            "ninja",
            "nvidia-ml-py",
            timeout=900,
        )
        await self._run_profile_command(
            "conflicting runtime removal",
            python,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "sageattention",
            "onnxruntime",
            "onnxruntime-gpu",
            "opencv-python",
            "opencv-python-headless",
            "opencv-contrib-python",
            timeout=600,
        )
        await self._run_profile_command(
            "GPU ONNX and OpenCV installation",
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--no-deps",
            "onnxruntime-gpu==1.22.0",
            "opencv-contrib-python==4.13.0.92",
            timeout=1200,
        )

        cuda_home = Path("/usr/local/cuda")
        if not (cuda_home / "bin" / "nvcc").exists():
            cuda_home = Path("/usr/local/cuda-12.8")
        if not (cuda_home / "bin" / "nvcc").exists():
            raise RuntimeError("CUDA 12.8 nvcc was installed but could not be found.")
        build_env = os.environ.copy()
        build_env.update(
            {
                "CUDA_HOME": str(cuda_home),
                "PATH": f"{cuda_home / 'bin'}:{build_env.get('PATH', '')}",
                "LD_LIBRARY_PATH": (
                    f"{cuda_home / 'lib64'}:{build_env.get('LD_LIBRARY_PATH', '')}"
                ).rstrip(":"),
                "TORCH_CUDA_ARCH_LIST": SAGEATTENTION_ARCHITECTURES,
                "MAX_JOBS": "4",
                "EXT_PARALLEL": "1",
                "NVCC_APPEND_FLAGS": "--threads 4",
            }
        )
        self.update(message="Compiling SageAttention for H200, B200 and RTX PRO 6000…")
        await self._run_profile_command(
            "SageAttention compilation",
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--no-build-isolation",
            "--no-deps",
            f"sageattention=={SAGEATTENTION_VERSION}",
            timeout=3600,
            env=build_env,
        )
        self.update(message="Verifying SageAttention and GPU ONNX…")
        await self._run_profile_command(
            "SageAttention runtime verification",
            python,
            "-c",
            verify,
            timeout=120,
            env=build_env,
        )
        profile_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
        self.state.restart_required = True

    async def _install_custom_node(
        self,
        node: dict[str, Any],
        *,
        on_step: Any = None,
    ) -> None:
        """Install one pinned node pack.

        on_step is called with a short phrase as each stage begins - the caller renders
        it into a message that also carries elapsed time. Without it the panel showed one
        frozen string for however long the node took, and 46 minutes of a hung pip looked
        exactly like a node that was working.
        """

        def step(phrase: str) -> None:
            if on_step is not None:
                on_step(phrase)

        started = time.monotonic()
        clone_seconds = 0.0
        dependencies_seconds = 0.0
        retried_with_isolation = False
        name = str(node.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            raise RuntimeError(f"Unsafe custom node name: {name!r}")
        repo = str(node.get("repo", "")).strip()
        is_viggle_huggingface_node = (
            name == VIGGLE_REMAKE_NODE_NAME
            and repo.rstrip("/") == VIGGLE_REMAKE_REPO
        )
        if not repo.startswith("https://github.com/") and not is_viggle_huggingface_node:
            raise RuntimeError(f"Custom node {name} must use a GitHub HTTPS URL.")
        # A ref reaches git's argv, and anything starting with "-" is read as an
        # option. This validation is what makes that unreachable from a remote catalog:
        # a [0-9a-f]{40} string cannot begin with "-". cat-file and fetch below also
        # carry --end-of-options, but checkout must not - it reads the flag as the
        # argument to --detach and fails outright on the git the pods run.
        ref = str(node.get("ref", "")).strip()
        # Only the first-party Regeneration Gate may follow moving main. All
        # third-party custom nodes remain pinned for reproducibility.
        live_10sor_main = (
            not is_viggle_huggingface_node
            and name == "ComfyUI-10SOR-Regeneration-Gate"
            and normalized_git_remote(repo)
            == normalized_git_remote("https://github.com/10sorlabs/ComfyUI-10SOR-Regeneration-Gate.git")
            and ref == "main"
        )
        if not live_10sor_main and not re.fullmatch(r"[0-9a-f]{40}", ref, re.IGNORECASE):
            raise RuntimeError(
                f"Custom node {name} must pin a 40-character commit sha."
            )

        destination = (CUSTOM_NODES_DIR / name).resolve()
        if not destination.is_relative_to(CUSTOM_NODES_DIR.resolve()):
            raise RuntimeError(f"Unsafe custom node destination: {name}")

        if is_viggle_huggingface_node:
            marker_name = ".10sorlabs-huggingface-source.json"
            expected_marker = {
                "repo": VIGGLE_REMAKE_HF_REPO_ID,
                "revision": ref.lower(),
            }
            marker = destination / marker_name
            if destination.exists():
                try:
                    installed_source = json.loads(marker.read_text(encoding="utf-8"))
                except (FileNotFoundError, json.JSONDecodeError):
                    installed_source = None
                if installed_source != expected_marker:
                    raise RuntimeError(
                        f"The existing {name} folder is not the expected Hugging Face download."
                    )
            else:
                step("downloading from Hugging Face")
                clone_started = time.monotonic()
                staging = (CUSTOM_NODES_DIR / f".10sorlabs-{name}.part").resolve()
                if not staging.is_relative_to(CUSTOM_NODES_DIR.resolve()):
                    raise RuntimeError(f"Unsafe custom node staging path: {name}")
                shutil.rmtree(staging, ignore_errors=True)
                download_root = staging / "download"
                source = download_root.joinpath(*VIGGLE_REMAKE_SOURCE_DIR.parts)
                try:
                    returncode, output = await self._run_process(
                        "hf",
                        "download",
                        VIGGLE_REMAKE_HF_REPO_ID,
                        "--revision",
                        ref,
                        "--include",
                        VIGGLE_REMAKE_INCLUDE,
                        "--local-dir",
                        download_root,
                        timeout=600,
                    )
                    if returncode:
                        raise RuntimeError(
                            f"Could not install custom node {name}: {output[-500:]}"
                        )
                    if not source.is_dir():
                        raise RuntimeError(
                            f"Hugging Face did not provide the expected {name} folder."
                        )
                    (source / marker_name).write_text(
                        json.dumps(expected_marker, sort_keys=True),
                        encoding="utf-8",
                    )
                    source.rename(destination)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
                clone_seconds = time.monotonic() - clone_started
        elif not destination.exists():
            step("cloning")
            clone_started = time.monotonic()
            try:
                returncode, output = await self._run_process(
                    "git",
                    "clone",
                    "--filter=blob:none",
                    repo,
                    destination,
                    timeout=600,
                )
            except Exception:
                # Any exit that is not a clean return leaves a partial directory here, and
                # the cleanup below sits under `if returncode:` - which a raise never
                # reaches. A cancel is one way in; the 600s timeout is another, and that
                # one has been broken since the bound was added.
                #
                # What the partial directory costs: destination.exists() is true on the
                # next attempt, so the clone is skipped, `git remote get-url origin` runs
                # against a .git that never got that far, and the node fails with "The
                # existing {name} folder is not the expected Git repository" - permanently,
                # until somebody deletes it by hand. A cancel must not create a fault that
                # a failure does not.
                #
                # Only the clone needs this. A cancelled fetch or checkout leaves a valid
                # repository that the next run recovers from on its own.
                shutil.rmtree(destination, ignore_errors=True)
                raise
            clone_seconds = time.monotonic() - clone_started
            if returncode:
                shutil.rmtree(destination, ignore_errors=True)
                raise RuntimeError(
                    f"Could not install custom node {name}: {output[-500:]}"
                )
        else:
            returncode, origin = await self._run_process(
                "git",
                "-C",
                destination,
                "remote",
                "get-url",
                "origin",
                timeout=60,
            )
            if returncode or normalized_git_remote(origin) != normalized_git_remote(repo):
                raise RuntimeError(
                    f"The existing {name} folder is not the expected Git repository."
                )

        if is_viggle_huggingface_node:
            # The pinned Hugging Face snapshot above is already the selected revision.
            pass
        elif live_10sor_main:
            # Freshly fetch main on EVERY install, including existing checkouts.
            # Fast-forward only: preserve local edits and never force-reset.
            for label, command in (
                ("fetching latest 10SOR main", ("git", "-C", destination, "fetch", "--no-tags", "origin", "main")),
                ("switching to 10SOR main", ("git", "-C", destination, "switch", "main")),
                ("fast-forwarding 10SOR main", ("git", "-C", destination, "merge", "--ff-only", "origin/main")),
            ):
                step(label)
                returncode, output = await self._run_process(*command, timeout=600)
                if returncode:
                    raise RuntimeError(f"Could not update {name}: {output[-500:]}")
        else:
            returncode, _ = await self._run_process(
                "git",
                "-C",
                destination,
                "cat-file",
                "-e",
                "--end-of-options",
                f"{ref}^{{commit}}",
                timeout=60,
            )
            if returncode:
                step("fetching the pinned version")
                returncode, output = await self._run_process(
                    "git",
                    "-C",
                    destination,
                    "fetch",
                    "--no-tags",
                    "--filter=blob:none",
                    "--end-of-options",
                    "origin",
                    ref,
                    timeout=600,
                )
                if returncode:
                    raise RuntimeError(
                        f"Could not fetch the pinned version for {name}: {output[-500:]}"
                    )

            step("selecting the pinned version")
            returncode, output = await self._run_process(
                "git",
                "-C",
                destination,
                "checkout",
                "--detach",
                # No --end-of-options here: git checkout reads it as the argument to
                # --detach ("does not take a path argument"). The 40-hex validation above
                # is what keeps this ref from ever being parsed as an option.
                ref,
                timeout=600,
            )
            if returncode:
                raise RuntimeError(
                    f"Could not select the pinned version for {name}: {output[-500:]}"
                )

        self.state.restart_required = True
        requirements = destination / "requirements.txt"
        if node.get("install_requirements", True) and requirements.exists():
            step("installing dependencies")
            dependencies_started = time.monotonic()
            pip = COMFYUI_VENV / "bin" / "python"
            if not pip.exists():
                pip = Path("python3.12")
            extra_index_url = str(node.get("requirements_extra_index_url") or "").strip()
            if extra_index_url and extra_index_url != "https://pypi.nvidia.com/":
                raise RuntimeError(
                    f"Unsupported Python package index for {name}: {extra_index_url}"
                )
            network_args = ["--timeout", "15", "--retries", "3"]
            if extra_index_url:
                network_args.extend(["--extra-index-url", extra_index_url])
            returncode, output = await self._run_process(
                pip,
                "-m",
                "pip",
                "install",
                # ComfyUI-Impact-Pack's requirements.txt ends with
                # git+https://github.com/facebookresearch/sam2. A VCS requirement has no
                # wheel, so pip runs a PEP 517 build, and build isolation is
                # --ignore-installed by definition: sam2's pyproject.toml asks for
                # setuptools>=61 and torch>=2.5.1, so pip downloaded a second complete
                # torch plus the whole nvidia CUDA stack into a temp overlay to read one
                # package's metadata - while the pod's own torch sat installed. At the
                # 87-142 KB/s that pod measured against PyPI, 3 GB is about seven hours.
                #
                # Building against what is already installed instead: 264 kB, seconds,
                # and the native extension still built. Measured on that same pod.
                "--no-build-isolation",
                # The venv has include-system-site-packages = true - confirmed on the pod
                # by pip resolving torch out of /usr/local/lib/python3.12/dist-packages
                # from inside it - so the image's preinstalled packages are visible here.
                *network_args,
                "-r",
                requirements,
                timeout=1800,
            )
            if returncode and needs_build_isolation(output):
                # A package whose build backend genuinely is not installed. This costs
                # the multi-gigabyte download the flag above exists to avoid, which is
                # why needs_build_isolation refuses to guess.
                retried_with_isolation = True
                print(
                    f"10sorLabs launcher: {name}: build backend missing; "
                    f"retrying with build isolation.",
                    flush=True,
                )
                returncode, output = await self._run_process(
                    pip,
                    "-m",
                    "pip",
                    "install",
                    *network_args,
                    "-r",
                    requirements,
                    timeout=1800,
                )
            if returncode:
                raise RuntimeError(
                    f"Dependencies failed for {name}: {output[-500:]}"
                )
            dependencies_seconds = time.monotonic() - dependencies_started

        # One permanent line per node, same purpose and shape as _log_file_timing. This
        # is the measurement that decides whether the per-node pip runs are worth
        # batching into one; guessing at that is how this project got burned before.
        total_seconds = time.monotonic() - started
        phases = []
        if clone_seconds:
            phases.append(f"cloned in {clone_seconds:.1f}s")
        if dependencies_seconds:
            phases.append(f"dependencies in {dependencies_seconds:.1f}s")
        print(
            f"10sorLabs launcher: {name}: "
            + "".join(f"{phase}, " for phase in phases)
            + f"total {total_seconds:.1f}s",
            flush=True,
        )
        diagnostics.record_node(
            name=name,
            clone_seconds=clone_seconds,
            dependencies_seconds=dependencies_seconds,
            total_seconds=total_seconds,
            retried_with_isolation=retried_with_isolation,
        )

    async def _install_custom_nodes(self, nodes: list[dict[str, Any]]) -> None:
        CUSTOM_NODES_DIR.mkdir(parents=True, exist_ok=True)
        for index, node in enumerate(nodes):
            self.check_cancelled()
            name = str(node.get("name", "")).strip() or f"Custom node {index + 1}"
            progress = 88 + (index / max(len(nodes), 1)) * 10
            started = time.monotonic()
            phase = {"text": "starting"}

            def rendered(phase=phase, name=name, index=index, started=started) -> str:
                return (
                    f"Installing {name} (node {index + 1} of {len(nodes)}) — "
                    f"{phase['text']}, {human_duration(time.monotonic() - started)}"
                )

            self.update(
                stage="installing",
                message=rendered(),
                current_file=name,
                file_index=index + 1,
                file_count=len(nodes),
                percent=progress,
                bytes_per_second=0,
                # A node install moves no file bytes, and update() is plain setattr, so
                # without these two the panel keeps whatever the last model download left
                # in them. The customer's screenshot read "8.0 MB / 357.7 MB" during a
                # node install, and later "357.7 MB / 357.7 MB". There is no such file.
                # app.js renders the byte line only when one of them is above zero, so
                # zeroing both hides it - no JavaScript change needed.
                file_downloaded_bytes=0,
                file_total_bytes=0,
            )

            async def tick(rendered=rendered) -> None:
                # Elapsed time is the one number on this panel that cannot lie, and on a
                # slow node it is the difference between a panel that is quiet and a
                # panel that is dead.
                while True:
                    await asyncio.sleep(1)
                    self.update(message=rendered())

            def step(phrase: str, phase=phase, rendered=rendered) -> None:
                phase["text"] = phrase
                self.update(message=rendered())

            ticker = asyncio.create_task(tick())
            failure: Exception | None = None
            try:
                await self._install_custom_node(node, on_step=step)
            except InstallCancelled:
                raise
            except Exception as exc:
                failure = exc
            finally:
                # Dead before anything below writes a message, or its next tick
                # overwrites that message and the panel reports the wrong thing. Same
                # discipline as the aria2c poller's finally, for the same reason.
                ticker.cancel()
                await asyncio.gather(ticker, return_exceptions=True)

            if failure is not None:
                # _install_custom_node records its own timings on the way out, which a
                # raise skips. Only the caller knows this node ended, so it files the
                # record - with the phase timings it does not have left at zero.
                diagnostics.record_node(
                    name=name,
                    total_seconds=time.monotonic() - started,
                    error=str(failure),
                )
                self.add_warning(f"{name}: {failure}")
                self.update(
                    message=f"{name} failed — skipped; continuing setup…",
                    percent=88 + ((index + 1) / max(len(nodes), 1)) * 10,
                )

        self.update(percent=99, message="Finishing workflow setup…")


class ComfyUIUpdateController:
    """Run the explicit sidebar update without borrowing workflow UI state."""

    def __init__(self) -> None:
        self.runner = JobController()
        self.task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        return self.runner.state.export()

    async def start(self) -> dict[str, Any]:
        async with self.lock:
            if self.task and not self.task.done():
                return self.snapshot()
            self.runner.cancel_event = asyncio.Event()
            self.runner.state = JobState(
                status="running",
                workflow_id="force-comfyui-update",
                title="Force update ComfyUI",
                stage="updating",
                message="Checking the official ComfyUI repository…",
                comfy_url=comfy_public_url(),
                started_at=utc_now(),
            )
            self.task = asyncio.create_task(self._run())
            return self.snapshot()

    async def _run(self) -> None:
        try:
            await self.runner._update_comfyui(force=True)
            self.runner.update(
                stage="restarting",
                message="Restarting ComfyUI with the updated dependencies…",
                percent=0,
            )
            await comfy_service_controller.start()
            await comfy_service_controller.wait()
            self.runner.update(
                status="complete",
                stage="complete",
                message="ComfyUI and its dependencies are up to date.",
                percent=100,
                error=None,
                completed_at=utc_now(),
            )
        except Exception as exc:
            self.runner.update(
                status="error",
                stage="error",
                message="ComfyUI could not be updated.",
                error=str(exc) or exc.__class__.__name__,
                completed_at=utc_now(),
            )


def mark_comfy_restart_complete() -> None:
    controller.state.restart_required = False
    controller.state.comfy_restarted = True
    restart_prefix = "Automatic ComfyUI restart:"
    had_restart_warning = any(
        warning.startswith(restart_prefix) for warning in controller.state.warnings
    )
    if had_restart_warning:
        controller.state.warnings = [
            warning
            for warning in controller.state.warnings
            if not warning.startswith(restart_prefix)
        ]
        if controller.state.status == "incomplete" and not controller.state.warnings:
            controller.state.status = "complete"
            controller.state.stage = "complete"
            controller.state.message = "Workflow ready. ComfyUI restarted successfully."
            controller.state.error = None
            controller.state.completed_at = utc_now()
    controller.state.updated_at = utc_now()
    for item in custom_node_controller.items.values():
        if item.restart_required:
            item.restart_required = False
            item.updated_at = utc_now()


comfy_service_controller = ComfyServiceController()
controller = JobController()
custom_model_controller = CustomModelController()
custom_node_controller = CustomNodeController()
comfy_update_controller = ComfyUIUpdateController()
diagnostics = Diagnostics()


def task_is_running(task: asyncio.Task[Any] | None) -> bool:
    return bool(task and not task.done())


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Boot-time housekeeping. Deliberately not module level.

    Anything at module scope runs on `import launcher.app`, which happens on a developer
    machine, in CI, and at pytest collection. Sweeping the filesystem as a side effect of
    an import is the kind of thing that is only noticed once it deletes something.
    """
    where = scratch_dir()
    print(
        f"10sorLabs launcher: staging downloads on {where}"
        if where is not None
        else "10sorLabs launcher: no separate scratch device; "
        "downloads are written beside their destination.",
        flush=True,
    )
    # to_thread so a slow models tree cannot hold up the port binding.
    await asyncio.to_thread(sweep_scratch)
    yield


app = FastAPI(
    title="10sorLabs Model Grabber",
    version="1.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.get("/api/health")
async def health(response: Response) -> dict[str, Any]:
    comfyui_ready = await initial_comfyui_ready()
    strict_readiness = os.getenv("AI1_STRICT_STARTUP_READINESS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    # Compatibility during a rolling image update matters here. Existing images fetch
    # the latest launcher from GitHub at boot, but their baked Docker health check has a
    # 20 second start period. Returning 503 to those images would make them unhealthy in
    # the window between merging this code and publishing the matching image. Only the
    # new image opts into strict readiness; old images still report "starting" in the
    # body but retain their historical 200 liveness response.
    if not comfyui_ready and strict_readiness:
        response.status_code = 503
    return {
        "status": "ok" if comfyui_ready else "starting",
        "catalog": CATALOG_PATH.exists(),
        "comfyui": comfyui_ready,
    }


@app.get("/api/catalog")
async def catalog() -> dict[str, Any]:
    try:
        # Off the event loop: the catalog API call blocks for up to ten seconds.
        return await asyncio.to_thread(public_catalog)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/status")
async def status() -> dict[str, Any]:
    return controller.state.export()


@app.get("/api/diagnostics")
async def diagnostics_endpoint() -> dict[str, Any]:
    """What the last fifty transfers actually did, and what the live one is doing.

    No auth, consistent with every other endpoint here - the pod's proxy URL is the
    boundary. It carries hostnames, byte counts and timings; never a URL and never a
    path, because the answer to "can you send me this" has to be yes.
    """
    return diagnostics.export()


@app.get("/api/diagnostics/report", response_class=PlainTextResponse)
async def diagnostics_report() -> str:
    """The same data as /api/diagnostics, written for a person to read and paste.

    fetch_status blocks for up to ten seconds on a cache miss, so it goes to a thread -
    the same reason /api/account does. A tier we cannot establish is reported as unknown
    rather than guessed at.
    """
    try:
        snapshot = await asyncio.to_thread(account_snapshot)
        tier = str((snapshot.get("status") or {}).get("tier") or "unknown")
    except Exception:  # noqa: BLE001 - a report that omits the tier still helps
        tier = "unknown"
    return render_install_report(diagnostics.export(), tier=tier)


@app.post("/api/install/{workflow_id}")
async def install(workflow_id: str) -> dict[str, Any]:
    if task_is_running(comfy_update_controller.task):
        raise HTTPException(
            status_code=409,
            detail="Wait for the ComfyUI update to finish before installing a workflow.",
        )
    # fresh=True: the URLs the API hands back are time limited.
    catalog_data = await asyncio.to_thread(load_catalog, True)
    workflow = next(
        (item for item in catalog_data["workflows"] if item["id"] == workflow_id),
        None,
    )
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    # Built from the whole catalog: the duplicates worth linking are cross-workflow.
    return await controller.start(workflow, shared_destinations(catalog_data))


@app.post("/api/cancel")
async def cancel() -> dict[str, Any]:
    return await controller.cancel()


@app.get("/api/comfy-restart")
async def comfy_restart_status() -> dict[str, Any]:
    return comfy_service_controller.state.export()


@app.post("/api/comfy-restart")
async def restart_comfy() -> dict[str, Any]:
    if comfy_service_controller.task and not comfy_service_controller.task.done():
        return comfy_service_controller.state.export()
    busy = any(
        task and not task.done()
        for task in (
            controller.task,
            custom_model_controller.worker_task,
            custom_node_controller.worker_task,
            comfy_update_controller.task,
        )
    )
    if busy:
        raise HTTPException(
            status_code=409,
            detail="Wait for the current installation queue to finish before restarting ComfyUI.",
        )
    return await comfy_service_controller.start()


@app.get("/api/comfy-update")
async def comfy_update_status() -> dict[str, Any]:
    return comfy_update_controller.snapshot()


@app.post("/api/comfy-update")
async def force_update_comfy() -> dict[str, Any]:
    busy = any(
        task_is_running(task)
        for task in (
            controller.task,
            custom_model_controller.worker_task,
            custom_node_controller.worker_task,
            comfy_service_controller.task,
        )
    )
    if busy:
        raise HTTPException(
            status_code=409,
            detail="Wait for the current install or restart to finish before updating ComfyUI.",
        )
    return await comfy_update_controller.start()


@app.get("/api/custom-models")
async def custom_models() -> dict[str, Any]:
    return custom_model_controller.snapshot()


@app.post("/api/custom-models")
async def add_custom_model(request: CustomModelRequest) -> dict[str, Any]:
    if task_is_running(comfy_update_controller.task):
        raise HTTPException(
            status_code=409,
            detail="Wait for the ComfyUI update to finish before downloading a model.",
        )
    try:
        return await custom_model_controller.enqueue(request.url, request.location)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/custom-nodes")
async def custom_nodes() -> dict[str, Any]:
    return custom_node_controller.snapshot()


@app.post("/api/custom-nodes")
async def add_custom_node(request: CustomNodeRequest) -> dict[str, Any]:
    if task_is_running(comfy_update_controller.task):
        raise HTTPException(
            status_code=409,
            detail="Wait for the ComfyUI update to finish before installing a custom node.",
        )
    try:
        return await custom_node_controller.enqueue(request.url)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def account_snapshot() -> dict[str, Any]:
    # The credential itself is never part of this, masked or otherwise.
    source = remote.credential_source()
    status = remote.fetch_status()
    return {
        "configured": source != "none",
        "source": source,
        "status": status["data"],
        # Why there is no data, so the panel can tell a revoked credential from an
        # outage and offer sign-in rather than telling the user to wait.
        "service": status["reason"],
    }


@app.get("/api/account")
async def account() -> dict[str, Any]:
    # fetch_status blocks for up to ten seconds, so keep it off the event loop.
    return await asyncio.to_thread(account_snapshot)


@app.post("/api/account/login")
async def account_login(request: AccountLoginRequest) -> dict[str, Any]:
    if remote.credential_source() == "env":
        raise HTTPException(
            status_code=409,
            detail=(
                "This pod's licence key comes from the LCT_LICENSE_KEY template "
                "variable. Remove it to sign in here instead."
            ),
        )

    email = request.email.strip()
    # str(SecretStr(...)) is '**********', so unwrap here rather than in remote.login.
    password = request.password.get_secret_value()
    if not email or not password:
        # Deliberately the same message as a wrong password: telling the two apart
        # would make this an account-enumeration oracle.
        raise HTTPException(status_code=401, detail="Email or password not recognised.")

    result = await asyncio.to_thread(remote.login, email, password)
    if not result.get("ok"):
        error = str(result.get("error", "Account service unavailable."))
        # A missing service is misconfiguration, not a rejected credential.
        status_code = 503 if error == "No account service configured." else 401
        raise HTTPException(status_code=status_code, detail=error)

    # Built from the login result rather than a second fetch_status call: one round
    # trip, and the two answers cannot disagree.
    return {
        "configured": True,
        "source": remote.credential_source(),
        "status": {
            key: result[key]
            for key in ("tier", "email", "expires_at")
            if key in result
        },
        "service": "ok",
    }


@app.post("/api/account/logout")
async def account_logout() -> dict[str, Any]:
    if remote.credential_source() == "env":
        raise HTTPException(
            status_code=409,
            detail=(
                "This pod's licence key comes from the LCT_LICENSE_KEY template "
                "variable. There is nothing to sign out of."
            ),
        )
    remote.write_credential("")
    return await asyncio.to_thread(account_snapshot)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "logo.png", media_type="image/png")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

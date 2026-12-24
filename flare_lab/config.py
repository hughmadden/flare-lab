"""Runtime configuration and target registry (never persists secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TargetConfig:
    """Single configured Flare/Helios target endpoint."""

    alias: str
    base_url: str
    admin_base_url: str | None = None
    hardware_class: str = "unknown"
    model_hint: str = ""
    admin_key_env: str | None = None
    admin_key_file: str | None = None
    serving_key_env: str | None = None
    serving_key_file: str | None = None
    gateway_url: str | None = None
    timeout_s: float = 120.0
    tags: tuple[str, ...] = ()

    def resolve_admin_key(self) -> str | None:
        return _resolve_secret(self.admin_key_env, self.admin_key_file)

    def resolve_serving_key(self) -> str | None:
        return _resolve_secret(self.serving_key_env, self.serving_key_file)

    def public_dict(self) -> dict[str, Any]:
        """Safe descriptor returned to browser clients (zero URLs or keys)."""
        return {
            "alias": self.alias,
            "hardware_class": self.hardware_class,
            "model_hint": self.model_hint,
            "has_admin_auth": self.resolve_admin_key() is not None,
            "has_serving_auth": self.resolve_serving_key() is not None,
            "has_gateway": bool(self.gateway_url),
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class LabConfig:
    """Top-level FlareLab runtime configuration."""

    data_dir: Path
    db_path: Path
    artifacts_dir: Path
    targets: dict[str, TargetConfig] = field(default_factory=dict)
    frontend_dist_dir: Path | None = None
    allowed_local_dirs: tuple[Path, ...] = ()
    api_key: str | None = None
    max_local_file_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap for HTTP jobs

    def effective_allowed_dirs(self) -> tuple[Path, ...]:
        """Directories HTTP-submitted file jobs (`ingest`, `inspect_lora`, `ccf_surgery`, `surgery_*`) may access."""
        if self.allowed_local_dirs:
            return tuple(p.expanduser().resolve() for p in self.allowed_local_dirs)
        return (self.data_dir.expanduser().resolve(),)


def resolve_confined_path(raw_path: str | Path, allowed_dirs: tuple[Path, ...]) -> Path:
    """Resolve `raw_path` and verify it stays strictly within one of `allowed_dirs`."""
    if not allowed_dirs:
        raise PermissionError("No allowed local directories configured for HTTP file access")
    candidate = Path(raw_path).expanduser().resolve()
    for root in allowed_dirs:
        resolved_root = root.expanduser().resolve()
        if candidate.is_relative_to(resolved_root):
            return candidate
    raise PermissionError(
        "Requested path is outside allowed_local_dirs; configure FLARE_LAB_ALLOWED_DIRS or use local CLI"
    )


def _resolve_secret(env_name: str | None, file_path: str | None) -> str | None:
    if env_name:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    if file_path:
        p = Path(file_path).expanduser()
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def load_targets_file(path: Path) -> dict[str, TargetConfig]:
    """Load target endpoint descriptors from YAML without embedding secrets."""
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("targets") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError(f"targets file {path} must define a list under 'targets'")
    out: dict[str, TargetConfig] = {}
    for item in entries:
        if not isinstance(item, dict) or not item.get("alias") or not item.get("base_url"):
            raise ValueError(f"invalid target entry in {path}: missing alias or base_url")
        alias = str(item["alias"]).strip()
        if alias in out:
            raise ValueError(f"duplicate target alias '{alias}' in {path}")
        out[alias] = TargetConfig(
            alias=alias,
            base_url=str(item["base_url"]).rstrip("/"),
            admin_base_url=(
                str(item["admin_base_url"]).rstrip("/") if item.get("admin_base_url") else None
            ),
            hardware_class=str(item.get("hardware_class", "unknown")),
            model_hint=str(item.get("model_hint", "")),
            admin_key_env=item.get("admin_key_env"),
            admin_key_file=item.get("admin_key_file"),
            serving_key_env=item.get("serving_key_env"),
            serving_key_file=item.get("serving_key_file"),
            gateway_url=str(item["gateway_url"]).rstrip("/") if item.get("gateway_url") else None,
            timeout_s=float(item.get("timeout_s", 120.0)),
            tags=tuple(str(t) for t in (item.get("tags") or [])),
        )
    return out


def load_config(
    *,
    data_dir: Path | None = None,
    targets_path: Path | None = None,
    frontend_dist_dir: Path | None = None,
    allowed_local_dirs: tuple[Path, ...] | None = None,
    api_key: str | None = None,
) -> LabConfig:
    """Resolve LabConfig from explicit args or FLARE_LAB_* environment variables."""
    resolved_data = Path(
        data_dir or os.environ.get("FLARE_LAB_DATA_DIR", "./data")
    ).expanduser().resolve()
    resolved_data.mkdir(parents=True, exist_ok=True)
    artifacts_dir = resolved_data / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolved_data / "ledger.db"

    t_path = targets_path or (
        Path(os.environ["FLARE_LAB_TARGETS"]).expanduser()
        if os.environ.get("FLARE_LAB_TARGETS")
        else None
    )
    targets = load_targets_file(t_path) if t_path else {}

    if frontend_dist_dir is None:
        env_dist = os.environ.get("FLARE_LAB_FRONTEND_DIST")
        if env_dist:
            frontend_dist_dir = Path(env_dist).expanduser().resolve()
        else:
            candidate = Path(__file__).resolve().parent.parent / "frontend" / "dist"
            frontend_dist_dir = candidate if candidate.is_dir() else None

    if allowed_local_dirs is None:
        raw_allowed = os.environ.get("FLARE_LAB_ALLOWED_DIRS", "").strip()
        extra = [Path(p).expanduser().resolve() for p in raw_allowed.split(":") if p.strip()]
        allowed_tuple = tuple(dict.fromkeys([resolved_data, *extra]))
    else:
        allowed_tuple = tuple(p.expanduser().resolve() for p in allowed_local_dirs)

    resolved_api_key = api_key if api_key is not None else _resolve_secret(
        "FLARE_LAB_API_KEY", os.environ.get("FLARE_LAB_API_KEY_FILE")
    )

    return LabConfig(
        data_dir=resolved_data,
        db_path=db_path,
        artifacts_dir=artifacts_dir,
        targets=targets,
        frontend_dist_dir=frontend_dist_dir,
        allowed_local_dirs=allowed_tuple,
        api_key=resolved_api_key,
    )

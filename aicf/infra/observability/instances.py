# infra/observability/instances.py
# Cross-process AICF app instance and runtime resource registry.
#
# Each AICF app publishes its deployment metadata, loaded models, peripheral
# resources, and stats to a shared directory (default ~/.aicf/instances/).
# Stale records from exited or killed processes are pruned automatically.

from __future__ import annotations

import atexit
import json
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger("aicf.infra.observability.instances")

DEFAULT_STALE_TTL_S = 60.0
DEFAULT_HEARTBEAT_INTERVAL_S = 5.0


def instances_dir(override: Optional[str | Path] = None) -> Path:
    """Return the runtime instance registry directory."""
    if override:
        p = Path(override).expanduser()
    else:
        raw = os.environ.get("AICF_INSTANCES_DIR", "").strip()
        p = Path(raw).expanduser() if raw else (Path.home() / ".aicf" / "instances")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _pid_alive(pid: Any) -> bool:
    """Return True if the given PID exists on this host."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _sanitize_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name)


@dataclass
class AppInstanceRecord:
    """Runtime deployment and resource snapshot for one AICF app process."""

    app: str
    pid: int
    instance_id: str = ""
    display_name: str = ""
    mode: str = "web"                  # web | cli | daemon | worker
    host: str = ""
    port: Optional[int] = None
    url: str = ""
    admin_url: str = ""
    version: str = ""
    cwd: str = ""
    started_at: float = 0.0
    updated_at: float = 0.0
    status: str = "running"            # running | starting | degraded | stopping
    models: list[dict[str, Any]] = field(default_factory=list)
    peripherals: list[dict[str, Any]] = field(default_factory=list)
    finetune_jobs: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        now = time.time()
        iid = self.instance_id or f"{_sanitize_name(self.app)}-{self.pid}"
        return {
            "app": self.app,
            "instance_id": iid,
            "display_name": self.display_name or self.app,
            "pid": int(self.pid),
            "hostname": socket.gethostname(),
            "mode": self.mode,
            "host": self.host,
            "port": self.port,
            "url": self.url,
            "admin_url": self.admin_url,
            "version": self.version,
            "cwd": self.cwd,
            "started_at": self.started_at or now,
            "updated_at": self.updated_at or now,
            "status": self.status,
            "models": list(self.models),
            "peripherals": list(self.peripherals),
            "finetune_jobs": list(self.finetune_jobs),
            "stats": dict(self.stats),
            "extra": dict(self.extra),
        }


def write_instance_record(
    record: AppInstanceRecord | dict[str, Any],
    *,
    directory: Optional[str | Path] = None,
) -> Path:
    """Atomically write an instance record JSON file."""
    payload = record.to_dict() if isinstance(record, AppInstanceRecord) else dict(record)
    app = _sanitize_name(str(payload.get("app") or "app"))
    pid = int(payload.get("pid") or os.getpid())
    iid = _sanitize_name(str(payload.get("instance_id") or f"{app}-{pid}"))
    payload["instance_id"] = iid
    payload["pid"] = pid
    payload.setdefault("updated_at", time.time())

    root = instances_dir(directory)
    target = root / f"{iid}.json"
    tmp = root / f".{iid}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def remove_instance_record(
    instance_id: str,
    *,
    directory: Optional[str | Path] = None,
) -> None:
    """Remove an instance record file if it exists."""
    try:
        root = instances_dir(directory)
        target = root / f"{_sanitize_name(instance_id)}.json"
        if target.exists():
            target.unlink()
    except Exception:
        pass


def list_active_instances(
    *,
    directory: Optional[str | Path] = None,
    stale_ttl_s: float = DEFAULT_STALE_TTL_S,
    prune_dead: bool = True,
) -> list[dict[str, Any]]:
    """Return all live AICF app instances and optionally prune dead records."""
    if directory is None:
        env_dir = os.environ.get("AICF_INSTANCES_DIR", "").strip()
        p = Path(env_dir).expanduser() if env_dir else (Path.home() / ".aicf" / "instances")
    else:
        p = Path(directory).expanduser()
    if not p.exists():
        return []

    now = time.time()
    results: list[dict[str, Any]] = []
    for f in sorted(p.glob("*.json")):
        if f.name.startswith("."):
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
        except Exception:
            continue

        pid = data.get("pid")
        updated_at = float(data.get("updated_at") or 0.0)
        alive = _pid_alive(pid)
        stale = stale_ttl_s > 0 and updated_at > 0 and (now - updated_at) > stale_ttl_s

        if not alive or (stale and not alive):
            if prune_dead:
                try:
                    f.unlink()
                except Exception:
                    pass
            continue

        data["alive"] = True
        data["stale"] = stale
        data["age_seconds"] = round(max(0.0, now - updated_at), 1) if updated_at else None
        started_at = float(data.get("started_at") or 0.0)
        data["uptime_seconds"] = round(max(0.0, now - started_at), 1) if started_at else None
        results.append(data)

    return results


class AppHeartbeat:
    """Background daemon that periodically publishes an app's runtime snapshot."""

    def __init__(
        self,
        app: str,
        *,
        display_name: str = "",
        mode: str = "web",
        host: str = "",
        port: Optional[int] = None,
        url: str = "",
        admin_url: str = "",
        version: str = "",
        interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
        snapshot_fn: Optional[Callable[[], dict[str, Any]]] = None,
        directory: Optional[str | Path] = None,
    ) -> None:
        self.app = app
        self.pid = os.getpid()
        self.instance_id = f"{_sanitize_name(app)}-{self.pid}"
        self.display_name = display_name or app
        self.mode = mode
        self.host = host
        self.port = port
        self.url = url
        self.admin_url = admin_url
        self.version = version
        self.cwd = os.getcwd()
        self.started_at = time.time()
        self.interval_s = max(1.0, float(interval_s))
        self.snapshot_fn = snapshot_fn
        self.directory = directory

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._atexit_registered = False

    def publish_once(self, status: str = "running") -> Optional[Path]:
        extra_snap: dict[str, Any] = {}
        if self.snapshot_fn is not None:
            try:
                res = self.snapshot_fn()
                if isinstance(res, dict):
                    extra_snap = res
            except Exception as e:
                logger.debug("AppHeartbeat snapshot_fn failed (%s): %s", self.app, e)

        rec = AppInstanceRecord(
            app=self.app,
            instance_id=self.instance_id,
            display_name=self.display_name,
            pid=self.pid,
            mode=extra_snap.get("mode", self.mode),
            host=extra_snap.get("host", self.host),
            port=extra_snap.get("port", self.port),
            url=extra_snap.get("url", self.url),
            admin_url=extra_snap.get("admin_url", self.admin_url),
            version=extra_snap.get("version", self.version),
            cwd=self.cwd,
            started_at=self.started_at,
            updated_at=time.time(),
            status=extra_snap.get("status", status),
            models=list(extra_snap.get("models") or []),
            peripherals=list(extra_snap.get("peripherals") or []),
            finetune_jobs=list(extra_snap.get("finetune_jobs") or []),
            stats=dict(extra_snap.get("stats") or {}),
            extra=dict(extra_snap.get("extra") or {}),
        )
        try:
            return write_instance_record(rec, directory=self.directory)
        except Exception as e:
            logger.debug("AppHeartbeat write failed (%s): %s", self.app, e)
            return None

    def start(self) -> "AppHeartbeat":
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
            self.publish_once(status="running")
            t = threading.Thread(
                target=self._loop,
                name=f"aicf-hb-{self.app}",
                daemon=True,
            )
            t.start()
            self._thread = t
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.publish_once(status="running")

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        remove_instance_record(self.instance_id, directory=self.directory)

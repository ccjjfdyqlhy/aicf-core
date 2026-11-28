from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

from aicf.infra.observability.instances import (
    AppHeartbeat,
    AppInstanceRecord,
    list_active_instances,
    remove_instance_record,
    write_instance_record,
)
from aicf.infra.orchestrator.router import ModelOrchestrator, ModelSourceType, ModelSpec
from aicf.infra.resources.pool import ResourceKind, ResourcePool, ResourceSpec


def test_instance_registry_roundtrip_and_pruning(tmp_path):
    live = AppInstanceRecord(
        app="demo_app",
        pid=os.getpid(),
        display_name="Demo App",
        port=9000,
        models=[{"name": "m1", "loaded": True, "pid": os.getpid()}],
    )
    dead = AppInstanceRecord(
        app="dead_app",
        pid=999997,
        display_name="Dead App",
    )
    write_instance_record(live, directory=tmp_path)
    write_instance_record(dead, directory=tmp_path)

    active = list_active_instances(directory=tmp_path, prune_dead=True)
    assert len(active) == 1
    assert active[0]["app"] == "demo_app"
    assert active[0]["alive"] is True
    assert not (tmp_path / "dead_app-999997.json").exists()


def test_app_heartbeat_publish_and_stop(tmp_path):
    hb = AppHeartbeat(
        app="hb_app",
        display_name="HB App",
        mode="cli",
        snapshot_fn=lambda: {"stats": {"ok": 1}},
        directory=tmp_path,
    )
    path = hb.publish_once()
    assert path is not None and path.exists()

    rows = list_active_instances(directory=tmp_path)
    assert len(rows) == 1
    assert rows[0]["stats"] == {"ok": 1}

    remove_instance_record(hb.instance_id, directory=tmp_path)
    assert list_active_instances(directory=tmp_path) == []


def test_orchestrator_and_pool_expose_runtime_pid_and_port():
    orch = ModelOrchestrator(max_concurrent_slots=1)
    launcher = MagicMock()
    launcher.is_running.return_value = True
    launcher.pid = 43210
    spec = ModelSpec(
        name="local-test",
        source_type=ModelSourceType.LOCAL_LLAMACPP,
        base_url="http://127.0.0.1:8088",
        launcher=launcher,
    )
    orch._specs["local-test"] = spec
    orch._scheduler.register("local-test", spec.base_url, lambda: True, lambda: True)
    orch._scheduler.mark_preloaded("local-test")

    status = orch.status()
    m = status["models"][0]
    assert m["pid"] == 43210
    assert m["port"] == 8088

    pool = ResourcePool(max_concurrent=1)
    pool.register_resource(
        "tts",
        ResourceSpec(
            kind=ResourceKind.TTS,
            display_name="TTS",
            base_url="http://127.0.0.1:9880",
            extra={"pid_fn": lambda: 54321},
        ),
        load_fn=lambda: True,
        unload_fn=lambda: True,
    )
    rows = pool.list_resources()
    assert rows[0]["port"] == 9880
    assert rows[0]["pid"] == 54321

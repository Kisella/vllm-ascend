# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-DP guard on the cloud Worker's runtime connection builder.

The method is extracted from the real source so the guard under test is the
production code, while heavyweight vLLM/torch imports are replaced by
package placeholders. This keeps the test runnable on a CPU-only host.
"""

from __future__ import annotations

import ast
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/worker/lwd_cloud_model/lwd_cloud_worker.py"
HOST_PACKAGE = "vllm_ascend.distributed.lwd_data_plane.host"
CHANNELS_MODULE = f"{HOST_PACKAGE}.lwd_host_channels"


@dataclass(frozen=True, order=True)
class _ConnectionId:
    edge_id: int
    cloud_id: int
    dp_idx: int


class _HostChannels:
    def __init__(self, *, has_io: bool, has_listener: bool, retire_result: bool = True) -> None:
        self._UCX_IOS = {0: object()} if has_io else {}
        self._UCX_LISTENERS = {0: object()} if has_listener else {}
        self.built: list[_ConnectionId] = []
        self.retired: list[_ConnectionId] = []
        self.retire_result = retire_result

    def lwd_host_has_io(self) -> bool:
        return bool(self._UCX_IOS)

    def lwd_add_runtime_connection(self, conn: SimpleNamespace) -> bool:
        self.built.append(conn.connection_id)
        return True

    def lwd_retire_cloud_connection(self, conn: SimpleNamespace) -> bool:
        self.retired.append(conn.connection_id)
        return self.retire_result


def _extract_worker() -> tuple[type, dict]:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LwdCloudWorker")
    method_names = {"lwd_build_runtime_connection", "lwd_retire_runtime_connection"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in method_names]
    smoke = ast.ClassDef(
        name="WorkerSmoke",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                smoke,
            ],
            type_ignores=[],
        )
    )
    data_plane = SimpleNamespace(removed_connections=[])
    data_plane.remove_connection = data_plane.removed_connections.append
    namespace: dict = {
        "Any": object,
        "data_plane": data_plane,
        "lwd_get_data_plane": lambda: data_plane,
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["WorkerSmoke"], namespace


WorkerSmoke, _NAMESPACE = _extract_worker()
OWN_DP = _ConnectionId(1, 0, 0)
OTHER_DP = _ConnectionId(1, 0, 1)


@pytest.fixture(autouse=True)
def _clear_data_plane_calls() -> None:
    _NAMESPACE["data_plane"].removed_connections.clear()


def _install_channels(monkeypatch: pytest.MonkeyPatch, channels: _HostChannels) -> None:
    """Satisfy the method's runtime import without loading the UCX stack."""
    for name in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.lwd_data_plane",
        HOST_PACKAGE,
    ):
        placeholder = types.ModuleType(name)
        placeholder.__path__ = []
        monkeypatch.setitem(sys.modules, name, placeholder)
    monkeypatch.setitem(sys.modules, CHANNELS_MODULE, channels)
    monkeypatch.setattr(
        sys.modules[HOST_PACKAGE],
        "lwd_host_channels",
        channels,
        raising=False,
    )


def _worker(dp_idx: int, *, endpoint: bool = True) -> object:
    worker = WorkerSmoke()
    worker._lwd_dp_idx = dp_idx
    worker._lwd_is_early_recv_endpoint = endpoint
    worker._lwd_connections = ()
    worker._lwd_early_recv_connections = ()
    worker._lwd_up_src_ranks = {}
    return worker


def test_other_dp_connection_is_skipped_without_state_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another DP rank's connection is 'not my job': no state extension,
    no serve-pair build, and a None result distinct from a refusal."""
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0, endpoint=False)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OTHER_DP))

    assert result is None
    assert worker._lwd_connections == ()
    assert worker._lwd_early_recv_connections == ()
    assert channels.built == []


def test_own_dp_connection_extends_state_on_every_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owning DP extends state even on a non-endpoint Worker (no
    IO); it returns None rather than building a serve pair."""
    channels = _HostChannels(has_io=False, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0, endpoint=False)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is None
    assert worker._lwd_connections == (OWN_DP,)
    assert channels.built == []


def test_own_dp_endpoint_builds_the_serve_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owning DP with the shared listener still builds normally and
    registers early-recv state — the guard must not reject it."""
    channels = _HostChannels(has_io=True, has_listener=True)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_connections == (OWN_DP,)
    assert worker._lwd_early_recv_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]


def test_sidecar_endpoint_builds_without_an_engine_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sidecar keeps the listener in the daemon, so IO ownership is the guard."""
    channels = _HostChannels(has_io=True, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_connections == (OWN_DP,)
    assert worker._lwd_early_recv_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]


def test_retire_other_dp_keeps_worker_state_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_up_src_ranks = {OWN_DP: 0}

    result = worker.lwd_retire_runtime_connection(SimpleNamespace(connection_id=OTHER_DP))

    assert result is None
    assert worker._lwd_connections == (OWN_DP,)
    assert worker._lwd_up_src_ranks == {OWN_DP: 0}
    assert channels.retired == []


def test_retire_non_endpoint_removes_state_without_touching_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=False, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0, endpoint=False)
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_up_src_ranks = {OWN_DP: 0}

    result = worker.lwd_retire_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is None
    assert worker._lwd_connections == ()
    assert worker._lwd_up_src_ranks == {}
    assert channels.retired == []
    assert _NAMESPACE["data_plane"].removed_connections == []


def test_retire_endpoint_drops_early_recv_and_serve_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_early_recv_connections = (OWN_DP,)
    worker._lwd_up_src_ranks = {OWN_DP: 0}
    dropped: list[_ConnectionId] = []
    monkeypatch.setattr(worker, "_retire_connection_early_recv", dropped.append, raising=False)

    result = worker.lwd_retire_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert dropped == [OWN_DP]
    assert worker._lwd_connections == ()
    assert worker._lwd_up_src_ranks == {}
    assert channels.retired == [OWN_DP]
    assert _NAMESPACE["data_plane"].removed_connections == [OWN_DP]


def test_retire_endpoint_without_local_io_is_idempotent_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=True, has_listener=False, retire_result=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)
    worker._lwd_connections = (OWN_DP,)
    worker._lwd_early_recv_connections = (OWN_DP,)
    dropped: list[_ConnectionId] = []
    monkeypatch.setattr(worker, "_retire_connection_early_recv", dropped.append, raising=False)

    result = worker.lwd_retire_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert dropped == [OWN_DP]
    assert channels.retired == [OWN_DP]
    assert _NAMESPACE["data_plane"].removed_connections == [OWN_DP]


def test_last_io_endpoint_can_rebuild_after_retirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels = _HostChannels(has_io=False, has_listener=False)
    _install_channels(monkeypatch, channels)
    worker = _worker(dp_idx=0)

    result = worker.lwd_build_runtime_connection(SimpleNamespace(connection_id=OWN_DP))

    assert result is True
    assert worker._lwd_connections == (OWN_DP,)
    assert channels.built == [OWN_DP]

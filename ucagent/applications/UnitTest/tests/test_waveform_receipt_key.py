# -*- coding: utf-8 -*-
"""Tests for the storage location of the WaveInfo receipt signing key."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path

import pytest

from unit_test.waveform import WaveInfo


def _tool(workspace: Path) -> WaveInfo:
    return WaveInfo(workspace=str(workspace), test_dir=".", dut_name="Demo")


def _sign(tool: WaveInfo, receipt: dict, key: bytes) -> str:
    return hmac.new(
        key,
        tool._canonical_receipt(receipt),
        hashlib.sha256,
    ).hexdigest()


def test_receipt_key_is_stored_outside_the_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool = _tool(workspace)

    key = tool._read_receipt_key(create=True)
    key_path = tool._receipt_key_path()

    assert len(key) == 32
    assert key_path.is_file()
    assert workspace not in key_path.parents
    assert key_path.parent == Path(os.environ["UCAGENT_WAVEINFO_KEY_DIR"])


def test_receipt_key_directory_inside_the_workspace_is_rejected(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv(
        "UCAGENT_WAVEINFO_KEY_DIR",
        str(workspace / ".ucagent" / "waveinfo_keys"),
    )

    with pytest.raises(ValueError, match="must stay outside the workspace"):
        _tool(workspace)


def test_legacy_workspace_key_is_migrated_without_invalidating_receipts(tmp_path):
    workspace = tmp_path / "ws"
    legacy = workspace / ".ucagent" / ".waveinfo_receipt_key"
    legacy.parent.mkdir(parents=True)
    key = bytes(range(32))
    legacy.write_text(key.hex(), encoding="ascii")

    tool = _tool(workspace)
    receipt = {
        "receipt_id": "ab" * 16,
        "scope_identity": tool._receipt_scope_identity(),
        "arguments": {"test_case_name": "tc_migrated"},
        "result": {"success": True},
        "recorded_at": "2026-01-01T00:00:00Z",
    }
    receipt["integrity_hmac"] = _sign(tool, receipt, key)
    store = tool._receipt_store_path()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scope_identity": tool._receipt_scope_identity(),
                "receipts": [receipt],
            }
        ),
        encoding="utf-8",
    )

    resumed = _tool(workspace)

    assert [item["receipt_id"] for item in resumed.analysis_receipts] == [
        receipt["receipt_id"]
    ]
    assert resumed._receipt_key_path().is_file()
    assert not legacy.exists()


def test_each_workspace_gets_its_own_receipt_key(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    first_key = _tool(first)._read_receipt_key(create=True)
    second_key = _tool(second)._read_receipt_key(create=True)

    assert first_key != second_key

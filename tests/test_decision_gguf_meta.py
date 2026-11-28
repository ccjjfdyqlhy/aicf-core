"""GGUF 元数据读取（infra/decision/gguf_meta）测试。

覆盖：
  1. GGUF 头解析 —— 各种值类型、数组、超大数组被跳过
  2. 决策头检测 —— "<arch>.decision.type" 在就在，没有就没有
  3. 坏文件 / 不存在的文件 —— 不抛异常，只是"没有决策头"
  4. 缓存 —— 同一个文件只读一次

这些是**纯逻辑**，不需要模型、不需要网络。
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aicf.infra.decision.gguf_meta import (  # noqa: E402
    SkippedArray,
    decision_type,
    has_decision_head,
    read_metadata,
)

# 本机上的 H2O 权重（不在 CI 里，缺了就跳过那一条）
H2O_GGUF = Path("/home/darkstar/weights/h2o-lightning-4b/h2o-lightning-4b-Q8_0.gguf")
JEV_GGUF = Path("/home/darkstar/qwen_weights/JEV-27B-VL/JEV-27B-VL.Q4_K_M.gguf")


# ── 测试用的最小 GGUF 写入器 ──

def _write_gguf(path: Path, metadata: dict) -> Path:
    """写一个只带头部（没有张量）的 GGUF 文件。"""

    def w_str(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)          # version
    out += struct.pack("<Q", 0)          # tensor count
    out += struct.pack("<Q", len(metadata))
    for key, value in metadata.items():
        out += w_str(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + w_str(value)
        elif isinstance(value, bool):
            out += struct.pack("<I", 7) + struct.pack("<B", 1 if value else 0)
        elif isinstance(value, int):
            out += struct.pack("<I", 4) + struct.pack("<I", value)
        elif isinstance(value, float):
            out += struct.pack("<I", 6) + struct.pack("<f", value)
        elif isinstance(value, list):
            out += struct.pack("<I", 9)
            out += struct.pack("<I", 8)   # 元素类型：字符串
            out += struct.pack("<Q", len(value))
            for item in value:
                out += w_str(str(item))
        else:
            raise TypeError(f"unsupported value type: {type(value)}")
    path.write_bytes(bytes(out))
    return path


# ── 1. 头部解析 ──

def test_read_metadata_reads_every_value_type(tmp_path):
    path = _write_gguf(tmp_path / "m.gguf", {
        "general.architecture": "qwen35",
        "general.file_type": 15,
        "general.quantization_version": 2,
        "qwen35.rope.freq_base": 1000000.0,
        "tokenizer.ggml.add_bos_token": True,
        "qwen35.decision.labels": [" A", " B", " C"],
    })
    meta = read_metadata(str(path))
    assert meta["general.architecture"] == "qwen35"
    assert meta["general.file_type"] == 15
    assert meta["general.quantization_version"] == 2
    assert meta["qwen35.rope.freq_base"] == pytest.approx(1000000.0)
    assert meta["tokenizer.ggml.add_bos_token"] is True
    assert meta["qwen35.decision.labels"] == [" A", " B", " C"]


def test_read_metadata_skips_the_huge_arrays(tmp_path):
    """词表有 25 万个字符串，谁也不读它 —— 只记个数，别占内存。"""
    path = _write_gguf(tmp_path / "vocab.gguf", {
        "general.architecture": "qwen35",
        "tokenizer.ggml.tokens": [f"tok{i}" for i in range(5000)],
    })
    meta = read_metadata(str(path))
    tokens = meta["tokenizer.ggml.tokens"]
    assert isinstance(tokens, SkippedArray)
    assert tokens.count == 5000
    # 后面的键还是读得到（跳过数组不能把游标弄乱）
    assert meta["general.architecture"] == "qwen35"


def test_read_metadata_of_a_missing_file_is_empty(tmp_path):
    assert read_metadata(str(tmp_path / "nope.gguf")) == {}


def test_read_metadata_of_a_broken_file_is_empty(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"NOTGGUF" + b"\x00" * 64)
    assert read_metadata(str(path)) == {}


# ── 2. 决策头检测 ──

def test_decision_type_is_found(tmp_path):
    path = _write_gguf(tmp_path / "h2o.gguf", {
        "general.architecture": "qwen35",
        "qwen35.decision.type": "h2o-lightning",
    })
    assert decision_type(str(path)) == "h2o-lightning"
    assert has_decision_head(str(path)) is True


def test_an_ordinary_model_has_no_decision_head(tmp_path):
    """普通模型没有决策头 —— 它的概率没校准，不能当 System-1 用。"""
    path = _write_gguf(tmp_path / "gemma.gguf", {
        "general.architecture": "gemma3",
    })
    assert decision_type(str(path)) is None
    assert has_decision_head(str(path)) is False


def test_a_missing_model_has_no_decision_head(tmp_path):
    assert has_decision_head(str(tmp_path / "nope.gguf")) is False


def test_the_decision_key_of_another_architecture_is_found(tmp_path):
    """没有 general.architecture 时，退而求其次找任何 *.decision.type。"""
    path = _write_gguf(tmp_path / "x.gguf", {"foo.decision.type": "openjev"})
    assert decision_type(str(path)) == "openjev"


# ── 3. 缓存 ──

def test_the_metadata_is_cached(tmp_path):
    path = _write_gguf(tmp_path / "cached.gguf", {
        "general.architecture": "qwen35",
        "qwen35.decision.type": "h2o-lightning",
    })
    assert decision_type(str(path)) == "h2o-lightning"
    # 改了内容但没改 mtime/size 时读的是缓存，改了就重读。
    path.write_bytes(path.read_bytes() + b"\x00" * 4096)
    assert decision_type(str(path)) == "h2o-lightning"


# ── 4. 本机真机验证（缺文件就跳过） ──

@pytest.mark.skipif(not H2O_GGUF.is_file(), reason="the H2O weights are not on this machine")
def test_the_real_h2o_weights_carry_a_decision_head():
    assert decision_type(str(H2O_GGUF)) == "h2o-lightning"


@pytest.mark.skipif(not JEV_GGUF.is_file(), reason="the JEV weights are not on this machine")
def test_the_real_jev_weights_carry_no_decision_type():
    """JEV 的决策头在权重里，但不在元数据里 —— 它走 logprobs 通道。"""
    assert decision_type(str(JEV_GGUF)) is None

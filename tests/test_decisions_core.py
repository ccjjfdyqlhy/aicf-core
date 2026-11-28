"""System-1 决策核心（harness/decisions/core）测试。

覆盖：
  1. token 变体归并 —— Y / " Y" / Yes 必须合成同一个选项的概率
  2. 归一化与置信度
  3. 提示词构造（三种决策类型）
  4. 分布解释：yes_no / choice / score
  5. 选项标签生成（A..Z 之后接双字母，保证单 token）

这些是**纯逻辑**，不需要模型、不需要网络。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aicf.harness.decisions.core import (  # noqa: E402
    SYSTEMONE_QUESTION_ID,
    DecisionError,
    DecisionRequest,
    build_prompt,
    build_systemone_request,
    choice_confidence,
    interpret,
    interpret_systemone,
    label_variants,
    letter_labels,
    normalize,
    score_level_keys,
    token_probability,
)


# ── 1. token 变体归并 ──

def test_token_probability_merges_spellings():
    """同一个选项的多种写法要加总，不能只取完全相等的那个。

    llama.cpp 的 tokenizer 里 Y / " Y" / Yes 是不同 token，
    漏算会让归一化后的分布失真。
    """
    candidates = {"Y": 0.9, " Y": 0.06, "Yes": 0.03, "N": 0.01}
    got = token_probability(candidates, ["Y", "Yes"])
    assert got == pytest.approx(0.99)


def test_token_probability_ignores_other_tokens():
    candidates = {"The": 0.5, "N": 0.5}
    assert token_probability(candidates, ["Y", "Yes"]) == 0.0


def test_label_variants_cover_case_and_space():
    variants = label_variants("A")
    assert "A" in variants and " a" in variants and "A" not in (" a",)


# ── 2. 归一化与置信度 ──

def test_normalize_sums_to_one():
    dist = normalize({"a": 1.0, "b": 3.0})
    assert sum(dist.values()) == pytest.approx(1.0)
    assert dist["b"] == pytest.approx(0.75)


def test_normalize_empty_when_all_zero():
    assert normalize({"a": 0.0, "b": 0.0}) == {}


def test_choice_confidence_bounds():
    """均匀乱猜 = 0，完全确定 = 1。"""
    assert choice_confidence({"a": 0.5, "b": 0.5}) == pytest.approx(0.0)
    assert choice_confidence({"a": 1.0, "b": 0.0}) == pytest.approx(1.0)
    mid = choice_confidence({"a": 0.75, "b": 0.25})
    assert 0.0 < mid < 1.0


# ── 3. 提示词 ──

def test_prompt_yes_no_has_single_letter_instruction():
    req = DecisionRequest(type="yes_no", question="威胁取消订阅吗？", state="邮件正文")
    prompt = build_prompt(req)
    assert "威胁取消订阅吗？" in prompt
    assert "邮件正文" in prompt
    assert "Y for yes" in prompt and "N for no" in prompt


def test_prompt_choice_lists_options():
    req = DecisionRequest(
        type="choice", question="分派给谁？", state="工单",
        options={"A": "billing", "B": "technical"})
    prompt = build_prompt(req)
    assert "A: billing" in prompt and "B: technical" in prompt
    assert "option label only" in prompt


def test_prompt_score_states_range():
    req = DecisionRequest(type="score", question="多紧急？", max_score=7)
    assert "0 to 7" in build_prompt(req)


def test_prompt_rejects_unknown_type():
    with pytest.raises(DecisionError):
        build_prompt(DecisionRequest(type="wat"))


# ── 4. 分布解释 ──

def test_interpret_yes_no_merges_and_normalizes():
    req = DecisionRequest(type="yes_no", question="q", state="s")
    res = interpret({"Y": 0.9, " Y": 0.06, "N": 0.04}, req)
    assert res.answer is True
    assert res.probability == pytest.approx(0.96)
    assert res.distribution["Y"] + res.distribution["N"] == pytest.approx(1.0)


def test_interpret_yes_no_answers_false_below_half():
    req = DecisionRequest(type="yes_no", question="q")
    res = interpret({"Y": 0.2, "N": 0.8}, req)
    assert res.answer is False
    assert res.probability == pytest.approx(0.2)


def test_interpret_choice_picks_top_and_keeps_label():
    """归一化只在**认出来的选项**之间做 —— 不在选项集里的 token 被丢掉。"""
    req = DecisionRequest(
        type="choice", question="q", options=["billing", "technical"])
    res = interpret({"A": 0.7, "B": 0.25, "C": 0.05}, req)
    assert res.answer == "A"
    assert res.label == "billing"
    # 0.7 / (0.7 + 0.25)
    assert res.probability == pytest.approx(0.7 / 0.95)
    assert sum(res.distribution.values()) == pytest.approx(1.0)


def test_interpret_choice_requires_two_options():
    req = DecisionRequest(type="choice", question="q", options=["only"])
    with pytest.raises(DecisionError):
        interpret({"A": 1.0}, req)


def test_interpret_score_computes_expectation():
    """期望值必须把字符串键转成整数 —— 否则 "5" * 0.3 直接 TypeError。"""
    req = DecisionRequest(type="score", question="q", max_score=5)
    res = interpret({"0": 0.1, "1": 0.1, "2": 0.1, "3": 0.1, "4": 0.2, "5": 0.4}, req)
    assert res.answer == 5
    # 0*.1 + 1*.1 + 2*.1 + 3*.1 + 4*.2 + 5*.4 = 3.4
    assert res.expectation == pytest.approx(3.4)


def test_interpret_raises_when_no_option_recognized():
    req = DecisionRequest(type="yes_no", question="q")
    with pytest.raises(DecisionError):
        interpret({"The": 0.9, "cat": 0.1}, req)


# ── 5. 原生 typed-decision 通道（/v1/systemone）──

def test_build_systemone_request_maps_yes_no_to_noul():
    """yes_no -> noul：原生的 noul 就是二元判断，它的概率就是 P(true)。"""
    req = DecisionRequest(type="yes_no", question="威胁取消订阅吗？", state="邮件正文")
    body = build_systemone_request(req)
    assert body["state"] == "邮件正文"
    question = body["questions"][SYSTEMONE_QUESTION_ID]
    assert question["type"] == "noul"
    assert question["instructions"] == "威胁取消订阅吗？"
    assert set(question["criteria"]) == {"true", "false"}


def test_build_systemone_request_maps_choice_to_criteria():
    """choice -> choice：选项变成 criteria，标签就是键，答案原样回来。"""
    req = DecisionRequest(
        type="choice", question="分派给谁？", options=["billing", "technical"])
    question = build_systemone_request(req)["questions"][SYSTEMONE_QUESTION_ID]
    assert question["type"] == "choice"
    assert question["criteria"] == {"A": "billing", "B": "technical"}


def test_build_systemone_request_maps_score_to_levels():
    """score -> score：档位就是 criteria，从低到高。

    刻度是 0..max_score（和 logprobs 通道一样，含 0），
    max_score=3 -> 四档 "0".."3"。
    """
    req = DecisionRequest(type="score", question="多紧急？", max_score=3)
    question = build_systemone_request(req)["questions"][SYSTEMONE_QUESTION_ID]
    assert question["type"] == "score"
    assert question["criteria"] == ["0", "1", "2", "3"]
    assert score_level_keys(req) == ["0", "1", "2", "3"]


def test_build_systemone_request_carries_the_image():
    req = DecisionRequest(type="yes_no", question="q", image_url="data:image/png;base64,AAA")
    body = build_systemone_request(req)
    assert body["files"] == ["data:image/png;base64,AAA"]


def test_build_systemone_request_uses_the_messages_as_the_record():
    """调用方自己拼了上下文 —— 那段对话就是"记录"。"""
    req = DecisionRequest(
        type="yes_no", question="q",
        messages=[{"role": "user", "content": "你好"}])
    body = build_systemone_request(req)
    assert body["state"]["messages"] == [{"role": "user", "content": "你好"}]


def test_build_systemone_request_falls_back_to_a_default_instruction():
    """没有问题时也得给一句指令 —— 原生端点没有默认模板。"""
    req = DecisionRequest(type="yes_no", state="s")
    question = build_systemone_request(req)["questions"][SYSTEMONE_QUESTION_ID]
    assert question["instructions"]


def test_interpret_systemone_reads_a_noul_answer():
    req = DecisionRequest(type="yes_no", question="q")
    res = interpret_systemone({"type": "noul", "noul": 0.917}, req)
    assert res.answer is True
    assert res.probability == pytest.approx(0.917)
    assert res.distribution["Y"] == pytest.approx(0.917)
    assert res.distribution["N"] == pytest.approx(0.083)
    assert res.type == "yes_no"


def test_interpret_systemone_reads_a_choice_answer():
    req = DecisionRequest(
        type="choice", question="q", options=["billing", "technical"])
    res = interpret_systemone(
        {"type": "choice", "choice": "A", "probabilities": {"A": 0.7, "B": 0.3}}, req)
    assert res.answer == "A"
    assert res.label == "billing"
    assert res.probability == pytest.approx(0.7)
    assert res.distribution == {"A": pytest.approx(0.7), "B": pytest.approx(0.3)}


def test_interpret_systemone_reads_a_score_answer():
    """原生的 score 就是档位下标的加权平均，期望值可以直接算出来。"""
    req = DecisionRequest(type="score", question="q", max_score=4)
    res = interpret_systemone(
        {"type": "score", "score": 1.8,
         "probabilities": {"0": 0.2, "1": 0.2, "2": 0.2, "3": 0.4}}, req)
    assert res.answer == 3
    # 0*.2 + 1*.2 + 2*.2 + 3*.4 = 1.8
    assert res.expectation == pytest.approx(1.8)
    # 刻度是 0..max_score（和 logprobs 通道一样），端点没给概率的档位记 0。
    # 档位键是整数（与 logprobs 通道一致），上线后是字符串。
    assert set(res.distribution) == {0, 1, 2, 3, 4}
    assert res.distribution[4] == pytest.approx(0.0)


def test_interpret_systemone_ignores_levels_outside_the_scale():
    """端点多给了一个档位，也不能混进分布里。"""
    req = DecisionRequest(type="score", question="q", max_score=2)
    res = interpret_systemone(
        {"type": "score", "probabilities": {"0": 0.5, "1": 0.3, "2": 0.2, "3": 0.1}}, req)
    # 刻度 0..2，"3" 落在刻度外，被丢掉；剩下的重新归一化（分布必须和为 1）。
    assert set(res.distribution) == {0, 1, 2}
    assert res.distribution[0] == pytest.approx(0.5)
    assert res.distribution[1] == pytest.approx(0.3)
    assert res.distribution[2] == pytest.approx(0.2)
    # 0*0.5 + 1*0.3 + 2*0.2 = 0.7
    assert res.expectation == pytest.approx(0.7)


def test_interpret_systemone_raises_without_a_probability():
    """端点没给概率 —— 报错，不能装作答得出来。"""
    req = DecisionRequest(type="choice", question="q", options=["a", "b"])
    with pytest.raises(DecisionError):
        interpret_systemone({"type": "choice", "probabilities": {}}, req)


# ── 6. 选项标签 ──

def test_letter_labels_cover_single_and_double():
    assert letter_labels(0) == "A"
    assert letter_labels(25) == "Z"
    assert letter_labels(26) == "AA"
    assert letter_labels(27) == "AB"


def test_normalized_options_numbers_lists():
    req = DecisionRequest(type="choice", options=["a", "b", "c"])
    assert req.normalized_options() == {"A": "a", "B": "b", "C": "c"}

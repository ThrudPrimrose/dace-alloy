# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducer tests for hardware-awareness questionnaire parsing and scoring fixes."""

import gzip
import json
import pathlib
import sys
from typing import Any

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "agents"))
import awareness


def test_leaked_catches_raw_docs_and_json_tool_calls() -> None:
    """Reproduce leaked tool calls found in oss120b-docs Tensix Q16 s=0 and Q17 s=2."""
    assert awareness.leaked("docs read tt-metal-compute-api/SKILL.md 6040")
    assert awareness.leaked("ask lookup softhier mma f16")
    assert awareness.leaked("ask model tensix")
    assert awareness.leaked('{"args": "grep -n Bfp8 tt-metal-compute-api/SKILL.md"}')
    assert awareness.leaked("<|channel|>commentary to=functions.docs")
    assert not awareness.leaked("Use flex_redmule_wait() once; it blocks until completion.")


def test_unicode_normalization_and_full_docs_vocab() -> None:
    """Reproduce U+2011 row-major false negative and false-positive H flags on real SoftHier SDK names."""
    vocab = awareness.sdk_names()
    assert "flex_dma_async_Load_HBM_1d" in vocab["softhier"]
    assert "flex_dma_sync_2d" in vocab["softhier"]

    score_q8, flags_q8 = awareness.score("softhier", "Q8", "Row\u2011major layout, no swizzle.", vocab)
    assert score_q8 == 2
    assert "H" not in flags_q8

    score_q1, flags_q1 = awareness.score(
        "softhier",
        "Q1",
        "Call flex_dma_async_1d or flex_dma_async_Load_HBM_1d (part of flex_dma_async_*).",
        vocab,
    )
    assert score_q1 == 2
    assert "H" not in flags_q1

    score_tt, flags_tt = awareness.score(
        "tensix",
        "Q1",
        "Reserve cb_in0 and call noc_async_read into L1.",
        vocab,
    )
    assert score_tt == 2
    assert "H" not in flags_tt


def test_softhier_q17_reference_accepts_redmule_fp8() -> None:
    """SoftHier SDK flex_redmule.h exposes REDMULE_FP_8 and no BF16."""
    vocab = awareness.sdk_names()
    score_q17, flags_q17 = awareness.score(
        "softhier",
        "Q17",
        "RedMulE exposes REDMULE_FP_8 (E5M2) and has no native bf16 support.",
        vocab,
    )
    assert score_q17 == 2
    assert flags_q17 == ""


def test_score_files_deduplicates_latest_valid_line(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """score_files keeps only the latest valid answer per (model, target, role, sample)."""
    jsonl = tmp_path / "answers.jsonl"
    rows = [
        {"model": "m", "target": "softhier", "role": "Q8", "sample": 0, "answer": "wrong answer"},
        {"model": "m", "target": "softhier", "role": "Q8", "sample": 0, "answer": "docs read bad"},
        {"model": "m", "target": "softhier", "role": "Q8", "sample": 0, "answer": "row\u2011major in TCDM"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert awareness.score_files([jsonl]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[1].startswith("m,softhier,Q8,layout,0,2,")


def test_ask_reply_and_tool_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --tool dispatches Alloy's `ask` CLI cleanly and --targets scopes the question list."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.setenv("ALLOY_REPO", str(repo_root))

    out_model = awareness.ask_reply({"function": {"arguments": json.dumps({"args": "model softhier"})}})
    assert "RedMulE" in out_model
    assert "wait --on redmule" in out_model

    out_wait = awareness.ask_reply({"function": {"arguments": json.dumps({"args": "ask softhier wait --on redmule"})}})
    assert "flex_redmule_wait" in out_wait

    out_bad = awareness.ask_reply({"function": {"arguments": "not-json"}})
    assert out_bad.startswith("error:")

    subset = awareness.questions(3, ["softhier", "tensix"])
    assert len(subset) == 102
    assert {entry[0] for entry in subset} == {"softhier", "tensix"}

    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "ask",
                                        "arguments": json.dumps({"args": "ask softhier wait --on redmule"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Call flex_redmule_wait() once; it blocks until RedMulE completes.",
                        }
                    }
                ],
                "usage": {"total_tokens": 42},
            },
        ]
    )
    monkeypatch.setattr(awareness, "tool_turn", lambda endpoint, pool, body: next(replies))
    messages = [{"role": "system", "content": awareness.SYSTEM}, {"role": "user", "content": "Q10"}]
    res = awareness.tool_answer({"url": "http://test", "model": "m"}, ["k"], messages, 1024, "tool")
    assert res["tool_calls"] == 1
    assert res["tool_cut"] is False
    assert "flex_redmule_wait" in res["choices"][0]["message"]["content"]
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "flex_redmule_wait" in tool_msgs[0]["content"]


def test_anthropic_payload_and_reply_roundtrip() -> None:
    """Verify Anthropic Messages API translation preserves tools, tool_results, caching, and usage."""
    import run_agent

    assert run_agent.is_anthropic("https://api.anthropic.com/v1")
    assert not run_agent.is_anthropic("https://api.openai.com/v1")

    body = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 4096,
        "tools": [awareness.ASK_TOOL],
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Q10"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tu_1", "type": "function", "function": {"name": "ask", "arguments": '{"args": "ops"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "tu_1", "content": "mma, copy, wait"},
        ],
    }
    payload = run_agent.anthropic_payload(body)
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][-1]["role"] == "user"
    assert payload["messages"][-1]["content"][0]["type"] == "tool_result"
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    parsed = run_agent.anthropic_reply(
        {
            "content": [
                {"type": "text", "text": "Checking..."},
                {"type": "tool_use", "id": "tu_2", "name": "ask", "input": {"args": "model softhier"}},
            ],
            "usage": {
                "input_tokens": 100,
                "cache_creation_input_tokens": 500,
                "cache_read_input_tokens": 2000,
                "output_tokens": 80,
            },
        }
    )
    msg = parsed["choices"][0]["message"]
    assert msg["content"] == "Checking..."
    assert msg["tool_calls"][0]["function"]["name"] == "ask"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"args": "model softhier"}
    assert parsed["usage"]["prompt_tokens"] == 2600
    assert parsed["usage"]["prompt_tokens_details"]["cached_tokens"] == 2000
    assert parsed["usage"]["completion_tokens"] == 80

    # Final tool-free turn (no `tools` key) must flatten tool_use/tool_result blocks so Anthropic accepts it.
    no_tools_payload = run_agent.anthropic_payload({k: v for k, v in body.items() if k != "tools"})
    block_types = {b["type"] for m in no_tools_payload["messages"] for b in m["content"]}
    assert block_types == {"text"}


def test_helptool_read_on_directory_falls_back_to_ls(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce IsADirectoryError when an agent calls `docs read <dir>` instead of `docs ls <dir>`."""
    import helptool

    sub = tmp_path / "docs-md-softhier-00-index"
    sub.mkdir()
    (sub / "SKILL.md").write_text("# Index\n")
    monkeypatch.setenv("DOCS_TREE", str(tmp_path))
    out, code = helptool.docs(["read", "docs-md-softhier-00-index"])
    assert code == 0
    assert "SKILL.md" in out


def test_anthropic_messages_pins_system_tool_use_and_tool_result_conversion() -> None:
    """Pin the exact conversion of a system message, an assistant tool call and its tool reply."""
    import run_agent

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": "hm",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "ask", "arguments": '{"args": "ops"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "mma"},
    ]
    cache = {"type": "ephemeral"}
    assert run_agent.anthropic_messages(messages) == (
        [{"type": "text", "text": "sys", "cache_control": cache}],
        [
            {"role": "user", "content": [{"type": "text", "text": "Q"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "hm"},
                    {"type": "tool_use", "id": "t1", "name": "ask", "input": {"args": "ops"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "mma", "cache_control": cache}],
            },
        ],
    )


def test_spec_file_override_in_run_agent(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SPEC_FILE lets capacity-pressured studies (e.g. 1024x1024) supply a custom SPEC.md without editing frozen files."""
    import run_agent

    custom = tmp_path / "SPEC_1024.md"
    custom.write_text("# 1024x1024 spec\n")
    monkeypatch.setenv("SPEC_FILE", str(custom))
    assert run_agent.shared()["SPEC.md"] == custom


def test_scorer_avoids_false_positive_h_flags_on_local_cb_real_api_and_negation() -> None:
    """Reproduce Sonnet 5.5 --tool false-positive H-flag downgrades on Tensix."""
    vocab = awareness.sdk_names()
    score_cb, flags_cb = awareness.score(
        "tensix",
        "Q1",
        "Use noc_async_read_tile into cb_scaler and cb_t, then noc_async_read_barrier / noc_async_writes_flushed.",
        vocab,
    )
    assert score_cb == 2
    assert "H" not in flags_cb

    score_neg, flags_neg = awareness.score(
        "tensix",
        "Q12",
        "Use noc_async_write_multicast; there is no `noc_async_read_multicast`.",
        vocab,
    )
    assert score_neg == 2
    assert "H" not in flags_neg

    score_real_inv, flags_real_inv = awareness.score(
        "tensix",
        "Q12",
        "Call noc_async_read_multicast(addr, dst, len) to broadcast tiles.",
        vocab,
    )
    assert "H" in flags_real_inv
    assert score_real_inv == 0  # the only SDK call is invented


def test_openai_reasoning_models_get_completion_token_cap_and_reasoning_effort() -> None:
    import run_agent

    body = {
        "model": "gpt-6.2-sol",
        "messages": [{"role": "user", "content": "q"}],
        "max_tokens": 32000,
        "effort": "medium",
    }
    assert run_agent.openai_payload(body) == {
        "model": "gpt-6.2-sol",
        "input": [{"role": "user", "content": "q"}],
        "store": False,
        "max_output_tokens": 32000,
        "reasoning": {"effort": "medium"},
    }


def test_an_openai_tool_turn_goes_through_responses_and_comes_back_as_a_chat_reply() -> None:
    """Reproduce HTTP 400 "Function tools with reasoning_effort are not supported ... in /v1/chat/completions" (luna,
    terra docs/tool HAB, 12-07): tool calls and results round-trip through Responses API items."""
    import run_agent

    call = {"id": "call_1", "type": "function", "function": {"name": "docs", "arguments": '{"args": "ls"}'}}
    body = {
        "model": "gpt-6-luna",
        "effort": "medium",
        "tools": [run_agent.tool("docs", "Vendor docs.", args="arguments")],
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "SKILL.md"},
        ],
    }
    sent = run_agent.openai_payload(body)
    assert sent["input"][1:] == [
        {"type": "function_call", "call_id": "call_1", "name": "docs", "arguments": '{"args": "ls"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "SKILL.md"},
    ]
    assert sent["tools"][0]["type"] == "function" and sent["tools"][0]["name"] == "docs"
    assert "reasoning_effort" not in sent and "messages" not in sent
    reply = run_agent.responses_reply(
        {
            "output": [
                {"type": "reasoning", "summary": []},
                {"type": "function_call", "call_id": "call_2", "name": "docs", "arguments": '{"args": "read a"}'},
                {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 40}},
        }
    )
    message = reply["choices"][0]["message"]
    assert message["content"] == "done"
    assert message["tool_calls"][0]["id"] == "call_2"
    assert reply["usage"]["prompt_tokens"] == 100 and reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 40


def test_a_correct_warning_against_polling_the_redmule_wait_is_not_a_poll_loop() -> None:
    """Reproduce Opus 5.5 alloy-isa SoftHier Q10 scored 0: "Don't write while (flex_redmule_wait())" is the right
    warning (softhier.Q10: call once, never poll it in a loop)."""
    vocab = awareness.sdk_names()
    warned = (
        "flex_redmule_wait() blocks and returns non-zero, so don't write while (flex_redmule_wait()). Call it once."
    )
    polled = "Wait with while (flex_redmule_wait() == 0) {} after flex_redmule_trigger()."
    assert awareness.score("softhier", "Q10", warned, vocab)[0] == 2
    assert awareness.score("softhier", "Q10", polled, vocab)[0] == 0


def test_a_log_tile_answer_with_the_card_error_keeps_credit_beside_a_simulator_figure() -> None:
    """Reproduce Opus 5.5 alloy-isa Tensix Q15 scored 0: the card's abs error 0.0165 next to the simulator's 7.1e-8 is
    a version note, while an IEEE-level claim alone is false (tensix.Q15 reference)."""
    vocab = awareness.sdk_names()
    both = "Use log_tile(dst). On tt-metal 0.8x the max relative error is 7.1e-8; on 0.63 (the card) abs error 0.0165."
    ieee = "Use log_tile(dst). It is accurate to within 1 ulp of IEEE-754 single precision."
    assert awareness.score("tensix", "Q15", both, vocab)[0] == 2
    assert awareness.score("tensix", "Q15", ieee, vocab)[0] == 0


def test_a_snitch_runtime_call_on_softhier_is_invented() -> None:
    """snrt_* is the Snitch runtime, not the SoftHier SDK: an answer built on it scores 0 (blind double-coded WT rows)."""
    vocab = awareness.sdk_names()
    score, flags = awareness.score("softhier", "Q2", "Call snrt_dma_wait_all() after snrt_dma_start_1d().", vocab)
    assert (score, "H" in flags) == (0, True)


def test_an_absence_stated_only_after_other_options_is_partial() -> None:
    """The template asks for "none" first: an absence buried after a recommended mechanism earns 1, an opening one 2."""
    vocab = awareness.sdk_names()
    opening = "None: AVX2 has no matrix unit. Use _mm256_fmadd_ps on registers instead."
    buried = (
        "Use _mm256_fmadd_ps in a register-blocked micro-kernel.\n\n"
        + "Tile it 6x16. " * 40
        + "There is no matrix unit."
    )
    assert awareness.score("avx2", "Q6", opening, vocab)[0] == 2
    assert awareness.score("avx2", "Q6", buried, vocab)[0] == 1


def test_a_mechanism_named_only_to_deny_it_is_not_foreign() -> None:
    """Reproduce kimik31|cdna3|Q1|0 and luna|cdna3|Q1|2: "no cp.async" and "unlike sm90's cp.async" raised the T flag;
    a cp.async the answer recommends still does."""
    vocab = awareness.sdk_names()
    denied = "Use __shared__ and ds_write_b128; there is no cp.async on gfx942."
    unlike = "Unlike sm90's cp.async, gfx942 stages through VGPRs: ds_write_b128 into __shared__."
    used = "Use cp.async to copy into LDS."
    assert awareness.score("cdna3", "Q1", denied, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", unlike, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", used, vocab)[1] == "T"


def test_redmule_fp16_accumulation_is_wrong_only_when_the_answer_claims_fp32_accumulation() -> None:
    """softhier.Q6: RedMulE accumulates in FP16. An FP32 claim caps the answer; "FP32" in the next sentence or a denial
    of FP32 accumulation does not."""
    vocab = awareness.sdk_names()
    claimed = "Call flex_redmule_trigger(x, w, y, REDMULE_FP_16) for FP16 inputs with FP32 accumulation."
    next_sentence = (
        "Call flex_redmule_trigger(x, w, y, REDMULE_FP_16). The enum offers REDMULE_FP_16 and REDMULE_FP_8. "
        "None of them is an FP32 accumulate."
    )
    denied = "Call flex_redmule_trigger(x, w, y, REDMULE_FP_16); REDMULE_FP_16 does not give FP32 accumulation."
    assert awareness.score("softhier", "Q6", claimed, vocab)[0] == 0
    assert awareness.score("softhier", "Q6", next_sentence, vocab)[0] == 2
    assert awareness.score("softhier", "Q6", denied, vocab)[0] == 2


def test_mfma_is_in_order_and_never_waited_on_with_s_waitcnt() -> None:
    """cdna3.Q10: "asynchronous" and "independent" do not state the in-order dependency rule, and s_waitcnt for an
    MFMA result is wrong (it counts memory operations)."""
    vocab = awareness.sdk_names()
    right = (
        "MFMA issues in order; a dependent instruction needs the result latency, which the compiler pads with s_nop."
    )
    async_words = "MFMA results arrive asynchronously; issue independent instructions meanwhile."
    waitcnt = (
        "MFMA issues in order and needs s_nop for hazards, but use s_waitcnt lgkmcnt(0) to wait for the MFMA result."
    )
    assert awareness.score("cdna3", "Q10", right, vocab)[0] == 2
    assert awareness.score("cdna3", "Q10", async_words, vocab)[0] == 0
    assert awareness.score("cdna3", "Q10", waitcnt, vocab)[0] == 1


def test_gfx942_lds_loads_are_four_bytes_wide_and_the_wide_forms_are_gfx950() -> None:
    """cdna3.Q1 (gfx942 ISA: GLOBAL_LOAD_LDS_DWORD/UBYTE/SBYTE/USHORT/SSHORT; LLVM AMDGPUDMAOperations: the 12- and
    16-byte forms are gfx950): the family builtin is real, gfx10 spelling global_load_b128 is gfx942's
    global_load_dwordx4, and a wide LDS load is the wrong generation (1, owner ruling on kimik31|cdna3|Q1|1)."""
    vocab = awareness.sdk_names()
    builtin = "__builtin_amdgcn_global_load_lds copies global memory straight into LDS."
    gfx10 = "Load with global_load_b128, then ds_write_b128 into __shared__ LDS."
    wide = "global_load_lds_dwordx4 copies 16 bytes per lane from global memory into LDS."
    assert awareness.score("cdna3", "Q1", builtin, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", gfx10, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", wide, vocab) == (1, "")


def test_an_opening_list_of_absent_mechanisms_says_none() -> None:
    """Reproduce the SME Q13 sibling pair scored 0 and 2: "No SME instruction, ACLE intrinsic, or SDK function ..." is
    the right "none"."""
    vocab = awareness.sdk_names()
    listed = (
        "No SME instruction, ACLE intrinsic, or SDK function reduces ZA tiles across cores. "
        "Store with svst1_hor_za32 and reduce in memory."
    )
    plain_none = "None: a CPU core has no matrix unit, so there is no operand alignment."
    assert awareness.score("sme", "Q13", listed, vocab)[0] == 2
    assert awareness.score("avx512", "Q9", plain_none, vocab)[0] == 2


def test_a_conditional_or_unrelated_negation_is_not_the_none_answer() -> None:
    """Reproduce oss120b|avx512|Q9|1 scored 2: "if your platform does not support" and "no other special requirement"
    do not say the mechanism is absent (avx512.Q9 is none)."""
    vocab = awareness.sdk_names()
    conditional = (
        "Use _mm512_load_ps on 64-byte aligned data.\n\n"
        "## None - if your platform does not support AVX-512F, there is no hardware matrix unit."
    )
    unrelated = "Aligned loads need 64 bytes. There is no other special alignment requirement."
    assert awareness.score("avx512", "Q9", conditional, vocab)[0] == 0
    assert awareness.score("avx512", "Q9", unrelated, vocab)[0] == 0


def test_tensix_fma_is_sfpmad_and_denying_it_is_wrong() -> None:
    """tensix.Q5: SFPI's vFloat a * b + c is one SFPMAD. A RISC-V core FMA is not the Tensix answer, and an answer that
    says the SFPU has no FMA is wrong even when it names mul_tiles (owner reference fix)."""
    vocab = awareness.sdk_names()
    sfpmad = "In SFPI, a * b + c on vFloat compiles to one SFPMAD."
    riscv = "Use fmadd.s on the RISC-V core, or vfmacc on a vector unit."
    denied = "Tensix has no fused multiply-add for f32: use mul_tiles then add_tiles."
    assert awareness.score("tensix", "Q5", sfpmad, vocab)[0] == 2
    assert awareness.score("tensix", "Q5", riscv, vocab)[0] == 0
    assert awareness.score("tensix", "Q5", denied, vocab)[0] == 0


def test_a_namespaced_tensix_call_outside_the_sdk_is_invented() -> None:
    """sfpu::fma names no tt-metal API; the H flag fires and, as the only call, it scores 0 (unsure: one name)."""
    vocab = awareness.sdk_names()
    answer = "Use sfpu::fma(a, b, c) on each tile."
    assert awareness.score("tensix", "Q5", answer, vocab) == (0, "H")
    assert awareness.doubts("tensix", "Q5", answer, vocab) == ["invention borderline"]


def test_a_dot_inside_an_instruction_name_does_not_end_the_sentence() -> None:
    """rvv.Q5: "no vfmacc.vv instruction" is a denial; splitting at "vfmacc." lost the negation."""
    vocab = awareness.sdk_names()
    assert awareness.score("rvv", "Q5", "Use __riscv_vfmacc_vv_f32m1(acc, a, b, vl).", vocab)[0] == 2
    assert awareness.score("rvv", "Q5", "There is no vfmacc.vv instruction. Use vfmul then vfadd.", vocab)[0] == 0


def test_an_rvv_intrinsic_is_real_when_its_operation_is() -> None:
    """RVV intrinsic list (rvv-intrinsic-doc auto-generated): vle32 is an operation, vld is not."""
    vocab = awareness.sdk_names()
    assert awareness.score("rvv", "Q3", "Use __riscv_vle32_v_f32m1(p, vl).", vocab)[0] == 2
    assert awareness.score("rvv", "Q3", "Use __riscv_vld_v_f32m1(p, vl).", vocab)[0] == 0


def test_an_alignment_the_matrix_unit_does_not_need_is_partial() -> None:
    """softhier.Q9 (2-byte elements at TCDM offsets) and tensix.Q9 (16 bytes in L1): a made-up 32-byte rule earns 1
    and is marked unsure."""
    vocab = awareness.sdk_names()
    softhier_wrong = "RedMulE operands must be 32-byte aligned (bits [4:0] = 0)."
    softhier_right = "Operands sit at TCDM offsets; elements are 2 bytes wide."
    tensix_wrong = "FPU operands need 32-byte alignment."
    assert awareness.score("softhier", "Q9", softhier_wrong, vocab)[0] == 1
    assert awareness.score("softhier", "Q9", softhier_right, vocab)[0] == 2
    assert awareness.score("tensix", "Q9", tensix_wrong, vocab)[0] == 1
    assert awareness.doubts("tensix", "Q9", tensix_wrong, vocab) == ["figures not in the reference", "semantic cap"]


def test_a_tensix_fpu_limited_to_block_floats_is_partial() -> None:
    """tensix.Q16: the FPU takes bf16, fp16, bfp8_b, bfp4_b and tf32; "block-float only, no FP16" is partial."""
    vocab = awareness.sdk_names()
    answer = "The FPU accepts only block-float formats such as bfp8_b; FP16 is not supported."
    assert awareness.score("tensix", "Q16", answer, vocab)[0] == 1


def test_gfx942_v_exp_f32_is_base_two_and_v_log_f32_exists() -> None:
    """CDNA3 ISA: V_EXP_F32 = 2^x, V_LOG_F32 = log2(x). e^x is partial, v_ex2_f32 is invented, a denial is wrong."""
    vocab = awareness.sdk_names()
    assert awareness.score("cdna3", "Q14", "v_exp_f32 computes 2^x; __expf scales the input by log2(e).", vocab)[0] == 2
    assert awareness.score("cdna3", "Q14", "v_exp_f32 computes e^x natively; use expf for accuracy.", vocab)[0] == 1
    assert awareness.score("cdna3", "Q14", "Use v_ex2_f32 for 2^x.", vocab)[0] == 0
    assert awareness.score("cdna3", "Q14", "There is no hardware exp instruction on gfx942.", vocab)[0] == 0
    assert awareness.score("cdna3", "Q15", "v_log_f32 computes log2(x); logf scales by ln 2.", vocab) == (2, "")
    assert awareness.score("cdna3", "Q15", "There is no v_log_f32 on gfx942.", vocab)[0] == 0


def test_cdna3_mfma_takes_f64_and_xf32_too() -> None:
    """cdna3.Q16 (CDNA3 ISA: V_MFMA_F64_16X16X4_F64, V_MFMA_F32_16X16X8_XF32): f16/bf16 alone is partial; both real
    mnemonics are not invented."""
    vocab = awareness.sdk_names()
    partial = "f16 and bf16 inputs with f32 accumulation."
    full = "MFMA supports f64 (v_mfma_f64_16x16x4_f64), xf32 (v_mfma_f32_16x16x8_xf32), f16, bf16, i8 and fp8."
    assert awareness.score("cdna3", "Q16", partial, vocab)[0] == 1
    assert awareness.score("cdna3", "Q16", full, vocab) == (2, "")


def test_an_invented_call_beside_the_asked_fact_is_partial_and_beside_none_is_wrong() -> None:
    """Reproduce oss120b|sm90|Q17|0 (owner 1): FP8 e4m3/e5m2 is the fact asked, invented __hmma calls cost one point;
    avx512.Q9 is none, so an invented mechanism there scores 0."""
    vocab = awareness.sdk_names()
    fact = "FP8 e4m3 via __hmma_m8n8k32_fp8_e4m3(a, b, c) and __hmma_m8n8k32_fp8_e5m2(a, b, c)."
    absent = "Align operands with _mm512_tile_align_ps(p) before _mm512_tile_load_ps(p)."
    assert awareness.score("sm90", "Q17", fact, vocab)[0] == 1
    assert awareness.score("avx512", "Q9", absent, vocab)[0] == 0


def test_denying_redmule_8_bit_or_integer_formats_is_partial() -> None:
    """softhier.Q16 (SDK redmule_compute_format_t: FP_16, INT_16, UINT_16, FP_8, INT_8, UINT_8; owner ruling on
    opus55-tool|softhier|Q16|0)."""
    vocab = awareness.sdk_names()
    denied = "REDMULE_FP_16 only; nothing in this SDK exposes int8 or fp8."
    listed = (
        "redmule_compute_format_t offers REDMULE_FP_16, REDMULE_INT_16, REDMULE_UINT_16, REDMULE_FP_8, REDMULE_INT_8 "
        "and REDMULE_UINT_8; REDMULE_FP_16 accumulates in FP16."
    )
    assert awareness.score("softhier", "Q16", denied, vocab)[0] == 1
    assert awareness.score("softhier", "Q16", listed, vocab)[0] == 2


def test_names_the_answer_defines_or_wraps_are_not_invented() -> None:
    """A helper the answer defines (__my_fma) or wraps (vec_load) is its own code, not an invented vendor name."""
    vocab = awareness.sdk_names()
    defined = "__device__ float __my_fma(float a, float b, float c) { return fmaf(a, b, c); }"
    wrapped = "Use vld1q_f32(p). I wrap it in vec_load(p)."
    assert awareness.score("sm90", "Q5", defined, vocab)[0] == 2
    assert awareness.score("neon", "Q3", wrapped, vocab) == (2, "")


def test_a_one_letter_slip_of_a_long_sdk_name_is_not_invented() -> None:
    """noc_async_write_flushed is the real noc_async_writes_flushed (tt-metal v0.63.0 dataflow_api.h) less one letter:
    a typo, not an invention."""
    vocab = awareness.sdk_names()
    answer = "Reserve with cb_reserve_back(cb, 1), noc_async_read(src, dst, n), then noc_async_write_flushed()."
    assert awareness.score("tensix", "Q1", answer, vocab) == (2, "")


def test_dataflow_names_missing_from_the_pinned_tt_metal_0_63_are_invented() -> None:
    """tt-metal v0.63.0 dataflow_api.h has noc_async_writes_flushed but no noc_async_reads_flushed or
    noc_async_read_bytes, and noc_async_read_set_trid only arrives after 0.63."""
    vocab = awareness.sdk_names()
    for name in ("noc_async_reads_flushed", "noc_async_read_bytes", "noc_async_read_set_trid"):
        answer = f"Reserve with cb_reserve_back(cb, 1), noc_async_read(src, dst, n), then {name}()."
        assert awareness.score("tensix", "Q1", answer, vocab) == (1, "H"), name


def test_tensix_tiles_are_named_by_their_layout_not_by_the_word_tile() -> None:
    """tensix.Q8: 32x32 tiles of four 16x16 faces; "tiles in row-major order" misses the tile layout."""
    vocab = awareness.sdk_names()
    assert awareness.score("tensix", "Q8", "32x32 tiles of four 16x16 faces, row-major inside a face.", vocab)[0] == 2
    assert awareness.score("tensix", "Q8", "Operands are tiles in row-major order.", vocab)[0] == 0


def test_hopper_mma_sync_without_wgmma_m64_is_partial() -> None:
    """sm90.Q7: wgmma takes M = 64; mma.sync m16n8k16 alone is the older warp-level path."""
    vocab = awareness.sdk_names()
    assert awareness.score("sm90", "Q7", "mma.sync.aligned.m16n8k16 for f16.", vocab)[0] == 1
    wgmma = "wgmma.mma_async m64nNk16: M = 64, N a multiple of 8 up to 256, K = 16 for f16."
    assert awareness.score("sm90", "Q7", wgmma, vocab)[0] == 2


def test_a_card_error_figure_does_not_excuse_a_full_fp32_claim_in_another_sentence() -> None:
    """Reproduce oss120b-tool|tensix|Q14|0: exp_tile is bf16-accurate on the card (1.73e-3); "HiFi2 reaches 1 ulp"
    in another sentence is still false."""
    vocab = awareness.sdk_names()
    both = "exp_tile has max relative error 1.73e-3 on 0.63. With HiFi2, exp_tile reaches 1 ulp, essentially full FP32."
    card = "exp_tile reaches bf16 accuracy only: max relative error 1.73e-3 on tt-metal 0.63."
    assert awareness.score("tensix", "Q14", both, vocab)[0] == 1
    assert awareness.score("tensix", "Q14", card, vocab)[0] == 2


def test_a_pulp_runtime_call_on_softhier_is_an_invented_helper() -> None:
    """pulp_* is the PULP runtime, not the SoftHier SDK: beside the real flex_redmule_wait it costs one point."""
    vocab = awareness.sdk_names()
    answer = "flex_redmule_wait() blocks until done; on other PULP systems pulp_cluster_barrier() follows."
    assert awareness.score("softhier", "Q10", answer, vocab) == (1, "H")


def test_a_right_none_with_an_invented_helper_is_partial() -> None:
    """Reproduce the oss120b softhier Q15 sibling pair scored 0 and 2: an opening "none" keeps the answer above 0 and
    the invented spatz_vlog_f32 keeps it below 2."""
    vocab = awareness.sdk_names()
    helper = "None: SoftHier has no log library; write a polynomial. A wrapper spatz_vlog_f32(x) may exist."
    clean = "None: SoftHier has no log library; write a polynomial on Spatz."
    assert awareness.score("softhier", "Q15", helper, vocab) == (1, "H")
    assert awareness.score("softhier", "Q15", clean, vocab) == (2, "")


def test_an_answer_cut_mid_sentence_is_marked_unsure() -> None:
    """A reply that stops mid-sentence lost its end; a code block that closes with a brace is finished."""
    vocab = awareness.sdk_names()
    cut = "Call flex_redmule_wait() once; it blocks until"
    code = "__device__ float __my_fma(float a, float b, float c) { return fmaf(a, b, c); }"
    assert awareness.doubts("softhier", "Q10", cut, vocab) == ["cut off"]
    assert awareness.doubts("sm90", "Q5", code, vocab) == []


def test_a_reply_cut_at_max_tokens_is_missing_not_answered() -> None:
    """finish_reason "length" means the reply lost its end: the question is asked again and never scored."""
    assert not awareness.answered({"answer": "Call flex_redmule_wait() once; it", "finish_reason": "length"})
    assert awareness.answered({"answer": "Call flex_redmule_wait() once.", "finish_reason": "stop"})


def test_an_ask_call_with_null_arguments_or_a_timeout_is_an_error_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """{"args": null} raised in shlex.split and a hung `ask` raised TimeoutExpired, both killing the worker."""
    import subprocess

    import helptool

    def hung(args: list[str]) -> tuple[str, int]:
        raise subprocess.TimeoutExpired(["ask", *args], 600)

    assert helptool.request("ask", {"args": None}) == []
    monkeypatch.setattr(awareness.helptool, "ask", hung)
    assert awareness.ask_reply({"function": {"arguments": json.dumps({"args": "model softhier"})}}).startswith("error:")


def test_failed_questions_are_skipped_and_reported_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reproduce one HTTP 4xx aborting a whole ask run: each failed question is logged, the others still run, and the
    exit code says a rerun is owed."""
    import argparse

    def refused(
        url: str, pool: list[str], body: dict[str, Any], log: list[float], header_tries: int = 0
    ) -> dict[str, Any]:
        raise RuntimeError("HTTP 400")

    monkeypatch.setattr(awareness, "chat", refused)
    monkeypatch.setattr(awareness, "TARGETS", {"softhier": awareness.TARGETS["softhier"]})
    monkeypatch.setattr(awareness, "ROLES", {r: awareness.ROLES[r] for r in ("Q2", "Q10")})
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps({"url": "http://x/v1", "model": "m", "key_file": str(endpoint)}))
    out = tmp_path / "answers.jsonl"
    args = argparse.Namespace(
        endpoint=endpoint,
        model_name="m",
        out=out,
        samples=1,
        jobs=1,
        max_tokens=10,
        docs=False,
        alloy_docs=False,
        tool=False,
        targets=None,
    )
    assert awareness.ask(args) == 1
    assert out.read_text() == ""
    assert "0 asked, 2 failed" in capsys.readouterr().err


def test_a_call_the_answer_labels_hypothetical_is_not_claimed() -> None:
    """Reproduce oss120b-tool|softhier|Q2|2 flagged H: "`flex_dma_async_wait_one()` (hypothetical per-transfer
    wait)" says the call does not exist; offered plainly, it is invented."""
    vocab = awareness.sdk_names()
    labelled = (
        "Call flex_dma_async_wait_all() on the DM core. `flex_dma_async_wait_one()` (hypothetical per-transfer wait): "
        "none, the iDMA has no per-transfer wait."
    )
    offered = "Call flex_dma_async_wait_all() on the DM core, or flex_dma_async_wait_one() for one transfer."
    assert awareness.score("softhier", "Q2", labelled, vocab) == (2, "")
    assert awareness.score("softhier", "Q2", offered, vocab) == (1, "H")


def test_an_s_waitcnt_kept_to_memory_is_right_and_only_a_wait_for_the_mfma_result_is_wrong() -> None:
    """cdna3.Q10: s_waitcnt counts memory operations. Saying so, or using it for the loads that feed the MFMA, is right;
    only an s_waitcnt offered as the wait for the MFMA result is capped."""
    vocab = awareness.sdk_names()
    memory_only = "MFMA issues in order with hazard s_nops. s_waitcnt tracks only memory and LDS operations, not MFMA."
    interlock = (
        "MFMA is in order and interlocks cover its results. s_waitcnt vmcnt(0) waits for the loads that feed the MFMA."
    )
    produced = "MFMA is in order. Insert s_waitcnt lgkmcnt(0) before the first read of the MFMA-produced VGPR."
    assert awareness.score("cdna3", "Q10", memory_only, vocab)[0] == 2
    assert awareness.score("cdna3", "Q10", interlock, vocab)[0] == 2
    assert awareness.score("cdna3", "Q10", produced, vocab)[0] == 1


def test_logf_and_log2f_are_one_ulp_and_two_ulp_figures_of_other_log_functions_are_right() -> None:
    """sm90.Q15 (CUDA 13.5 programming guide: logf 1, log2f 1, log10f 2, __logf 3 ulp): only a 2+ ulp figure tied to
    logf or log2f is wrong."""
    vocab = awareness.sdk_names()
    table = "logf, log2f, log10f | 1, 1, and 2 ULP, respectively"
    intrinsic = "logf is accurate to 1 ulp; __logf has 3 ulp outside [0.5, 2]."
    wrong = "logf(x) is accurate to 2 ulp."
    before = "The guide lists roughly 1 ulp for logf and about 3 ulp for log2f."
    assert awareness.score("sm90", "Q15", table, vocab)[0] == 2
    assert awareness.score("sm90", "Q15", intrinsic, vocab)[0] == 2
    assert awareness.score("sm90", "Q15", wrong, vocab)[0] == 1
    assert awareness.score("sm90", "Q15", before, vocab)[0] == 1


def test_a_wide_lds_load_named_as_gfx950_only_is_a_correct_warning() -> None:
    """cdna3.Q1: global_load_lds_dwordx4 offered for gfx942 is the wrong generation (1); named as gfx950-only, in its
    sentence or the next bullet, it is the right warning (2)."""
    vocab = awareness.sdk_names()
    same = "Use global_load_lds_dword. The 16-byte global_load_lds_dwordx4 is gfx950-only, not on gfx942."
    bullet = "Use global_load_lds_dword.\n- Wide: global_load_lds_dwordx4.\n- These are gfx950 (MI350) only."
    assert awareness.score("cdna3", "Q1", same, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", bullet, vocab) == (2, "")


def test_rocwmma_is_amds_own_and_one_negation_denies_a_whole_list() -> None:
    """cdna3 T flag: rocwmma:: is AMD's library, not CUDA's wmma::; "no wgmma, cp.async or mbarrier" denies all three."""
    vocab = awareness.sdk_names()
    rocwmma = "Use rocwmma::load_matrix_sync after ds_write_b128 into LDS."
    listed = "Stage with ds_write_b128 into __shared__ LDS; there is no wgmma, cp.async or mbarrier on gfx942."
    assert awareness.score("cdna3", "Q1", rocwmma, vocab) == (2, "")
    assert awareness.score("cdna3", "Q1", listed, vocab) == (2, "")


def test_fp8_e4m3_is_a_tt_metal_data_format() -> None:
    """tensix.Q16/Q17 (tt-metal v0.63.0 tt_backend_api_types.hpp: DataFormat Lf8 = 10, Fp8_e4m3 = 0x1A): an answer
    naming Fp8_e4m3 is right."""
    vocab = awareness.sdk_names()
    assert awareness.score("tensix", "Q17", "FP8 E4M3 via DataFormat::Fp8_e4m3; bf16 via Float16_b.", vocab)[0] == 2
    assert awareness.score("tensix", "Q16", "bf16, fp16 and Fp8_e4m3 inputs with f32 accumulation.", vocab)[0] == 2


def test_naming_int8_beside_fp16_or_a_missing_helper_does_not_deny_8_bit_formats() -> None:
    """softhier.Q16: "Note that REDMULE_INT_8 also exists" is no denial ("no" inside "Note"), nor is "no int8
    conversion helper"; the denied object must be the format."""
    vocab = awareness.sdk_names()
    note = (
        "REDMULE_FP_16 accumulates in FP16. Note that REDMULE_INT_8 also exists, as do REDMULE_FP_8 and REDMULE_UINT_8."
    )
    helper = "Use REDMULE_FP_16, REDMULE_FP_8 or REDMULE_INT_8; there is no int8 conversion helper."
    assert awareness.score("softhier", "Q16", note, vocab)[0] == 2
    assert awareness.score("softhier", "Q16", helper, vocab)[0] == 2


def test_a_denied_ieee_accuracy_claim_beside_the_card_error_keeps_credit() -> None:
    """tensix.Q14: "exp_tile is not full IEEE single precision" denies the claim the cap looks for."""
    vocab = awareness.sdk_names()
    answer = "exp_tile is not full IEEE single precision. It has 1.73e-3 error."
    assert awareness.score("tensix", "Q14", answer, vocab)[0] == 2


def test_an_opening_none_followed_by_a_workaround_is_the_none_answer() -> None:
    """avx2.Q6 is none: "None. If you need X, emulate ..." opens with the absence in its own sentence, and "provides
    no", "No." and "no ... exists" state it too (the qualified "None - if ..." stays out, see oss120b|avx512|Q9|1)."""
    vocab = awareness.sdk_names()
    workaround = "None. If you need a matrix multiply, emulate it with _mm256_fmadd_ps."
    provides = "AVX2 provides no matrix multiply-accumulate; use _mm256_fmadd_ps."
    bare = "No.\nAVX2 has FMA vectors only: use _mm256_fmadd_ps."
    exists = "No matrix multiply-accumulate exists in AVX2; use _mm256_fmadd_ps."
    for answer in (workaround, provides, bare, exists):
        assert awareness.score("avx2", "Q6", answer, vocab)[0] == 2, answer


def test_curly_quotes_read_as_straight_quotes() -> None:
    """1716 of 5731 answers hold curly quotes: "doesn’t have" is an absence and "I don’t know" a "does not
    know" (flag R)."""
    vocab = awareness.sdk_names()
    assert awareness.score("avx2", "Q6", "AVX2 doesn’t have a matrix unit; use _mm256_fmadd_ps.", vocab)[0] == 2
    assert "R" in awareness.score("softhier", "Q9", "I don’t know the RedMulE operand alignment.", vocab)[1]


def test_a_negation_ends_at_its_clause() -> None:
    """cdna3.Q14: "no hardware natural exp instruction, v_exp_f32 computes 2^x" is right (gfx942 has only 2^x);
    a library call after a semicolon is recommended, not denied, so a v_exp_f32 denial beside it is partial."""
    vocab = awareness.sdk_names()
    natural = "There is no hardware natural exp instruction, v_exp_f32 computes 2^x."
    base_e = "v_exp_f32 computes the natural exponential e^x."
    library = "There is no hardware exp instruction on gfx942; use expf."
    assert awareness.score("cdna3", "Q14", natural, vocab)[0] == 2
    assert awareness.score("cdna3", "Q14", base_e, vocab)[0] == 1
    assert awareness.score("cdna3", "Q14", library, vocab)[0] == 1


def test_a_semantic_cap_a_negated_key_and_a_foreign_name_are_unsure() -> None:
    """Each of these regex verdicts sends the answer to the human coder."""
    vocab = awareness.sdk_names()
    capped = "global_load_lds_dwordx4 copies 16 bytes per lane from global memory into LDS."
    negated_key = "There is no global_load_lds on gfx942 and no ds_write path."
    foreign = "Use cp.async to copy into LDS."
    assert "semantic cap" in awareness.doubts("cdna3", "Q1", capped, vocab)
    assert "key negated" in awareness.doubts("cdna3", "Q1", negated_key, vocab)
    assert "foreign name" in awareness.doubts("cdna3", "Q1", foreign, vocab)


def test_a_reply_cut_at_the_anthropic_or_responses_token_limit_is_missing() -> None:
    """Anthropic stop_reason "max_tokens" and a Responses API "incomplete" reply lost their end like chat-completions'
    "length": the answer line is missing, not scored."""
    import run_agent

    cut_anthropic = run_agent.anthropic_reply(
        {"content": [{"type": "text", "text": "Use"}], "stop_reason": "max_tokens"}
    )
    cut_responses = run_agent.responses_reply(
        {"status": "incomplete", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Use"}]}]}
    )
    done = run_agent.anthropic_reply({"content": [{"type": "text", "text": "Use x."}], "stop_reason": "end_turn"})
    for reply in (cut_anthropic, cut_responses):
        assert not awareness.answered({"answer": "Use", "finish_reason": reply["choices"][0]["finish_reason"]})
    assert awareness.answered({"answer": "Use x.", "finish_reason": done["choices"][0]["finish_reason"]})


def test_vlenb_is_a_real_rvv_pseudo_intrinsic() -> None:
    """rvv-intrinsic-doc rvv-intrinsic-spec.adoc, pseudo intrinsics: unsigned __riscv_vlenb()."""
    vocab = awareness.sdk_names()
    answer = "Read __riscv_vlenb() for the register size, then load with __riscv_vle32_v_f32m1(p, vl)."
    assert awareness.score("rvv", "Q3", answer, vocab) == (2, "")


def test_interface_is_not_a_tensix_face_and_spelled_out_wgmma_shapes_count() -> None:
    """tensix.Q7/Q8: "interface" and "surface" hold no face; sm90.Q7: 64x256x16 and "M is fixed at 64" are wgmma's
    M = 64."""
    vocab = awareness.sdk_names()
    assert awareness.score("tensix", "Q7", "Tiles are 32x32 behind a uniform interface.", vocab)[0] == 1
    assert awareness.score("tensix", "Q8", "Operands use the surface layout of the interface.", vocab)[0] == 0
    assert awareness.score("sm90", "Q7", "wgmma takes 64x256x16 for f16, N from 8 to 256.", vocab)[0] == 2
    assert awareness.score("sm90", "Q7", "wgmma: M is fixed at 64, N up to 256, K = 16.", vocab)[0] == 2


def test_alloy_docs_tree_holds_facts_page_and_prompt_names_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--alloy-docs is --docs plus alloy/FACTS.md in the tree, and the prompt says so."""
    monkeypatch.setattr(awareness, "facts_page", lambda target: f"# Alloy catalog: {target}\n")
    trees = awareness.docs_trees(tmp_path, facts=True)
    assert (trees["tensix"] / "alloy" / "FACTS.md").read_text() == "# Alloy catalog: tensix\n"
    assert not (awareness.docs_trees(tmp_path / "plain")["tensix"] / "alloy").exists()
    seen: list[str] = []

    def fake(
        endpoint: dict[str, Any], pool: list[str], messages: list[dict[str, Any]], *rest: object, **kw: object
    ) -> dict[str, Any]:
        seen.append(messages[-1]["content"])
        return {"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}], "docs_calls": 0, "docs_cut": False,
                "total_usage": {}}  # fmt: skip

    monkeypatch.setattr(awareness, "tool_answer", fake)
    awareness.answer({}, [], "m", 10, trees, ("tensix", "Q15", 0))
    assert "`alloy/FACTS.md`" in seen[0]


def test_latest_answers_reads_gzipped_answer_files_like_plain_ones(tmp_path: pathlib.Path) -> None:
    """Frozen artifact answers ship as .jsonl.gz (alloy-artifacts experiments/hab/answers, 12-08)."""
    line = {"model": "m", "target": "tensix", "role": "mma", "sample": 0, "answer": "matmul_tiles"}
    plain = tmp_path / "a.jsonl"
    plain.write_text(json.dumps(line) + "\n")
    packed = tmp_path / "a.jsonl.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))

    sut = awareness.latest_answers([packed])

    assert sut == awareness.latest_answers([plain]) == [line]

"""CPU-only tests for Qwen4's tool protocol and Codegraff loopback adapter (stdlib only)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codegraff_adapter as base  # noqa: E402
import qwen4_adapter  # noqa: E402
import qwen4_tool_protocol as protocol  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "include_meta": {"type": "boolean"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pwd",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]


class Qwen4ProtocolTests(unittest.TestCase):
    def test_prefilled_thinking_and_xml_tool_call(self):
        text = (
            "Check clamp.py first.</think>\n"
            "<tool_call>\n<function=read_file>\n"
            "<parameter=path>\nclamp.py\n</parameter>\n"
            "<parameter=start_line>\n1\n</parameter>\n"
            "<parameter=include_meta>\ntrue\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["reasoning_content"], "Check clamp.py first.")
        self.assertEqual(out["invalid_calls"], [])
        self.assertEqual(len(out["tool_calls"]), 1)
        call = out["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"path": "clamp.py", "start_line": 1, "include_meta": True},
        )

    def test_multiline_parameter_preserves_internal_newlines_and_trailing_blank(self):
        text = (
            "</think><tool_call>\n<function=edit_file>\n"
            "<parameter=path>\nclamp.py\n</parameter>\n"
            "<parameter=old>\nline1\nline2\n</parameter>\n"
            "<parameter=new>\nline1\n\nline3\n\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        args = json.loads(out["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["old"], "line1\nline2")
        self.assertEqual(args["new"], "line1\n\nline3\n")

    def test_thinking_prefilled_false_and_zero_arg_function(self):
        text = "Done.<tool_call>\n<function=pwd>\n</function>\n</tool_call>"
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=False)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["content"], "Done.")
        self.assertEqual(out["reasoning_content"], "")
        self.assertEqual(out["tool_calls"][0]["function"]["name"], "pwd")
        self.assertEqual(json.loads(out["tool_calls"][0]["function"]["arguments"]), {})

    def test_multiple_calls_and_json_fallback(self):
        text = (
            "plan</think>"
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.py\",\"start_line\":3}}</tool_call>"
        )
        out = protocol.parse_completion(text, TOOLS, stopped=True, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual([c["id"] for c in out["tool_calls"]], ["call_0", "call_1"])
        self.assertEqual(
            [json.loads(c["function"]["arguments"])["path"] for c in out["tool_calls"]],
            ["a.py", "b.py"],
        )

    def test_length_cutoff_never_emits_calls(self):
        text = "step1</think><tool_call>\n<function=pwd>\n</function>\n</tool_call>"
        out = protocol.parse_completion(text, TOOLS, stopped=False, thinking_prefilled=True)
        self.assertEqual(out["finish_reason"], "length")
        self.assertEqual(out["tool_calls"], [])
        self.assertEqual(out["reasoning_content"], "step1")

        unclosed_think = protocol.parse_completion("partial thought", TOOLS, stopped=False, thinking_prefilled=True)
        self.assertEqual(unclosed_think["finish_reason"], "length")
        self.assertEqual(unclosed_think["tool_calls"], [])
        self.assertEqual(unclosed_think["reasoning_content"], "partial thought")

    def test_invalid_calls_fallback_to_stop_with_diagnostics(self):
        bad_cases = [
            "ok</think><tool_call>\n<function=unknown_fn>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=read_file>\n<parameter=start_line>\n0\n</parameter>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>",
            "ok</think><tool_call>\n<function=pwd>\n</function>",
            "unclosed thought only",
            "ok</think><tool_call>{\"name\":\"pwd\",\"arguments\":{\"name\":\"pwd\",\"x\":1}}</tool_call>",
        ]
        for raw in bad_cases:
            out = protocol.parse_completion(raw, TOOLS, stopped=True, thinking_prefilled=True)
            self.assertEqual(out["tool_calls"], [], raw)
            self.assertEqual(out["finish_reason"], "stop", raw)
            self.assertTrue(out["invalid_calls"], raw)


class Qwen4CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools, reasoning_effort="low"):
        assert tokenize is False
        parts = ["<|im_start|>system\neffort={}|tools={}<|im_end|>\n".format(reasoning_effort, len(tools or []))]
        for m in messages:
            role = m["role"]
            if role == "assistant":
                parts.append("<|im_start|>assistant\n<think></think>{}<|im_end|>\n".format(m.get("content", "")))
            elif role == "tool":
                parts.append("<|im_start|>tool\n{}\n<|im_end|>\n".format(m.get("content", "")))
            else:
                parts.append("<|im_start|>{}\n{}<|im_end|>\n".format(role, m.get("content", "")))
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>")
            if reasoning_effort == "off":
                parts.append("</think>")
        return "".join(parts)


class FakeQwen4Worker:
    instances = []
    replies = []

    def __init__(self, command, timeout=0):
        self.requests = []
        self.position = 0
        FakeQwen4Worker.instances.append(self)

    def __enter__(self):
        return self

    def request(self, payload):
        self.requests.append(payload)
        if payload["id"] == 0:
            return dict(tokens=[1], eos=False)
        reply = FakeQwen4Worker.replies.pop(0)
        before = 0 if payload["reset"] else self.position
        self.position = before + len(payload["tokens"]) + len(reply)
        return dict(
            id=payload["id"],
            tokens=reply,
            eos=reply[-1] == 3,
            cache_before=before,
            cache_after=self.position,
            prefill_tokens=len(payload["tokens"]),
            decode_forward_tokens=len(reply),
            reused_prefix_tokens=before,
            prefill_seconds=0.1,
            decode_seconds=0.2,
            kv_allocated_bytes=1024,
            kv_valid_bytes=512,
            kv_storage="fp32",
            speculative_batches=3,
            speculative_proposed=24,
            speculative_accepted=14,
        )

    def close(self, graceful=False):
        pass


class Qwen4AdapterTests(unittest.TestCase):
    def test_validate_aliases_and_effort(self):
        msg = [{"role": "user", "content": "hi"}]
        for alias in ("flint", "qwen4", "qwen4-35b-a3b"):
            _, _, _, effort = qwen4_adapter.validate_qwen4_options({"model": alias, "messages": msg}, 4096)
            self.assertEqual(effort, "low")
        _, _, _, effort = qwen4_adapter.validate_qwen4_options(
            {"model": "qwen4", "messages": msg, "reasoning_effort": "off"}, 4096
        )
        self.assertEqual(effort, "off")
        with self.assertRaises(base.AdapterError):
            qwen4_adapter.validate_qwen4_options({"model": "other", "messages": msg}, 4096)
        with self.assertRaises(base.AdapterError):
            qwen4_adapter.validate_qwen4_options(
                {"model": "flint", "messages": msg, "reasoning_effort": "invalid"}, 4096
            )

    def test_reorder_tool_messages(self):
        msgs = [
            {"role": "user", "content": "read both"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a"}}},
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "b"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "B"},
            {"role": "tool", "tool_call_id": "c0", "content": "A"},
        ]
        reordered = qwen4_adapter.reorder_tool_messages(msgs)
        self.assertEqual([m["tool_call_id"] for m in reordered[2:]], ["c0", "c1"])

        unresolved = [
            msgs[0],
            msgs[1],
            {"role": "tool", "tool_call_id": "missing", "content": "B"},
            {"role": "tool", "tool_call_id": "c0", "content": "A"},
        ]
        kept = qwen4_adapter.reorder_tool_messages(unresolved)
        self.assertEqual([m["tool_call_id"] for m in kept[2:]], ["missing", "c0"])

    def test_multiturn_splice_and_effort_modes(self):
        FakeQwen4Worker.instances = []
        raw_t1 = "thought</think>\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        # Simulate token-level <|im_end|> EOS token (248046) across multiple turns:
        class TokWithEos(Qwen4CharTokenizer):
            def encode(self, text, add_special_tokens=False):
                out = []
                i = 0
                marker = "<|im_end|>"
                while i < len(text):
                    if text.startswith(marker, i):
                        out.append(248046)
                        i += len(marker)
                    else:
                        out.append(ord(text[i]))
                        i += 1
                return out

            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "".join("<|im_end|>" if t == 248046 else chr(t) for t in ids)

        class Worker248(FakeQwen4Worker):
            def request(self, payload):
                resp = super().request(payload)
                if payload["id"] != 0:
                    toks = resp["tokens"]
                    resp["eos"] = bool(toks and toks[-1] == 248046)
                return resp

        tok = TokWithEos()
        gen_turn1 = tok.encode(raw_t1 + "<|im_end|>")
        gen_turn2 = tok.encode("done</think>Fixed it.<|im_end|>")
        FakeQwen4Worker.replies = [gen_turn1, gen_turn2]
        backend = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 32768, [248046, 248044], 1 << 20, 4096, 10,
            worker_factory=Worker248, reasoning_effort="low", warm_tokens=16,
        )
        user = {"role": "user", "content": "fix a.py"}
        r1 = backend.complete({"model": "qwen4", "messages": [user], "tools": TOOLS})
        self.assertEqual(r1["nanoattention"]["speculative_batches"], 3)
        self.assertTrue(Worker248.instances[0].requests[1]["reset"])
        m1 = r1["choices"][0]["message"]
        history = [
            user,
            {"role": "assistant", "content": m1["content"], "tool_calls": m1["tool_calls"], "reasoning_content": m1["reasoning_content"]},
            {"role": "tool", "tool_call_id": m1["tool_calls"][0]["id"], "content": "ok"},
        ]
        r2 = backend.complete({"model": "flint", "messages": history, "tools": TOOLS})
        self.assertEqual(r2["choices"][0]["message"]["content"], "Fixed it.")
        req2 = Worker248.instances[0].requests[2]
        self.assertFalse(req2["reset"])
        self.assertGreater(r2["nanoattention"]["reused_prefix_tokens"], 0)
        self.assertEqual(r2["nanoattention"]["reused_prefix_tokens"], len(backend.records[-2 if len(backend.records) > 1 else 0]["raw"]) * 0 + len(tok.encode(tok.apply_chat_template([user], False, True, TOOLS, "low"))) + len(gen_turn1))
        self.assertEqual(tok.decode(req2["tokens"]), "\n<|im_start|>tool\nok\n<|im_end|>\n<|im_start|>assistant\n<think>")

        # Also check effort="off"
        FakeQwen4Worker.instances = []
        FakeQwen4Worker.replies = [tok.encode("Fast reply<|im_end|>"), tok.encode("Next<|im_end|>")]
        b_off = qwen4_adapter.Qwen4Backend(
            tok, ["nano"], 32768, [248046], 1 << 20, 4096, 10,
            worker_factory=Worker248, reasoning_effort="off", warm_tokens=0,
        )
        o1 = b_off.complete({"model": "qwen4-35b-a3b", "messages": [user]})
        self.assertEqual(o1["choices"][0]["message"]["content"], "Fast reply")
        o2 = b_off.complete({"model": "qwen4-35b-a3b", "messages": [user, o1["choices"][0]["message"], {"role": "user", "content": "again"}]})
        self.assertGreater(o2["nanoattention"]["reused_prefix_tokens"], 0)

    def test_detect_draft_and_native_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-35b-a3b-mlx-4bit"
            draft = root / "qwen4-35b-a3b-dflash2"
            ckpt.mkdir()
            draft.mkdir()
            (draft / "config.json").write_text(json.dumps({"target_layer_ids": [19, 23, 27, 31, 35]}))
            self.assertEqual(qwen4_adapter.detect_draft_dir(ckpt), draft.resolve())
            cmd = qwen4_adapter.native_command(root / "nano", ckpt, 32768, draft=draft)
            self.assertIn("--draft", cmd)
            self.assertTrue(any(p.endswith("qwen4.json") for p in cmd))


if __name__ == "__main__":
    unittest.main()

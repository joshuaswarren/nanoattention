#!/usr/bin/env python3
"""Loopback OpenAI chat adapter for Qwen4-35B-A3B (+ DFlash2) on `nano session`.

Supports Qwen4's chat template (`reasoning_effort` default `"low"`, `"off"`,
`"high"`, `"xhigh"`), native `<tool_call><function=...>` and JSON fallback
parsing via `tools/qwen4_tool_protocol.py`, text-only tool-result reordering
mirroring `chat_template.jinja`, and raw-byte assistant turn splicing for
exact multi-turn KV/GDN/DFlash2 prefix cache reuse.
"""
import argparse
import copy
import hmac
import json
import math
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import uuid

import codegraff_adapter as base
from codegraff_adapter import AdapterError, AdapterServer, Handler
from coding_multiturn import NativeSession
import qwen4_tool_protocol

MODEL_ALIASES = frozenset({"flint", "qwen4", "qwen4-35b-a3b"})
EFFORTS = ("xhigh", "high", "low", "off")
DEFAULT_EFFORT = "low"
WARM_TOKENS = 64
KEEPALIVE_SECONDS = 2
SENTINEL = "\x00recorded-{}\x00"
WRAPPER = "<|im_start|>assistant\n<think></think>{}<|im_end|>\n"


def _is_text_only_tool_content(content):
    if content is None or isinstance(content, str):
        return True
    if isinstance(content, list):
        return all(isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text") for part in content)
    return False


def reorder_tool_messages(messages):
    """Reorder contiguous text-only tool runs to match assistant tool_calls order."""
    out = []
    call_ids = []
    pending = []
    unresolved = False

    def flush_pending():
        nonlocal pending, unresolved
        if not pending:
            return
        if not unresolved:
            pending.sort(key=lambda item: item[0])
        for _, item in pending:
            out.append(item)
        pending = []
        unresolved = False

    for msg in messages:
        copied = copy.deepcopy(msg)
        if copied.get("role") != "tool":
            flush_pending()
            if copied.get("role") == "assistant":
                call_ids = []
                for call in copied.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id") is not None:
                        call_ids.append(str(call["id"]))
            out.append(copied)
            continue

        if not _is_text_only_tool_content(copied.get("content")):
            unresolved = True
        cid = copied.get("tool_call_id")
        match_pos = None
        if cid is not None:
            cid_str = str(cid)
            for idx, call_id in enumerate(call_ids):
                if call_id == cid_str:
                    match_pos = idx
                    break
        if match_pos is None:
            unresolved = True
        pending.append((match_pos, copied))

    flush_pending()
    return out


def detect_draft_dir(checkpoint):
    """Auto-detect an adjacent DFlash2 draft directory if present."""
    ckpt = Path(checkpoint)
    candidates = [ckpt.parent / "qwen4-35b-a3b-dflash2", ckpt / "dflash2"]
    for cand in candidates:
        cfg_path = cand / "config.json"
        if not cand.is_dir() or not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text())
        except (OSError, ValueError):
            continue
        model_type = str(cfg.get("model_type", "")).lower()
        arch = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
        if "target_layer_ids" in cfg or "dflash" in model_type or "dflash" in arch:
            return cand.resolve()
    return None


def default_preset_path():
    return Path(__file__).resolve().parent.parent / "src" / "mega" / "presets" / "qwen4.json"


def native_command(binary, checkpoint, context, *, knobs=None, draft=None):
    preset = Path(knobs) if knobs is not None else default_preset_path()
    command = [str(binary), "session", str(checkpoint), "--context", str(context), "--knobs", str(preset)]
    if draft is not None:
        command += ["--draft", str(draft)]
    return command


def validate_qwen4_options(payload, maximum, default_effort=DEFAULT_EFFORT):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object")
    model = payload.get("model", base.MODEL_ID)
    if not isinstance(model, str) or model not in MODEL_ALIASES:
        raise AdapterError("unknown model; use flint, qwen4, or qwen4-35b-a3b")
    effort = payload.get("reasoning_effort")
    if effort is None:
        effort = default_effort
    elif not isinstance(effort, str) or effort not in EFFORTS:
        raise AdapterError("unsupported reasoning_effort; expected xhigh, high, low, or off")

    forwarded = dict(payload)
    forwarded["model"] = base.MODEL_ID
    forwarded.pop("reasoning_effort", None)
    messages, tools, budget = base.validate_options(forwarded, maximum)
    return messages, tools, budget, effort


class Qwen4Backend(base.Backend):
    def __init__(self, tokenizer, command, context, eos, vocab_size, maximum=4096,
                 timeout=900, worker_factory=NativeSession, reasoning_effort=DEFAULT_EFFORT,
                 record=None, warm_tokens=WARM_TOKENS):
        super().__init__(tokenizer, command, context, eos, vocab_size, maximum, timeout, worker_factory)
        if reasoning_effort not in EFFORTS:
            raise AdapterError("unsupported default reasoning_effort")
        self.reasoning_effort = reasoning_effort
        self.record = record
        self.warm_tokens = warm_tokens

    def _warm(self):
        if self.warm_tokens <= 0:
            return
        ids = [(7 * i + 3) % 20000 + 1000 for i in range(self.warm_tokens)]
        response = self.worker.request(dict(id=0, tokens=ids, max_tokens=4, reset=True, return_logits=False))
        if not isinstance(response, dict) or "tokens" not in response:
            raise AdapterError("warm-up failed", 502)

    def prepare(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        messages, tools, budget, effort = validate_qwen4_options(payload, self.maximum, self.reasoning_effort)
        reordered = reorder_tool_messages(messages)
        rendered = copy.deepcopy(reordered)
        splices = {}
        for record in self.records:
            index = record["index"]
            if index >= len(reordered) or base.fingerprint(reordered[:index]) != record["prefix"]:
                continue
            current = reordered[index]
            if base.assistant_signature(current) != record["signature"]:
                continue
            if "reasoning_content" in current and current["reasoning_content"] != record["reasoning"]:
                continue
            rendered[index] = dict(role="assistant", content=SENTINEL.format(index))
            splices[index] = (record["raw"], record["thinking_prefilled"])

        text = self.tokenizer.apply_chat_template(
            rendered, tokenize=False, tools=tools, add_generation_prompt=True, reasoning_effort=effort
        )
        for index, (raw, thinking_prefilled) in splices.items():
            wrapper = WRAPPER.format(SENTINEL.format(index))
            if text.count(wrapper) != 1:
                raise AdapterError("recorded model turn did not render as expected", 500)
            open_prefix = "<|im_start|>assistant\n<think>" if thinking_prefilled else "<|im_start|>assistant\n<think></think>"
            text = text.replace(wrapper, open_prefix + raw + "\n")

        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        if not ids or any(type(token) is not int or not 0 <= token < self.vocab_size for token in ids):
            raise AdapterError("invalid template token IDs", 500)
        if len(ids) + budget > self.context:
            raise AdapterError("prompt plus reserved committed output exceeds context")
        hit = (
            not self.needs_reset
            and len(ids) >= len(self.cached_ids)
            and ids[:len(self.cached_ids)] == self.cached_ids
        )
        reused = len(self.cached_ids) if hit else 0
        suffix = ids[reused:]
        if not suffix:
            raise AdapterError("request has no new template suffix")
        return dict(
            payload=payload,
            messages=messages,
            reordered_messages=reordered,
            tools=tools,
            budget=budget,
            ids=ids,
            suffix=suffix,
            reused=reused,
            reset=not hit,
            epoch=self.epoch,
            effort=effort,
            thinking_prefilled=(effort != "off"),
        )

    def execute(self, plan):
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if self.worker is None:
                self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
                self.worker_starts += 1
                self._warm()
            prefill_seconds, decode_seconds = 0.0, 0.0
            before = plan["reused"]
            suffix = plan["suffix"]
            response = None
            generated = []
            for start in range(0, len(suffix), base.NATIVE_CHUNK):
                if plan["epoch"] != self.epoch or self.closed:
                    raise AdapterError("request cancelled", 499)
                chunk = suffix[start:start + base.NATIVE_CHUNK]
                final = start + len(chunk) == len(suffix)
                self.sequence += 1
                request = dict(
                    id=self.sequence,
                    tokens=chunk,
                    max_tokens=plan["budget"] if final else 0,
                    reset=plan["reset"] and start == 0,
                    return_logits=False,
                )
                response = self.worker.request(request)
                generated = self._check_native(response, request, before)
                before = response["cache_after"]
                prefill_seconds += response["prefill_seconds"]
                decode_seconds += response["decode_seconds"]
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            self.cached_ids = plan["ids"] + generated
            self.needs_reset = False
            raw = self.tokenizer.decode(
                generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            visible_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
            text = self.tokenizer.decode(
                visible_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            parsed = qwen4_tool_protocol.parse_completion(
                text, plan["tools"], stopped=response["eos"], thinking_prefilled=plan["thinking_prefilled"]
            )
            if response["eos"] and plan["payload"].get("tool_choice") == "required" and not parsed["tool_calls"]:
                raise AdapterError("model did not produce the required function call", 502)
            if plan["payload"].get("parallel_tool_calls") is False and len(parsed["tool_calls"]) > 1:
                raise AdapterError("model produced multiple calls when disabled", 502)
            request_id = "chatcmpl-" + uuid.uuid4().hex
            for index, call in enumerate(parsed["tool_calls"]):
                call["id"] = "call_{}_{}".format(request_id[9:], index)
            message = dict(role="assistant", content=parsed["content"])
            if parsed["reasoning_content"]:
                message["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                message["tool_calls"] = parsed["tool_calls"]
            normalized = base.normalize_messages(
                plan["reordered_messages"] + [message, dict(role="user", content="")]
            )[-2]
            if (
                response["eos"]
                and raw.endswith(qwen4_tool_protocol.IM_END)
                and list(self.tokenizer.encode(raw, add_special_tokens=False)) == generated
            ):
                self.records.append(dict(
                    index=len(plan["reordered_messages"]),
                    prefix=base.fingerprint(plan["reordered_messages"]),
                    signature=base.assistant_signature(normalized),
                    raw=raw,
                    reasoning=parsed["reasoning_content"],
                    effort=plan["effort"],
                    thinking_prefilled=plan["thinking_prefilled"],
                ))
                self.records = self.records[-256:]
            result = dict(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=base.MODEL_ID,
                choices=[dict(index=0, message=message, finish_reason=parsed["finish_reason"])],
                usage=dict(
                    prompt_tokens=len(plan["ids"]),
                    completion_tokens=len(generated),
                    total_tokens=len(plan["ids"]) + len(generated),
                    prompt_tokens_details=dict(cached_tokens=plan["reused"]),
                ),
                nanoattention=dict(
                    cache_reset=plan["reset"],
                    reused_prefix_tokens=plan["reused"],
                    new_prefill_tokens=len(suffix),
                    cache_after=response["cache_after"],
                    prefill_seconds=prefill_seconds,
                    decode_seconds=decode_seconds,
                    kv_allocated_bytes=response["kv_allocated_bytes"],
                    kv_valid_bytes=response["kv_valid_bytes"],
                    kv_storage=response.get("kv_storage", "fp32"),
                    speculative_batches=response.get("speculative_batches", 0),
                    speculative_proposed=response.get("speculative_proposed", 0),
                    speculative_accepted=response.get("speculative_accepted", 0),
                    effective_max_tokens=plan["budget"],
                    sampling="greedy",
                ),
            )
            self.metrics.append(dict(
                result["nanoattention"],
                prompt_tokens=len(plan["ids"]),
                completion_tokens=len(generated),
                finish_reason=parsed["finish_reason"],
                tool_call_count=len(parsed["tool_calls"]),
                worker_starts=self.worker_starts,
            ))
            self.metrics = self.metrics[-256:]
            if self.record:
                na = result["nanoattention"]
                line = dict(
                    index=len(self.metrics),
                    prompt_ids=plan["ids"],
                    suffix_ids=plan["suffix"],
                    generated_ids=generated,
                    reused_prefix_tokens=plan["reused"],
                    reset=plan["reset"],
                    prefill_seconds=na["prefill_seconds"],
                    decode_seconds=na["decode_seconds"],
                    speculative_batches=na.get("speculative_batches", 0),
                    speculative_proposed=na.get("speculative_proposed", 0),
                    speculative_accepted=na.get("speculative_accepted", 0),
                    finish_reason=parsed["finish_reason"],
                    tool_calls=[c["function"]["name"] for c in parsed["tool_calls"]],
                )
                with open(self.record, "a") as stream:
                    stream.write(json.dumps(line) + "\n")
            return result
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False


class Qwen4Handler(Handler):
    def do_GET(self):
        if self.path == "/v1/models" and self.authenticated():
            self.json_response(200, dict(
                object="list",
                data=[
                    dict(id=alias, object="model", owned_by="nanoattention", context_length=self.server.backend.context)
                    for alias in ("flint", "qwen4", "qwen4-35b-a3b")
                ],
            ))
            return
        super().do_GET()

    def do_POST(self):
        backend = self.server.backend
        acquired, started, worker = False, False, None
        try:
            if self.path != "/v1/chat/completions":
                raise AdapterError("unknown endpoint", 404)
            if not self.authenticated():
                raise AdapterError("unauthorized", 401)
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise AdapterError("one Content-Length is required")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise AdapterError("invalid Content-Length")
            if not 0 < length <= self.server.max_body:
                raise AdapterError("request body exceeds limit", 413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise AdapterError("incomplete request body")
            try:
                def invalid_constant(unused):
                    raise ValueError("invalid JSON constant")
                payload = json.loads(data, parse_constant=invalid_constant)
            except (ValueError, UnicodeError):
                raise AdapterError("invalid JSON request")
            if not backend.gate.acquire(blocking=False):
                raise AdapterError("one native sequence is already running", 429)
            acquired = True
            plan = backend.prepare(payload)
            if not payload.get("stream", False):
                result = backend.execute(plan)
                self.json_response(200, result)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            started = True
            result_queue = queue.Queue(maxsize=1)

            def run():
                try:
                    result_queue.put((True, backend.execute(plan)))
                except BaseException as error:
                    result_queue.put((False, error))

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            while True:
                try:
                    ok, result = result_queue.get(timeout=KEEPALIVE_SECONDS)
                    break
                except queue.Empty:
                    self.wfile.write(b": native inference in progress\n\n")
                    self.wfile.flush()
            if not ok:
                message = str(result) if isinstance(result, AdapterError) else "native inference or tool protocol failed"
                self.wfile.write(("data: " + json.dumps(dict(error=dict(message=message))) + "\n\n").encode())
            else:
                include_usage = payload.get("stream_options", {}).get("include_usage", False)
                for event in base.sse_events(result, include_usage):
                    self.wfile.write(("data: " + json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
            if acquired:
                backend.abort()
        except Exception as error:
            if started:
                backend.abort()
            else:
                status = error.status if isinstance(error, AdapterError) else 502
                message = str(error) if isinstance(error, AdapterError) else "native inference or tool protocol failed"
                self.json_response(status, dict(error=dict(message=message, type="invalid_request_error" if status < 500 else "server_error")))
        finally:
            if worker is not None and worker.is_alive():
                backend.abort()
                worker.join(timeout=10)
            if acquired:
                backend.gate.release()
            self.close_connection = True


class Qwen4AdapterServer(AdapterServer):
    def __init__(self, address, backend, api_key, max_body=base.MAX_BODY):
        self.backend, self.api_key, self.max_body = backend, api_key, max_body
        super(AdapterServer, self).__init__(address, Qwen4Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano")
    parser.add_argument("--knobs", type=Path, help="knobs JSON preset (default: src/mega/presets/qwen4.json)")
    parser.add_argument("--draft", type=Path, help="DFlash 2 draft checkpoint directory")
    parser.add_argument("--no-draft", action="store_true", help="disable auto-detection of DFlash 2 draft")
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default=DEFAULT_EFFORT)
    parser.add_argument("--port", type=int, default=8080, help="loopback only; 0 chooses a disposable port")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=4096, help="server output cap, including committed EOS")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    if args.draft is not None and args.no_draft:
        parser.error("--draft and --no-draft are mutually exclusive")
    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    max_ctx = text.get("max_position_embeddings", text.get("model_max_length", 1048576))
    vocab_size = text.get("vocab_size", config.get("vocab_size", 248320))
    eos = config.get("eos_token_id", text.get("eos_token_id", [248046, 248044]))
    eos = eos if isinstance(eos, list) else [eos]
    if not 0 < args.context <= max_ctx or not 0 < args.max_tokens < args.context:
        parser.error("invalid context or output cap")
    if not 0 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("invalid port or timeout")

    draft_dir = None if args.no_draft else (args.draft.resolve() if args.draft else detect_draft_dir(args.checkpoint))
    command = native_command(
        args.binary.resolve(),
        args.checkpoint.resolve(),
        args.context,
        knobs=args.knobs.resolve() if args.knobs else None,
        draft=draft_dir,
    )
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.checkpoint), local_files_only=True, trust_remote_code=False, fix_mistral_regex=False
    )
    tokenizer.chat_template = (args.checkpoint / "chat_template.jinja").read_text()
    backend = Qwen4Backend(
        tokenizer, command, args.context, eos, vocab_size, args.max_tokens, args.timeout,
        reasoning_effort=args.reasoning_effort, record=args.record,
    )
    server = Qwen4AdapterServer(("127.0.0.1", args.port), backend, os.environ.get("NANOATTENTION_API_KEY", "local"))
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(json.dumps(dict(
        event="ready",
        host="127.0.0.1",
        port=server.server_port,
        model=base.MODEL_ID,
        context_length=args.context,
        draft=str(draft_dir) if draft_dir else None,
        reasoning_effort=args.reasoning_effort,
    )), flush=True)
    try:
        stopped.wait()
    finally:
        backend.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()

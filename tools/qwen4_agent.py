#!/usr/bin/env python3
"""Run terminal Graff as a coding agent on Qwen4-35B-A3B (+ DFlash2), on an owned loopback adapter.

Graff connects via its built-in `nanoattention` provider (`nanoattention/flint`)
pointing at the loopback adapter (`tools/qwen4_adapter.py`), which runs `nano session`.
No global Graff configuration is modified, and owned child processes are torn
down cleanly on exit.
"""
import argparse
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile

import graff_native as native
import qwen4_adapter


def sandbox_profile(workspace):
    home = Path.home()
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        '(allow file-write* (subpath "{}"))'.format(workspace),
        '(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))',
        '(allow file-write* (subpath "{}") (subpath "{}") (subpath "{}") (subpath "{}"))'.format(
            home / ".graff", home / ".harness", home / ".codegraff", home / "Library/Caches"
        ),
        "".join('(deny file-read* (subpath "{}"))'.format(home / sub) for sub in (
            ".ssh", ".aws", ".config", ".gnupg", ".netrc", "Library/Preferences/.wrangler", ".npmrc"
        )),
        "(deny network-outbound)",
        '(allow network-outbound (remote ip "localhost:*"))',
        '(allow network-outbound (remote unix-socket))',
        "",
    ])


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano")
    parser.add_argument("--knobs", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--no-draft", action="store_true")
    parser.add_argument("--reasoning-effort", choices=qwen4_adapter.EFFORTS, default=qwen4_adapter.DEFAULT_EFFORT)
    parser.add_argument("--graff", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--sandbox", action="store_true")
    args = parser.parse_args(argv[:split])
    args.graff_args = argv[split + 1:]
    if args.draft is not None and args.no_draft:
        parser.error("--draft and --no-draft are mutually exclusive")
    if not 0 < args.max_tokens < args.context:
        parser.error("require 0 < --max-tokens < --context")
    for name in ("checkpoint", "graff", "workspace", "binary"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.workspace.is_dir() or not args.checkpoint.is_dir():
        parser.error("workspace and checkpoint must be existing directories")
    return args


def run(args):
    built_in = native.supports_builtin_flint(args.graff)
    lease = native.RouterLease(args.workspace)
    if not built_in:
        lease.check()
    server = agent = profile = None
    env = dict(
        os.environ,
        NANOATTENTION_API_KEY=secrets.token_urlsafe(32),
        GRAFF_CONTEXT=str(args.context),
        GRAFF_NO_TELEMETRY="1",
    )
    previous = {}

    def interrupted(signum, frame):
        raise native.Interrupted(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupted)
        adapter = [
            sys.executable, "-B", str(Path(__file__).with_name("qwen4_adapter.py")),
            str(args.checkpoint),
            "--binary", str(args.binary),
            "--port", "0",
            "--context", str(args.context),
            "--max-tokens", str(args.max_tokens),
            "--timeout", str(args.timeout),
            "--reasoning-effort", args.reasoning_effort,
        ]
        if args.knobs is not None:
            adapter += ["--knobs", str(args.knobs.resolve())]
        if args.draft is not None:
            adapter += ["--draft", str(args.draft.resolve())]
        if args.no_draft:
            adapter.append("--no-draft")
        if args.record is not None:
            adapter += ["--record", str(args.record)]
        server = subprocess.Popen(adapter, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        port = native.receive_ready(server, min(180, args.timeout), args.context)
        if built_in:
            env["GRAFF_NANOATTENTION_URL"] = "http://127.0.0.1:{}/v1/chat/completions".format(port)
        else:
            lease.acquire(port)
        command = [
            str(args.graff), "--model", "nanoattention/flint",
            "--no-subagent-tier", "--subagent-provider", "nanoattention",
            "--subagent-model", "flint", "--no-telemetry",
        ] + args.graff_args
        if args.sandbox:
            profile = tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False)
            profile.write(sandbox_profile(args.workspace))
            profile.close()
            command = ["/usr/bin/sandbox-exec", "-f", profile.name] + command
        agent = subprocess.Popen(command, cwd=args.workspace, env=env, start_new_session=False)
        return agent.wait(timeout=args.timeout)
    finally:
        for signum in previous:
            signal.signal(signum, signal.SIG_IGN)
        try:
            try:
                native.stop_owned(agent)
            finally:
                try:
                    native.stop_owned(server)
                finally:
                    lease.release()
                    if profile is not None:
                        try:
                            os.unlink(profile.name)
                        except OSError:
                            pass
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def main(argv=None):
    try:
        return run(parse_args(argv))
    except native.Interrupted as error:
        return 128 + error.signum
    except KeyboardInterrupt:
        return 130
    except native.LaunchError as error:
        print("qwen4_agent: " + str(error), file=sys.stderr)
        return 1
    except (OSError, subprocess.TimeoutExpired):
        print("qwen4_agent: local process failed or exceeded its time budget", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

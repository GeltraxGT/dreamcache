"""DreamCache command line: ``python3 -m dreamcache bench|demo|serve``.

Exit codes: 0 success, 2 usage error (argparse), 1 runtime failure.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import workloads
from .server import compute, make_engine, make_server

__all__ = ["main"]


def _cmd_bench(args: argparse.Namespace) -> int:
    """Delegate to bench/benchmark.py (single source of bench logic)."""
    bench = Path(__file__).resolve().parent.parent / "bench" / "benchmark.py"
    if not bench.is_file():
        print(f"benchmark script not found at {bench} "
              "(bench/ ships with the repo checkout)", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(bench),
           "--seed", str(args.seed),
           "--sessions", str(args.sessions),
           "--budget", str(args.budget),
           "--capacity", str(args.capacity)]
    if args.workload:
        cmd += ["--workload", args.workload]
    return subprocess.call(cmd)


def _cmd_demo(args: argparse.Namespace) -> int:
    """Replay synthetic shopping sessions; show one session's dream trace."""
    sessions = workloads.shopping(args.seed, args.sessions)
    split = int(len(sessions) * 0.7)
    train, test = sessions[:split], sessions[split:]
    engine, source = make_engine(compute, budget=args.budget)
    print("DreamCache demo -- SYNTHETIC shopping sessions")
    print(f"engine: {source}")
    print(f"training on {len(train)} sessions, replaying {len(test)}...")
    for i, session in enumerate(train):
        for key in session:
            engine.request(f"train-{i}", key)
        engine.end_session(f"train-{i}")
    for i, session in enumerate(test):
        for key in session:
            result = engine.request(f"test-{i}", key)
            if i == 0:
                mark = "DREAM HIT " if result["source"] == "dream" \
                    else "origin    "
                print(f"  {mark} {key}")
        engine.end_session(f"test-{i}")
    stats = engine.stats()
    print(f"requests={stats['requests']} dream_hits={stats['dream_hits']} "
          f"hit_rate={stats['hit_rate']:.3f}")
    print(f"dreams formed={stats['dreams_formed']} "
          f"popped={stats['dreams_popped']} "
          f"evaporated={stats['dreams_evaporated']} "
          f"accuracy={stats['dream_accuracy']:.3f} "
          f"wasted_units={stats['wasted_compute_units']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    server = make_server(port=args.port, mode=args.mode, budget=args.budget)
    host, port = server.server_address[:2]
    print(f"DreamCache {args.mode} server on http://{host}:{port} "
          f"(stats: /__dream/stats) -- Ctrl-C to stop")
    if args.mode == "dream":
        print(f"engine: {server.engine_source}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dreamcache",
        description="Speculative backend that dreams your next requests.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser(
        "bench", help="run the synthetic benchmark (bench/benchmark.py)")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--sessions", type=int, default=400)
    p_bench.add_argument("--budget", type=int, default=100)
    p_bench.add_argument("--capacity", type=int, default=128)
    p_bench.add_argument("--workload", choices=list(workloads.WORKLOADS),
                         default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_demo = sub.add_parser(
        "demo", help="replay synthetic shopping sessions with a trace")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--sessions", type=int, default=200)
    p_demo.add_argument("--budget", type=int, default=100)
    p_demo.set_defaults(func=_cmd_demo)

    p_serve = sub.add_parser("serve", help="run the demo HTTP server")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--mode", choices=["dream", "reactive"],
                         default="dream")
    p_serve.add_argument("--budget", type=int, default=100)
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    if getattr(args, "sessions", 1) < 1 or getattr(args, "budget", 0) < 0:
        parser.error("sessions >= 1 and budget >= 0 required")
    try:
        return args.func(args)
    except Exception as exc:
        print(f"dreamcache {args.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

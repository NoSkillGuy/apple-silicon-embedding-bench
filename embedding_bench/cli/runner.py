#!/usr/bin/env python3
"""CLI: PyTorch (MPS/CPU) embedding benchmark only."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from embedding_bench.bench.torch import result_to_dict, run_model_benchmark
from embedding_bench.dataset import build_dataset
from embedding_bench.formatting import format_parameter_count
from embedding_bench.quiet_env import configure_benchmark_console
from embedding_bench.models.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    get_spec_by_key,
    resolve_device,
)


def _parse_batch_sizes(s: str) -> list[int]:
    parts = [p.strip() for p in s.replace(" ", "").split(",") if p.strip()]
    out: list[int] = []
    for p in parts:
        out.append(int(p))
    return sorted(set(out))


def _pick_specs(keys: list[str] | None) -> list[ModelSpec]:
    if not keys:
        return list(MODEL_REGISTRY)
    return [get_spec_by_key(k) for k in keys]


def _fmt_num(x: float, nd: int = 1) -> str:
    if x != x:  # nan
        return "nan"
    return f"{x:.{nd}f}"


def print_table(
    rows: list[dict[str, str]],
    columns: list[tuple[str, str]],
) -> None:
    widths = [max(len(col), max((len(r[k]) for r in rows), default=0)) for k, col in columns]
    header = " | ".join(col.ljust(widths[i]) for i, (_, col) in enumerate(columns))
    sep = "-+-".join("-" * w for w in widths)
    print(header)
    print(sep)
    for r in rows:
        print(" | ".join(r[k].ljust(widths[i]) for i, (k, _) in enumerate(columns)))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark small embedding models (CPU/MPS).")
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Run batched throughput only for this size (overrides --batch-sizes).",
    )
    p.add_argument(
        "--batch-sizes",
        type=str,
        default="1,8,32",
        help="Comma-separated batch sizes for throughput runs (default: 1,8,32).",
    )
    p.add_argument(
        "--table-throughput-batch",
        type=int,
        default=8,
        help="Which batch size to show in the summary Throughput column (default: 8).",
    )
    p.add_argument("--device", type=str, default=None, help="Force torch device (e.g. cpu, mps).")
    p.add_argument("--models", type=str, default=None, help="Comma-separated model keys (default: all).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing.")
    p.add_argument("--output", type=Path, default=Path("results.json"), help="JSON results path.")
    p.add_argument("--log-file", type=Path, default=Path("benchmark.log"), help="Append raw text log.")
    p.add_argument(
        "--json-include-batch-times",
        action="store_true",
        help="Include per-batch timings arrays in results.json (larger file).",
    )
    args = p.parse_args(argv)
    configure_benchmark_console()

    if args.batch_size is not None:
        batch_sizes = [int(args.batch_size)]
    else:
        batch_sizes = _parse_batch_sizes(args.batch_sizes)

    model_keys = [k.strip() for k in args.models.split(",")] if args.models else None
    specs = _pick_specs(model_keys)

    items = build_dataset()
    device = resolve_device(args.device)

    log_lines: list[str] = []
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
        log_lines.append(line)
        print(msg, file=sys.stderr)

    log(f"Device: {device} (MPS available: {torch.backends.mps.is_available()})")
    log(f"Dataset: {len(items)} items (100 short / 100 medium / 20 long)")
    log(f"Batch sizes: {batch_sizes} | warmup: {args.warmup}")

    results: list[dict] = []
    table_rows: list[dict[str, str]] = []

    for spec in specs:
        log(f"--- Loading {spec.display_name} ({spec.hf_model_id}) ---")
        r = run_model_benchmark(
            spec,
            items,
            device=args.device,
            batch_sizes=batch_sizes,
            warmup_iterations=args.warmup,
        )
        payload = result_to_dict(r)
        if not args.json_include_batch_times and "batches" in payload:
            slim_batches: dict = {}
            for bs, binfo in payload["batches"].items():
                bcopy = {k: v for k, v in binfo.items() if k != "batch_times_ms"}
                slim_batches[str(bs)] = bcopy
            payload["batches"] = slim_batches
        payload["hf_model_id"] = spec.hf_model_id
        payload["display_name"] = spec.display_name
        results.append(payload)

        if r.error:
            log(f"ERROR {spec.key}: {r.error}")
            err_l = r.error.lower()
            if "gated" in err_l or "403" in r.error or "authorized" in err_l:
                log(
                    "Hint: on the model page, accept the license. "
                    "If you use a fine-grained token, enable "
                    "'Access to public gated repositories' in "
                    "https://huggingface.co/settings/tokens (or use a classic read token). "
                    "Then export HF_TOKEN and retry."
                )
            if "fine-grained" in err_l or "public gated" in err_l:
                log(
                    "Hint (403 + fine-grained): your token must allow gated public repos; "
                    "edit the token or switch to a classic token with read access."
                )
            if "einops" in err_l:
                log("Hint: `pip install einops` (declared in requirements.txt).")
            if (
                "couldn't connect" in err_l
                or "could not connect" in err_l
                or "internet connection" in err_l
                or "cached files" in err_l
                or "offline" in err_l
            ):
                log(
                    "Hint: Hub unreachable or model not cached yet. Fix network/VPN/firewall, "
                    "or download once while online (`hf download <repo>` or run with internet). "
                    "Skip with: --models bge_small,e5_small,nomic_v2"
                )
            table_rows.append(
                {
                    "model": spec.display_name,
                    "params": "—",
                    "latency_ms": "—",
                    "p95_ms": "—",
                    "throughput_eps": "—",
                    "tokens_per_s": "—",
                    "memory_mb": "—",
                }
            )
            continue

        sr = r.single_request
        tt_key = args.table_throughput_batch
        if tt_key not in r.batches:
            tt_key = max(r.batches.keys(), default=1)
        bt = r.batches.get(tt_key, {})

        table_rows.append(
            {
                "model": spec.display_name,
                "params": format_parameter_count(r.num_parameters),
                "latency_ms": _fmt_num(sr.get("avg_latency_ms", float("nan")), 2),
                "p95_ms": _fmt_num(sr.get("p95_latency_ms", float("nan")), 2),
                "throughput_eps": _fmt_num(bt.get("embeddings_per_sec", 0.0), 1),
                "tokens_per_s": _fmt_num(bt.get("tokens_per_sec", 0.0), 1),
                "memory_mb": _fmt_num(r.memory_mb_peak, 0),
            }
        )

    fastest: str | None = None
    best_eps = -1.0
    for row, spec in zip(table_rows, specs):
        if row["throughput_eps"] == "—":
            continue
        try:
            eps = float(row["throughput_eps"])
        except ValueError:
            continue
        if eps > best_eps:
            best_eps = eps
            fastest = row["model"]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "batch_sizes": batch_sizes,
        "table_throughput_batch": args.table_throughput_batch,
        "fastest_model_by_throughput": fastest,
        "fastest_embeddings_per_sec": best_eps if fastest else None,
        "elapsed_s": time.perf_counter() - t0,
        "models": results,
    }

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print()
    print("Comparison (single-request avg/p95 over all inputs; throughput at batch size "
          f"{args.table_throughput_batch} unless missing)")
    print()
    print_table(
        table_rows,
        [
            ("model", "Model"),
            ("params", "Params"),
            ("latency_ms", "Latency(ms)"),
            ("p95_ms", "p95(ms)"),
            ("throughput_eps", "Throughput (emb/s)"),
            ("tokens_per_s", "Tokens/s (approx)"),
            ("memory_mb", "Memory(MB)"),
        ],
    )
    print()
    if fastest:
        print(
            f"Fastest on this Mac (by throughput at batch={args.table_throughput_batch}): "
            f"{fastest} (~{_fmt_num(best_eps, 1)} embeddings/sec)."
        )
    else:
        print("No successful runs; see log for errors.")

    print(f"\nWrote {args.output.resolve()} and {args.log_file.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

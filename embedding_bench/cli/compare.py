#!/usr/bin/env python3
"""CLI: PyTorch + MLX comparison on the same dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from embedding_bench.bench.mlx import result_mlx_to_dict, run_model_benchmark_mlx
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
    return sorted(set(int(p) for p in parts))


def _pick_specs(keys: list[str] | None) -> list[ModelSpec]:
    if not keys:
        return list(MODEL_REGISTRY)
    return [get_spec_by_key(k) for k in keys]


def _fmt_num(x: float, nd: int = 1) -> str:
    if x != x:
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
    p = argparse.ArgumentParser(
        description="Compare PyTorch (MPS/CPU) vs MLX embedding inference on the same inputs."
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batched throughput only for this size (overrides --batch-sizes).",
    )
    p.add_argument("--batch-sizes", type=str, default="1,8,32")
    p.add_argument("--table-throughput-batch", type=int, default=8)
    p.add_argument("--device", type=str, default=None, help="PyTorch device (e.g. cpu, mps).")
    p.add_argument("--models", type=str, default=None)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--output", type=Path, default=Path("results_compare.json"))
    p.add_argument("--log-file", type=Path, default=Path("benchmark_compare.log"))
    p.add_argument(
        "--skip-torch",
        action="store_true",
        help="Only run MLX (PyTorch section empty).",
    )
    p.add_argument(
        "--skip-mlx",
        action="store_true",
        help="Only run PyTorch (MLX section empty).",
    )
    p.add_argument(
        "--json-include-batch-times",
        action="store_true",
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

    log(f"PyTorch device: {device} (MPS available: {torch.backends.mps.is_available()})")
    log(f"Dataset: {len(items)} items | batch_sizes={batch_sizes} | warmup={args.warmup}")

    combined_models: list[dict] = []
    table_rows: list[dict[str, str]] = []

    for spec in specs:
        torch_payload: dict | None = None
        mlx_payload: dict | None = None
        mlx_entry = None

        if not args.skip_torch:
            log(f"--- [PyTorch] {spec.display_name} ({spec.hf_model_id}) ---")
            tr = run_model_benchmark(
                spec,
                items,
                device=args.device,
                batch_sizes=batch_sizes,
                warmup_iterations=args.warmup,
            )
            torch_payload = result_to_dict(tr)
            if not args.json_include_batch_times and "batches" in torch_payload:
                slim: dict = {}
                for bs, binfo in torch_payload["batches"].items():
                    slim[str(bs)] = {k: v for k, v in binfo.items() if k != "batch_times_ms"}
                torch_payload["batches"] = slim
            torch_payload["hf_model_id"] = spec.hf_model_id
            torch_payload["display_name"] = spec.display_name
            torch_payload["runtime"] = "pytorch"
            if tr.error:
                log(f"ERROR pytorch {spec.key}: {tr.error}")

        if not args.skip_mlx:
            log(f"--- [MLX] {spec.display_name} ---")
            mr, mlx_entry = run_model_benchmark_mlx(
                spec,
                items,
                batch_sizes=batch_sizes,
                warmup_iterations=args.warmup,
            )
            mlx_payload = result_mlx_to_dict(mr, mlx_entry)
            if not args.json_include_batch_times and mlx_payload and "batches" in mlx_payload:
                slim_m: dict = {}
                for bs, binfo in mlx_payload["batches"].items():
                    slim_m[str(bs)] = {k: v for k, v in binfo.items() if k != "batch_times_ms"}
                mlx_payload["batches"] = slim_m
            if mlx_payload:
                mlx_payload["display_name"] = spec.display_name
                mlx_payload["hf_model_id"] = spec.hf_model_id
            if mr.error:
                if mlx_entry is None:
                    log(f"SKIP mlx {spec.key}: {mr.error}")
                else:
                    log(f"ERROR mlx {spec.key}: {mr.error}")

        combined_models.append(
            {
                "spec_key": spec.key,
                "display_name": spec.display_name,
                "hf_model_id": spec.hf_model_id,
                "pytorch": torch_payload,
                "mlx": mlx_payload,
            }
        )

        ttb = args.table_throughput_batch

        def row_for(runtime_label: str, rdict: dict | None) -> dict[str, str]:
            if not rdict or rdict.get("error"):
                return {
                    "model": spec.display_name,
                    "params": "—",
                    "runtime": runtime_label,
                    "latency_ms": "—",
                    "p95_ms": "—",
                    "throughput_eps": "—",
                    "tokens_per_s": "—",
                    "memory_mb": "—",
                    "note": "",
                }
            sr = rdict.get("single_request", {})
            batches = rdict.get("batches", {})
            tk = str(ttb)
            if tk not in batches and batches:
                tk = str(max(int(k) for k in batches.keys()))
            bt = batches.get(tk, {})
            note = ""
            if runtime_label == "mlx" and rdict.get("mlx_note"):
                note = "(see mlx_note)"
            return {
                "model": spec.display_name,
                "params": format_parameter_count(rdict.get("num_parameters")),
                "runtime": runtime_label,
                "latency_ms": _fmt_num(sr.get("avg_latency_ms", float("nan")), 2),
                "p95_ms": _fmt_num(sr.get("p95_latency_ms", float("nan")), 2),
                "throughput_eps": _fmt_num(bt.get("embeddings_per_sec", 0.0), 1),
                "tokens_per_s": _fmt_num(bt.get("tokens_per_sec", 0.0), 1),
                "memory_mb": _fmt_num(rdict.get("memory_mb_peak", 0.0), 0),
                "note": note,
            }

        if not args.skip_torch:
            table_rows.append(row_for("pytorch_mps" if device == "mps" else f"pytorch_{device}", torch_payload))
        if not args.skip_mlx:
            table_rows.append(row_for("mlx", mlx_payload))

    def fastest_for(pred: str) -> tuple[str | None, float]:
        best_n: str | None = None
        best_v = -1.0
        for row in table_rows:
            if row["runtime"] != pred:
                continue
            if row["throughput_eps"] == "—":
                continue
            try:
                v = float(row["throughput_eps"])
            except ValueError:
                continue
            if v > best_v:
                best_v = v
                best_n = row["model"]
        return best_n, best_v

    pt_label = "pytorch_mps" if device == "mps" else f"pytorch_{device}"
    fastest_pt, best_pt = fastest_for(pt_label)
    fastest_mlx, best_mlx = fastest_for("mlx")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pytorch_device": device,
        "batch_sizes": batch_sizes,
        "table_throughput_batch": args.table_throughput_batch,
        "fastest_pytorch_by_throughput": fastest_pt,
        "fastest_pytorch_embeddings_per_sec": best_pt if fastest_pt else None,
        "fastest_mlx_by_throughput": fastest_mlx,
        "fastest_mlx_embeddings_per_sec": best_mlx if fastest_mlx else None,
        "elapsed_s": time.perf_counter() - t0,
        "models": combined_models,
    }

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print()
    print(
        f"Comparison: PyTorch ({device}) vs MLX — single-request avg/p95; "
        f"throughput at batch {args.table_throughput_batch}"
    )
    print()
    print_table(
        table_rows,
        [
            ("model", "Model"),
            ("params", "Params"),
            ("runtime", "Runtime"),
            ("latency_ms", "Latency(ms)"),
            ("p95_ms", "p95(ms)"),
            ("throughput_eps", "Throughput (emb/s)"),
            ("tokens_per_s", "Tokens/s"),
            ("memory_mb", "Memory(MB)"),
            ("note", "Note"),
        ],
    )
    print()
    if fastest_pt:
        print(f"Fastest PyTorch ({pt_label}): {fastest_pt} (~{_fmt_num(best_pt, 1)} emb/s).")
    if fastest_mlx:
        print(f"Fastest MLX: {fastest_mlx} (~{_fmt_num(best_mlx, 1)} emb/s).")
    print(f"\nWrote {args.output.resolve()} and {args.log_file.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

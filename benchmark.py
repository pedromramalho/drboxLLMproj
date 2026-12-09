"""Medir inferência sequencial com Gemma residente em CUDA."""
import argparse
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

from llmStratup import CUDA_MODEL_ID, generate_text, load_cuda_model


class TokenClock:
    """O streamer recebe primeiro o prompt e depois os tokens gerados em CPU."""
    def __init__(self):
        self.prompt_seen = False
        self.first = self.last = None

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        self.last = perf_counter()
        if self.first is None:
            self.first = self.last

    def end(self):
        pass


def measure(torch, tokenizer, model, prompt, limit):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    clock = TokenClock()
    start = perf_counter()
    _, inputs, outputs = generate_text(tokenizer, model, prompt, limit, streamer=clock)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if clock.first is None:
        raise RuntimeError("A geração terminou sem emitir tokens.")
    span = clock.last - clock.first
    return dict(input_tokens=inputs, output_tokens=outputs, latency_s=elapsed,
                ttft_s=clock.first - start,
                decode_tokens_s=(outputs - 1) / span if span > 0 else None,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def summary(rows):
    result = {}
    for key in ("ttft_s", "latency_s", "decode_tokens_s"):
        values = sorted(row[key] for row in rows if row[key] is not None)
        if values:
            result[key] = {"p50": median(values), "p95": values[math.ceil(.95 * len(values)) - 1]}
    result["peak_reserved_mib"] = max(row["peak_reserved_mib"] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--prompt-file", type=Path, help="Texto UTF-8 de um pedido representativo")
    args = parser.parse_args()
    if min(args.runs, args.max_tokens) < 1:
        parser.error("--runs e --max-tokens devem ser positivos")
    prompt = (args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else
              "Explica em português europeu o que é um folheto informativo.").strip()
    if not prompt:
        parser.error("O ficheiro de texto está vazio.")

    import torch
    import transformers

    if not torch.cuda.is_available():
        parser.exit(1, "CUDA indisponível neste ambiente Python.\n")
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        tokenizer, model = load_cuda_model(local_files_only=True)
    except OSError as error:
        parser.exit(1, f"Falha ao carregar o modelo da cache local: {error}\n"
                    "Executa primeiro llmStratup.py para completar a cache.\n")
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    now = datetime.now(timezone.utc)
    path = Path("benchmark-" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    report = dict(utc=now.isoformat(), model=CUDA_MODEL_ID,
                  revision=getattr(model.config, "_commit_hash", None),
                  gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                  os=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
                  transformers=transformers.__version__, dtype=str(model.dtype),
                  max_tokens=args.max_tokens, planned_runs=args.runs, load_s=load_s,
                  scenario="custom" if args.prompt_file else "short", runs=[])
    print(f"Modelo carregado em {load_s:.2f} s. Relatório: {path}", flush=True)
    try:
        report["first_request"] = measure(torch, tokenizer, model, prompt, args.max_tokens)
        for number in range(1, args.runs + 1):
            row = measure(torch, tokenizer, model, prompt, args.max_tokens)
            report["runs"].append(row)
            print(f"{number}/{args.runs}: {row['latency_s']:.2f} s", flush=True)
    finally:
        if report["runs"]:
            report["summary"] = summary(report["runs"])
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

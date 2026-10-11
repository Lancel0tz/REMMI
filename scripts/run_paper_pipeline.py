#!/usr/bin/env python3
"""Run the retained paper retrieval/answering driver with an explicit frozen profile."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def commands(args):
    profile = json.loads((ROOT / 'config/paper_hybrid_runtime.json').read_text())
    for split in ('standard', 'hard') if args.split == 'both' else (args.split,):
        qa = 'atm-bench.json' if split == 'standard' else 'atm-bench-hard.json'
        yield [sys.executable, str(ROOT / 'scripts/eval_with_best_config_complete.py'),
               '--qa-file', str(ROOT / 'data/atm-bench' / qa),
               '--config-file', str(ROOT / profile['scoring_configs'][split]),
               '--output-dir', str(args.output_root.resolve() / split),
               '--device', args.device, '--provider', 'vllm', '--api-base', args.api_base,
               '--model', args.answerer_model,
               '--text-embedding-model', profile['text_model'],
               '--vl-embedding-model', profile['vision_model'],
               '--use-reranker', '--reranker-model', profile['reranker_model'],
               '--reranker-max-length', str(profile['reranker_max_length']),
               '--rerank-top-k', str(profile['rerank_input_k']),
               '--retrieval-top-k', str(profile['output_top_k']),
               '--vl-adaptive', '--weight-vl-base', str(profile['weight_vl_base']),
               '--weight-vl-visual', str(profile['weight_vl_visual']),
               '--insert-raw-images', '--num-frames', '8', '--max-total-frames', '32',
               '--max-workers', '2']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['standard', 'hard', 'both'], default='both')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--api-base', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--answerer-model', default='Qwen/Qwen3-VL-8B-Instruct-FP8')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'output/paper_hybrid_reconstructed')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for cmd in commands(args):
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

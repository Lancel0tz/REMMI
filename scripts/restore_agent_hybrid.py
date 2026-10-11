#!/usr/bin/env python3
"""Rebuild v8/v9 hybrid-ready sandboxes without altering historical experiment roots."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8765/search')
    parser.add_argument('--root', type=Path, default=ROOT / 'agent_systems/restored_hybrid')
    args = parser.parse_args()
    destinations = {mode: args.root.resolve() / mode for mode in ('org_remmi9', 'org_remmi8')}
    if any(path.exists() for path in destinations.values()):
        parser.error('Destination exists; choose a new --root to preserve prior inputs and runs')
    for mode, path in destinations.items():
        env = dict(os.environ, AGSYS_MEMORY_MODE=mode, AGSYS_EVAL_ROOT=str(path),
                   AGSYS_RETRIEVAL_ENDPOINT=args.endpoint)
        # Do not inherit a prompt selected for another memory mode.
        for key in ('AGSYS_SYSTEM_PROMPT', 'AGSYS_SYSTEM_PROMPT_SOURCE', 'AGSYS_PROMPTS_DIR'):
            env.pop(key, None)
        subprocess.run([sys.executable, 'agent_systems/prepare_sandbox.py'], cwd=ROOT, env=env, check=True)
        provenance = {
            'status': 'reconstructed_not_recovered', 'memory_mode': mode,
            'runtime_profile': json.loads((ROOT / 'config/paper_hybrid_runtime.json').read_text()),
            'historical_server_config_verified': False,
        }
        (path / 'reconstruction.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('Prepared hybrid clients; start agent_systems.hybrid_service before running agents.')
    print('One service can serve both roots when --health confirms their corpus identities match.')


if __name__ == '__main__':
    main()

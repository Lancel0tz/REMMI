#!/usr/bin/env python3
"""Persistent four-channel REMMI retrieval service; never loads questions or gold labels.

Run from the repository root with ``python -m agent_systems.hybrid_service --help``.
The sandbox client needs only Python's standard library; models live here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path


def corpus_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ('search_corpus.json', 'image_metadata.json', 'video_metadata.json', 'emails.json'):
        digest.update(name.encode())
        digest.update((path.parent / name).read_bytes())
    return digest.hexdigest()


class SearchPipeline:
    def __init__(self, retriever, reranker, records, digest, metadata):
        self.retriever = retriever
        self.reranker = reranker
        self.records = {r['id']: r for r in records}
        if len(self.records) != len(records):
            raise ValueError('Duplicate memory IDs')
        if set(self.records) != {i.item_id for i in retriever.items}:
            raise ValueError('Search projection and retrieval index have different IDs')
        if len(retriever.items) != len(self.records):
            raise ValueError('Duplicate retrieval index IDs')
        self.health = dict(metadata, backend='hybrid', corpus_sha256=digest,
                           channels=['metadata', 'sparse', 'dense', 'vision'],
                           rerank_input_k=20, default_top_k=10)

    def search(self, request):
        if request.get('corpus_sha256') != self.health['corpus_sha256']:
            raise ValueError('Corpus mismatch: restart service with this sandbox memory directory')
        if request.get('health') is True:
            return self.health
        queries = request.get('queries')
        k = request.get('top_k', 10)
        if (not isinstance(queries, list) or not 1 <= len(queries) <= 32
                or any(not isinstance(q, str) or not q.strip() or len(q) > 16000 for q in queries)):
            raise ValueError('Supply 1..32 nonempty queries of at most 16000 characters')
        if type(k) is not int or not 1 <= k <= 200:
            raise ValueError('top_k must be between 1 and 200')
        filters = request.get('filters', {})
        if not isinstance(filters, dict) or set(filters) - {'start', 'end', 'city', 'type'}:
            raise ValueError('Invalid filters')
        if any(v is not None and not isinstance(v, str) for v in filters.values()):
            raise ValueError('Filter values must be strings')
        if filters.get('type', 'any') not in ('any', 'image', 'video', 'email'):
            raise ValueError('Invalid modality')

        def keep(record):
            ts = record.get('ts') or ''
            return ((filters.get('type', 'any') in ('any', record['type']))
                    and (not filters.get('start') or bool(ts) and ts[:10] >= filters['start'])
                    and (not filters.get('end') or bool(ts) and ts[:10] <= filters['end'])
                    and (not filters.get('city') or filters['city'].lower() in (record.get('city') or '').lower()))

        output = []
        for query in queries:
            # Rank the full corpus, apply explicit CLI restrictions BEFORE selecting
            # the candidate pool, then rerank the first 20 eligible items.
            ranked = self.retriever.retrieve(query, top_k=len(self.records))
            ranked = [r for r in ranked if keep(self.records[r.item.item_id])]
            candidates = ranked[:20]
            reranked = self.reranker.rerank(query, [r.item for r in candidates]) if candidates else []
            expected = {r.item.item_id for r in candidates}
            if (len(reranked) != len(candidates)
                    or {r.item.item_id for r in reranked} != expected
                    or any(not math.isfinite(float(r.score)) for r in reranked)):
                raise RuntimeError('Reranker returned invalid candidates/scores')
            reranked = sorted(reranked, key=lambda r: -r.score)
            results = []
            for stage, group in [('reranker', reranked), ('rrf', ranked[20:])]:
                for r in group:
                    results.append(dict(self.records[r.item.item_id], score=float(r.score), score_kind=stage))
            output.append({'query': query, 'results': results[:k]})
        return {'backend': 'hybrid', 'searches': output}


def make_server(pipeline, host='127.0.0.1', port=8765):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/search':
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError('Invalid request size')
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError('Expected a JSON object')
                response = pipeline.search(request)
                status = 200
            except (ValueError, TypeError) as exc:
                status, response = 400, {'error': str(exc)}
            except Exception:
                # No silent reranker/dense fallback, and no host paths in errors.
                import traceback
                traceback.print_exc()
                status, response = 500, {'error': 'Hybrid retrieval failed; inspect service logs'}
            payload = json.dumps(response, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    # Serial inference avoids concurrent model access / GPU memory spikes.
    return HTTPServer((host, port), Handler)


def build_pipeline(args):
    from memqa.retrieve.utils import build_retrieval_items, MediaTextConfig, EmailTextConfig
    from memqa.retrieve.retrievers import SentenceTransformerRetriever, VisionRetriever
    from memqa.retrieve.rerankers import TextReranker
    from remmi.hybrid_retriever import HybridRetriever, HybridScoringConfig

    memory = args.memory_dir.resolve()
    def read(name):
        return json.loads((memory / name).read_text())
    items = build_retrieval_items(read('emails.json'), read('image_metadata.json'),
                                 read('video_metadata.json'), MediaTextConfig(), EmailTextConfig(),
                                 args.image_root.resolve(), args.video_root.resolve())
    if not items:
        raise ValueError('Empty memory corpus')
    missing = [i.item_id for i in items if i.modality in ('image', 'video')
               and not ((i.image_path if i.modality == 'image' else i.video_path)
                        and (i.image_path if i.modality == 'image' else i.video_path).is_file())]
    if missing:
        raise ValueError(f'{len(missing)} raw media files missing; cannot enable vision channel: {missing[:5]}')
    digest = corpus_digest(memory / 'search_corpus.json')
    # Include full rendered SGM + resolved media paths and file versions in cache
    # identity. A projection digest alone would miss caption/media changes.
    identity = []
    for item in items:
        record = item.to_dict()
        path = item.image_path or item.video_path
        if path:
            stat = path.stat()
            record['media_version'] = [stat.st_size, stat.st_mtime_ns]
        identity.append(record)
    index_digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    dense = SentenceTransformerRetriever(args.text_model, cache, device=args.device)
    dense.build_index(items, {'retriever': 'agent_dense', 'model': args.text_model, 'corpus': index_digest})
    vision = VisionRetriever(args.vision_model, cache, device=args.device)
    vision.build_index(items, {'retriever': 'agent_vision', 'model': args.vision_model, 'corpus': index_digest})
    config_path = args.config_file or Path(__file__).resolve().parents[1] / 'config' / (
        'best_routing_config_hard.json' if args.split == 'hard' else 'best_routing_config.json')
    scoring_values = json.loads(config_path.read_text())['hybrid_scoring_config']
    scoring_values.update(fusion='rrf', vl_adaptive=True, weight_vl=args.weight_vl_base,
                          weight_vl_visual=args.weight_vl_visual)
    scoring = HybridScoringConfig(**scoring_values)
    retriever = HybridRetriever(cache, dense_retriever=dense, vl_retriever=vision, scoring=scoring)
    retriever.build_index(items)
    reranker = TextReranker(args.reranker_model, batch_size=1, max_length=args.reranker_max_length,
                            device=args.device)
    return SearchPipeline(retriever, reranker, read('search_corpus.json'), digest,
                          {'text_model': args.text_model, 'vision_model': args.vision_model,
                           'reranker_model': args.reranker_model, 'scoring': asdict(scoring),
                           'reranker_max_length': args.reranker_max_length,
                           'provenance': 'reconstructed_not_recovered'})


def main():
    profile_path = Path(__file__).resolve().parents[1] / 'config/paper_hybrid_runtime.json'
    profile = json.loads(profile_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-dir', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--video-root', type=Path, required=True)
    parser.add_argument('--split', choices=['hard', 'standard'], default='hard')
    parser.add_argument('--config-file', type=Path)
    parser.add_argument('--cache-dir', type=Path, default=Path('output/retrieval/agent_index'))
    parser.add_argument('--device', default=None)
    parser.add_argument('--text-model', default=profile['text_model'])
    parser.add_argument('--vision-model', default=profile['vision_model'])
    parser.add_argument('--reranker-model', default=profile['reranker_model'])
    parser.add_argument('--reranker-max-length', type=int, default=profile['reranker_max_length'])
    parser.add_argument('--weight-vl-base', type=float, default=profile['weight_vl_base'])
    parser.add_argument('--weight-vl-visual', type=float, default=profile['weight_vl_visual'])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    pipeline = build_pipeline(args)
    with make_server(pipeline, args.host, args.port) as server:
        print(json.dumps(pipeline.health), flush=True)
        print(f'Ready: http://{args.host}:{server.server_port}/search', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()

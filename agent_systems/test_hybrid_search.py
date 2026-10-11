"""CPU integration tests: real hybrid fusion, deterministic neural-channel doubles.

PYTHONPATH=. python -m unittest agent_systems.test_hybrid_search
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_systems.hybrid_service import SearchPipeline, corpus_digest, make_server
from agent_systems.tools.search import hybrid_request
from remmi.hybrid_retriever import HybridRetriever, HybridScoringConfig, RetrievalResult, RetrievalItem

ROOT = Path(__file__).resolve().parents[1]


class Channel:
    def __init__(self, items, scores):
        self.items, self.scores, self.calls = items, scores, []

    def retrieve(self, query, top_k):
        self.calls.append(query)
        return sorted([RetrievalResult(i, self.scores.get(i.item_id, 0)) for i in self.items],
                      key=lambda r: -r.score)[:top_k]


class Reranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, candidates):
        self.calls.append((query, candidates))
        return [SimpleNamespace(item=i, score=float(n)) for n, i in enumerate(candidates)]


class HybridSearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = Path(self.tmp.name) / 'memory'
        self.memory.mkdir()
        for name in ('image_metadata.json', 'video_metadata.json', 'emails.json'):
            (self.memory / name).write_text('[]')
        self.records = [dict(id=f'i{i}', type='image' if i % 2 else 'email',
                             text=f'item {i} garden' if i else 'bicycle commute',
                             ts='2023-06-01', city='Tokyo' if i % 2 else 'London')
                        for i in range(30)]
        self.items = [RetrievalItem(r['id'], r['type'], r['text'],
                                   metadata={'timestamp': r['ts'], 'location': r['city']})
                      for r in self.records]
        (self.memory / 'search_corpus.json').write_text(json.dumps(self.records))
        self.dense = Channel(self.items, {'i0': 100})
        self.vision = Channel(self.items, {'i29': 100})
        self.hybrid = HybridRetriever(self.memory, self.dense, self.vision, HybridScoringConfig(
            weight_metadata=.11, weight_sparse=.28, weight_dense=.72,
            weight_vl=0, vl_adaptive=True, weight_vl_visual=.25))
        self.hybrid.build_index(self.items)
        self.reranker = Reranker()
        self.pipeline = SearchPipeline(self.hybrid, self.reranker, self.records,
                                       corpus_digest(self.memory / 'search_corpus.json'), {})

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, **kwargs):
        return dict(corpus_sha256=self.pipeline.health['corpus_sha256'], queries=['commuting'], **kwargs)

    def test_prepare_and_runner_bundle(self):
        from agent_systems.memory_variants import build_memory_variant
        source = Path(self.tmp.name) / 'source'
        source.mkdir()
        for name, entries in (
            ('image_metadata.json', [{'image_path': 'photo.jpg', 'short_caption': 'bicycle'}]),
            ('video_metadata.json', []), ('emails.json', [{'id': 'email1', 'detail': 'booking'}]),
        ):
            (source / name).write_text(json.dumps(entries))
        prepared = Path(self.tmp.name) / 'prepared'
        with patch.dict(os.environ, {'AGSYS_RETRIEVAL_ENDPOINT': 'http://127.0.0.1:8765/search'}):
            manifest = build_memory_variant(
                mode='org_remmi2', image_source=source / 'image_metadata.json',
                video_source=source / 'video_metadata.json', emails_source=source / 'emails.json',
                out_dir=prepared)
        self.assertEqual(manifest['media']['search_tool']['backend'], 'hybrid')
        copied = Path(self.tmp.name) / 'copied'
        copied.mkdir()
        script = 'source agent_systems/scripts/common.sh; agsys_copy_search_bundle "$1" "$2"'
        result = subprocess.run(['bash', '-c', script, 'test', str(prepared), str(copied)],
                                cwd=ROOT, env=dict(os.environ, AGSYS_CONFIG_LOADED='1'),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ('search.py', 'search_config.json', 'search_corpus.json'):
            self.assertEqual((copied / name).read_bytes(), (prepared / name).read_bytes())
        before = corpus_digest(prepared / 'search_corpus.json')
        (prepared / 'image_metadata.json').write_text('[]')
        self.assertNotEqual(before, corpus_digest(prepared / 'search_corpus.json'))

    def test_real_fusion_and_rerank_pool(self):
        result = self.pipeline.search(self.request())['searches'][0]['results']
        self.assertEqual(len(result), 10)
        candidates = self.reranker.calls[0][1]
        self.assertEqual(len(candidates), 20)
        self.assertIn('i0', [i.item_id for i in candidates])
        self.assertEqual(result[0]['id'], candidates[-1].item_id)
        self.assertEqual(len(self.dense.calls), 1)
        self.assertEqual(self.vision.calls, [])
        self.pipeline.search(dict(self.request(), queries=['photo of a garden']))
        self.assertEqual(self.vision.calls, ['photo of a garden'])

    def test_filters_before_candidate_cutoff_and_tail(self):
        result = self.pipeline.search(self.request(filters={'city': 'Tokyo', 'type': 'image'}))
        self.assertEqual(len(self.reranker.calls[-1][1]), 15)
        self.assertTrue(all(r['city'] == 'Tokyo' for r in result['searches'][0]['results']))
        result = self.pipeline.search(self.request(top_k=25))['searches'][0]['results']
        self.assertEqual([r['score_kind'] for r in result], ['reranker'] * 20 + ['rrf'] * 5)
        result = self.pipeline.search(self.request(filters={'start': '2024-01-01'}))
        self.assertEqual(result['searches'][0]['results'], [])

    def test_mismatch_and_no_fallback(self):
        with self.assertRaisesRegex(ValueError, 'Corpus mismatch'):
            self.pipeline.search(dict(self.request(), corpus_sha256='wrong'))
        with self.assertRaisesRegex(ValueError, 'top_k'):
            self.pipeline.search(self.request(top_k=0))
        self.reranker.rerank = lambda *_: []
        with self.assertRaisesRegex(RuntimeError, 'Reranker'):
            self.pipeline.search(self.request())
        with self.assertRaisesRegex(RuntimeError, 'Missing search_config'):
            hybrid_request(self.memory, {'queries': ['hello']})

    def test_copied_cli_http_batch_health_and_local_show(self):
        shutil.copy2(ROOT / 'agent_systems/tools/search.py', self.memory / 'search.py')
        server = make_server(self.pipeline, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = dict(endpoint=f'http://127.0.0.1:{server.server_port}/search', timeout=5)
        (self.memory / 'search_config.json').write_text(json.dumps(config))
        def run(*args):
            return subprocess.run([sys.executable, str(self.memory / 'search.py'), *args],
                                  capture_output=True, text=True, timeout=15, cwd=self.tmp.name)
        try:
            result = run('commuting', 'photo of garden', '--top-k', '2', '--city', 'Tokyo')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('### commuting', result.stdout)
            self.assertIn('### photo of garden', result.stdout)
            self.assertEqual(result.stdout.count(' | reranker'), 4)
            result = run('--health')
            self.assertEqual(json.loads(result.stdout)['channels'], ['metadata', 'sparse', 'dense', 'vision'])
            (self.memory / 'search_corpus.json').write_text('[]')
            self.assertNotEqual(run('commuting').returncode, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        (self.memory / 'search_corpus.json').write_text(json.dumps(self.records))
        result = run('commuting')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('fallback is disabled', result.stderr)
        result = run('--show', 'i0')
        self.assertEqual(result.returncode, 0)
        self.assertIn('bicycle commute', result.stdout)


if __name__ == '__main__':
    unittest.main()

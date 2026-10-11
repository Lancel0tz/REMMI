#!/usr/bin/env python3
"""Memory CLI: four-channel REMMI + RRF + reranker through a persistent service.

The client is stdlib-only; dense/vision/reranker models run outside the sandbox.
Item searches never fall back to BM25. --show and event lookup remain local;
--events is a separate BM25 event-title index, not the item retriever.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import urllib.request
import urllib.error
import math
import re
import sys
from collections import Counter
from pathlib import Path

K1 = 1.5
B = 0.75
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def bm25_scores(query_tokens: list[str], docs: list[list[str]], doc_freq: Counter, avg_len: float) -> list[float]:
    doc_count = len(docs)
    scores = [0.0] * doc_count
    for term in set(query_tokens):
        df = doc_freq.get(term)
        if not df:
            continue
        idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
        for index, doc in enumerate(docs):
            tf = doc.count(term)
            if not tf:
                continue
            denom = tf + K1 * (1 - B + B * len(doc) / avg_len)
            scores[index] += idf * tf * (K1 + 1) / denom
    return scores


def show_records(items: list[dict], ids: list[str], full: bool = False) -> None:
    by_id = {item["id"]: item for item in items}
    for record_id in ids:
        item = by_id.get(record_id.strip())
        if item is None:
            print(f"-- {record_id}: NOT FOUND")
            continue
        detail = item.get("detail") or {}
        if not full:
            # compact one-liner: enough to verify time/place/content cheaply
            caption = (detail.get("caption") or detail.get("detail") or item["text"])[:180].replace("\n", " ")
            location = (detail.get("location") or "")[:60]
            ocr = (detail.get("ocr") or "")[:40]
            line = f"{item['id']} | {item['type']} | {item.get('ts') or '?'} | {(item.get('city') or '')[:24]} | {location} | {caption}"
            if ocr:
                line += f" | ocr:{ocr}"
            print(line)
            continue
        print(f"== {item['id']} | {item['type']} | {item.get('ts') or '?'} | {item.get('city') or ''}")
        print(f"   text: {item['text']}")
        for key, value in detail.items():
            if not value:
                continue
            if isinstance(value, list):
                value = ", ".join(value)
            print(f"   {key}: {value}")


def load_events() -> list[dict]:
    events_path = Path(__file__).parent / "organized_memory.json"
    if not events_path.exists():
        return []
    with open(events_path, "r", encoding="utf-8") as handle:
        return json.load(handle).get("events", [])


def event_line(event: dict) -> str:
    title = event.get("title") or ", ".join(event.get("top_tags", [])[:4]) or "(untitled)"
    return (
        f"{event['event_id']} | {event['kind']:5s} | {event['start']}..{event['end']} "
        f"| {(event.get('city') or '')[:24]:24s} | items={event['item_count']:3d} emails={len(event.get('email_ids') or []):2d} | {title[:60]}"
    )


def search_events(queries: list[str], events: list[dict], top_k: int) -> None:
    docs = [
        tokenize(
            " ".join(
                [
                    event.get("title") or "",
                    event.get("summary") or "",
                    event.get("city") or "",
                    " ".join(event.get("cities") or []),
                    " ".join(event.get("top_tags") or []),
                    " ".join(event.get("top_entities") or []),
                    event.get("start") or "",
                ]
            )
        )
        for event in events
    ]
    doc_freq: Counter = Counter()
    for doc in docs:
        for term in set(doc):
            doc_freq[term] += 1
    avg_len = sum(len(d) for d in docs) / len(docs) if docs else 1.0
    for query in queries:
        if len(queries) > 1:
            print(f"### {query}")
        scores = bm25_scores(tokenize(query), docs, doc_freq, avg_len)
        ranked = sorted(zip(scores, events), key=lambda pair: -pair[0])[:top_k]
        for rank, (score, event) in enumerate(ranked, start=1):
            if score <= 0 and rank > 1:
                break
            print(f"{rank:2d} | {score:6.2f} | {event_line(event)}")


def show_event_members(event_id: str, events: list[dict], items: list[dict]) -> None:
    event = next((e for e in events if e["event_id"] == event_id.strip()), None)
    if event is None:
        print(f"event {event_id} NOT FOUND")
        return
    print(f"== {event_line(event)}")
    if event.get("summary"):
        print(f"   summary: {event['summary']}")
    by_id = {item["id"]: item for item in items}
    for member_id in event.get("item_ids", []):
        item = by_id.get(member_id)
        if item is None:
            print(f"   {member_id}")
            continue
        print(f"   {item['id']} | {item['type']:5s} | {item.get('ts') or '?'} | {item['text'][:70]}")
    email_ids = event.get("email_ids") or []
    if email_ids:
        print(f"   emails: {', '.join(email_ids)}")


def hybrid_request(memory_dir: Path, payload: dict) -> dict:
    config_path = memory_dir / "search_config.json"
    if not config_path.exists():
        raise RuntimeError("Missing search_config.json; rebuild the REMMI sandbox for hybrid retrieval")
    config = json.loads(config_path.read_text())
    digest = hashlib.sha256()
    for name in ("search_corpus.json", "image_metadata.json", "video_metadata.json", "emails.json"):
        digest.update(name.encode())
        digest.update((memory_dir / name).read_bytes())
    payload = dict(payload, corpus_sha256=digest.hexdigest())
    request = urllib.request.Request(config["endpoint"], data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=config.get("timeout", 300)) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Hybrid service rejected request: {exc.read().decode()}") from exc
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Hybrid service unavailable at {config['endpoint']}: {exc}. "
                           "Start agent_systems.hybrid_service; BM25 fallback is disabled.") from exc
    if result.get("backend") != "hybrid":
        raise RuntimeError("Endpoint is not a REMMI hybrid retriever")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Search personal memory (four-channel hybrid + RRF + reranker)")
    parser.add_argument("queries", nargs="*", help="one or MORE free-text queries (each searched separately)")
    parser.add_argument("--show", help="comma-separated ids: print compact records (one line each) instead of searching")
    parser.add_argument("--full", action="store_true", help="with --show: print the full projected record")
    parser.add_argument("--events", action="store_true", help="search the EVENT index instead of items (needs organized_memory.json)")
    parser.add_argument("--event", help="list an event's member items by event_id (e.g. --event P0042)")
    parser.add_argument("--health", action="store_true", help="check hybrid service and corpus identity")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--start", help="only items on/after this date (YYYY-MM-DD)")
    parser.add_argument("--end", help="only items on/before this date (YYYY-MM-DD)")
    parser.add_argument("--city", help="substring filter on city (case-insensitive)")
    parser.add_argument("--type", choices=("image", "video", "email", "any"), default="any")
    args = parser.parse_args()

    corpus_path = Path(__file__).parent / "search_corpus.json"
    with open(corpus_path, "r", encoding="utf-8") as handle:
        items = json.load(handle)

    if args.health:
        print(json.dumps(hybrid_request(corpus_path.parent, {"health": True}), indent=2))
        return
    if args.show:
        show_records(items, args.show.split(","), full=args.full)
        return
    if args.event:
        show_event_members(args.event, load_events(), items)
        return
    if args.events:
        events = load_events()
        if not events:
            print("no event index available (organized_memory.json missing)")
            sys.exit(1)
        if not args.queries:
            print("provide a query for --events")
            sys.exit(1)
        search_events(args.queries, events, args.top_k)
        return
    if not args.queries:
        print("provide at least one query, or --show <ids> / --events / --event <id>")
        sys.exit(1)

    response = hybrid_request(corpus_path.parent, {
        "queries": args.queries, "top_k": args.top_k,
        "filters": {"start": args.start, "end": args.end, "city": args.city, "type": args.type},
    })
    for search in response["searches"]:
        if len(args.queries) > 1:
            print(f"### {search['query']}")
        if not search["results"]:
            print("no items match the filters; relax --start/--end/--city/--type")
        for rank, item in enumerate(search["results"], start=1):
            snippet = item["text"][:80].replace("\n", " ")
            print(f"{rank:2d} | {item['score']:.6f} | {item['id']} | {item['type']:5s} | {item.get('ts') or '?':16s} | {(item.get('city') or '')[:22]:22s} | {snippet} | {item['score_kind']}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"search error: {exc}", file=sys.stderr)
        sys.exit(1)

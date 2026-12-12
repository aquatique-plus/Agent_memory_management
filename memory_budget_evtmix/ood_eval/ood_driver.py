"""Parallel driver for the repo's ReMA OOD pipelines (MSC, MemBench).

Reuses MemoryADD / MemorySearch from src/testing/pipeline_test_{msc,membench}/test_src/rema
unchanged; only adds a thread pool, an item limit (for small runs) and a lock around the
shared embedding cache (its OrderedDict is not thread-safe).

  python ood_driver.py --bench msc --phase add    --store DIR --mem_url URL --mem_model NAME
  python ood_driver.py --bench msc --phase search --store DIR --answer_url URL --answer_model NAME --out FILE

REMA_INSERT_ONLY (bypass / filter / 0) is read by the pipeline's add.py, as in training.
"""

import argparse
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

REPO = os.environ.get("REMA_SRC") or os.path.join(os.environ["CODE_ROOT"], "src")
PIPELINES = {
    "msc": (f"{REPO}/testing/pipeline_test_msc",
            "dataset/msc_self_instruct_step_4_with_gpt_clean_qa_v2.json"),
    "membench": (f"{REPO}/testing/pipeline_test_membench", "dataset/all_sampled20.json"),
}


def patch_embedding_cache():
    from verl.rema_trainer.memory.memory_core.embedding_cache import EmbeddingCache
    lock = threading.Lock()
    for name in ("get", "set"):
        orig = getattr(EmbeddingCache, name)

        def locked(self, *a, _orig=orig, **kw):
            with lock:
                return _orig(self, *a, **kw)
        setattr(EmbeddingCache, name, locked)


def select_items(bench, data, limit):
    """MSC: list of (idx, item). MemBench: list of (category, item); limit applies per category."""
    if bench == "msc":
        items = list(enumerate(data))
        return items[:limit] if limit else items
    out = []
    for category, items in data.items():
        out.extend((category, it) for it in (items[:limit] if limit else items))
    return out



def lenient_json(text):
    """Recover the two reply defects seen in full runs (REMA_LENIENT_JSON=1), applied to every model alike:
    (1) JSON wrapped in a code fence and followed by prose; (2) '{"speaker_26_B", ...' / '{"speaker_7_A": "<fact>"}',
    where the "speaker" key was dropped. Returns {} if the reply still does not parse."""
    import re
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    t = m.group(1) if m else text
    start = t.find("{")
    if start < 0:
        return {}
    depth, in_str, esc, end = 0, False, False, None
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            esc = (c == "\\" and not esc)
            if c == '"' and not esc:
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    t = t[start:end] if end else t[start:]
    fix = lambda name: name[0].upper() + name[1:]
    t = re.sub(r'\{\s*"([Ss]peaker_[^"]*)"\s*,', lambda m: '{"speaker": "%s",' % fix(m.group(1)), t)
    t = re.sub(r'\{\s*"([Ss]peaker_[^"]*)"\s*:\s*"', lambda m: '{"speaker": "%s", "fact": "' % fix(m.group(1)), t)
    t = re.sub(r",\s*([}\]])", r"\1", t)
    try:
        out = json.loads(t)
    except json.JSONDecodeError:
        return {}
    return out if isinstance(out, dict) else {}


def run_add(bench, data, args):
    import test_src.rema.add as add_mod
    from test_src.rema.add import MemoryADD

    # The pipeline drops unparseable model replies silently; count them so a broken server shows up.
    stats = {"replies": 0, "unparseable": 0, "repaired": 0}
    lenient = os.environ.get("REMA_LENIENT_JSON", "0") == "1"
    stats_lock = threading.Lock()
    orig_parse = add_mod._parse_json_safe

    def counting_parse(text):
        out = orig_parse(text)
        repaired = False
        if text and not out and lenient:
            out = lenient_json(text)
            repaired = bool(out)
        with stats_lock:
            stats["repaired"] += repaired
            stats["replies"] += 1
            if text and not out:
                stats["unparseable"] += 1
                if stats["unparseable"] <= 3:
                    print(f"[driver] unparseable reply (len {len(text)}): {text[:300]!r} ... {text[-200:]!r}",
                          flush=True)
        return out
    add_mod._parse_json_safe = counting_parse
    adder = MemoryADD(
        data_path=None,
        memory_store_dir=args.store,
        memExtractor_url=args.mem_url, memExtractor_model=args.mem_model,
        memAgent_url=args.mem_url, memAgent_model=args.mem_model,
        embedding_cache_dir=args.emb_cache,
    )
    os.makedirs(args.store, exist_ok=True)
    items = select_items(bench, data, args.limit)
    if bench == "msc":
        call = lambda key, item: adder.process_conversation(item, key)
    else:
        call = lambda key, item: adder.process_item(item, key)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(call, k, it) for k, it in items]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"{bench} add"):
            try:
                f.result()
            except Exception as exc:
                failures += 1
                print(f"[driver] add failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"[driver] add done: {len(items)} items, {failures} failures, "
          f"{stats['unparseable']}/{stats['replies']} unparseable replies, {stats['repaired']} repaired "
          f"(REMA_LENIENT_JSON={int(lenient)})", flush=True)
    if failures:
        sys.exit(1)


def run_search(bench, data, args):
    from test_src.rema.search import MemorySearch, _load_memory
    searcher = MemorySearch(
        output_path=args.out, memory_store_dir=args.store,
        answerBot_url=args.answer_url, answerBot_model=args.answer_model,
        top_k=args.top_k, embedding_cache_dir=args.emb_cache,
    )
    items = select_items(bench, data, args.limit)

    def one(key, item):
        if bench == "msc":
            sample_id, qa = f"msc_item_{key}", item.get("qa", {})
            choices = None
        else:
            sample_id = f"membench_{key}_{item.get('tid', 'unknown')}"
            qa = item.get("QA", {})
            if isinstance(qa, str):
                import ast
                qa = ast.literal_eval(qa)
            choices = qa.get("choices", {})
        mem = _load_memory(args.store, sample_id, args.emb_cache)
        if choices is None:
            pred, used, st, rt = searcher.answer_question(mem, qa.get("question", ""))
        else:
            pred, used, st, rt = searcher.answer_question(mem, qa.get("question", ""), choices)
        res = {
            "sample_id": sample_id,
            "category": "msc" if bench == "msc" else key,
            "question": qa.get("question", ""),
            "answer": str(qa.get("answer", "")),
            "response": pred,
            "memories_used": used,
            "num_memories": len(used),
            "num_memories_in_store": len(mem.memories),
            "search_time": st,
            "response_time": rt,
        }
        if bench == "membench":
            res.update(tid=item.get("tid"), ground_truth=qa.get("ground_truth", ""), choices=choices)
        return key, res

    results = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, k, it) for k, it in items]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"{bench} search"):
            key, res = f.result()
            results[str(key)].append(res)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    empty = sum(1 for v in results.values() for r in v if not r["response"])
    print(f"[driver] search done: {sum(map(len, results.values()))} answers "
          f"({empty} empty) -> {args.out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", choices=list(PIPELINES), required=True)
    p.add_argument("--phase", choices=["add", "search"], required=True)
    p.add_argument("--store", required=True, help="memory_store_dir for this run")
    p.add_argument("--emb_cache", default=None)
    p.add_argument("--mem_url"); p.add_argument("--mem_model")
    p.add_argument("--answer_url"); p.add_argument("--answer_model")
    p.add_argument("--out", help="search output json")
    p.add_argument("--top_k", type=int, default=30)
    p.add_argument("--limit", type=int, default=0,
                   help="0 = all; MSC: first N items, MemBench: first N items per category")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    pipe_dir, data_rel = PIPELINES[args.bench]
    sys.path.insert(0, pipe_dir)
    os.chdir(pipe_dir)  # prompts and relative paths in the pipeline assume this cwd
    patch_embedding_cache()
    with open(data_rel) as fh:
        data = json.load(fh)
    print(f"[driver] bench={args.bench} phase={args.phase} store={args.store} limit={args.limit} "
          f"REMA_INSERT_ONLY={os.environ.get('REMA_INSERT_ONLY', '')!r}", flush=True)
    (run_add if args.phase == "add" else run_search)(args.bench, data, args)


if __name__ == "__main__":
    main()

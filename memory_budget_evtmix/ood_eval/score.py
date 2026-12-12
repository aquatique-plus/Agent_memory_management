"""Score an OOD search output (from ood_driver.py): F1 / B1 / J per category, plus memory size.

F1 and B1 come from src/scripts/rescore_ood_locomo_style.py (LoCoMo-style, as in the paper's OOD
table). J uses the pipeline's own judge prompt (ACCURACY_PROMPT_STRICT in metrics/llm_judge.py) with
gpt-4o-mini at temperature 0. Judgments are cached in <out>.judge_cache.json so re-scoring is free.

  python score.py --results R.json --store MEMORY_DIR --out scored.json [--no_judge]
"""

import argparse
import ast
import glob
import importlib.util
import json
import os
import random
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

REPO = os.environ.get("REMA_SRC") or os.path.join(os.environ["CODE_ROOT"], "src")

spec = importlib.util.spec_from_file_location("rescore", f"{REPO}/scripts/rescore_ood_locomo_style.py")
rescore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rescore)


def load_judge_prompt():
    src = open(f"{REPO}/testing/pipeline_test_msc/metrics/llm_judge.py").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "ACCURACY_PROMPT_STRICT":
            return node.value.value
    raise RuntimeError("ACCURACY_PROMPT_STRICT not found")


def judge_all(items, cache_path, workers):
    from openai import OpenAI
    client = OpenAI(max_retries=8)
    prompt = load_judge_prompt()
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    lock = threading.Lock()

    def one(it):
        key = json.dumps([it["question"], it["answer"], it["response"]])
        if key in cache:
            return cache[key]
        resp = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0.0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt.format(
                question=it["question"], gold_answer=it["answer"], generated_answer=it["response"])}],
        )
        try:
            label = json.loads(resp.choices[0].message.content).get("label", "")
        except json.JSONDecodeError:
            label = ""
        score = 1 if str(label).strip().upper() == "CORRECT" else 0
        with lock:
            cache[key] = score
        return score

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = list(pool.map(one, items))
    with open(cache_path, "w") as fh:
        json.dump(cache, fh)
    return scores


def memory_stats(store):
    sys.path.insert(0, f"{REPO}/src/verl")
    from verl.rema_trainer.memory.memory_core.memory import Memory
    tok = n = files = 0
    for p in glob.glob(f"{store}/*.pkl"):
        m = Memory(embedding_method="openai")
        m.load(os.path.basename(p)[:-4], directory=store, format="pickle")
        tok += m.total_tokens
        n += len(m.memories)
        files += 1
    return {"items": files, "entries": n, "tokens": tok,
            "entries_per_item": n / max(files, 1), "tokens_per_item": tok / max(files, 1)}


def ci95(xs, reps=2000, seed=0):
    if not xs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_judge", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    data = json.load(open(args.results))
    items = [it for v in data.values() for it in v]
    for it in items:
        # MemBench: the answer agent often replies with the option letter ("B", "(B)", "B.")
        # instead of the option text; map it to the text so F1/J compare like with like.
        it["response_raw"] = it["response"]
        letter = re.fullmatch(r"\(?([A-D])\)?[.:]?", (it["response"] or "").strip())
        if letter and isinstance(it.get("choices"), dict) and letter.group(1) in it["choices"]:
            it["response"] = str(it["choices"][letter.group(1)])
            it["letter_mapped"] = True
        if isinstance(it.get("choices"), dict) and it["choices"]:
            # MemBench distractors differ from the gold option by one token, so F1 gives partial
            # credit to wrong options; exact option match is the real multiple-choice accuracy.
            it["acc"] = int(rescore.normalize_text(it["response"]) == rescore.normalize_text(it["answer"]))
        it["f1"] = rescore.f1_locomo(it["response"], it["answer"])
        it["b1"] = rescore.bleu1_locomo(it["response"], it["answer"])
    if not args.no_judge:
        for it, j in zip(items, judge_all(items, args.out + ".judge_cache.json", args.workers)):
            it["j"] = j

    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    groups = dict(sorted(by_cat.items()))
    if len(groups) > 1:
        groups["OVERALL"] = items

    summary = {}
    for cat, its in groups.items():
        row = {"n": len(its), "empty_responses": sum(not it["response"] for it in its),
               "letter_mapped": sum(bool(it.get("letter_mapped")) for it in its)}
        for m in ("acc", "f1", "b1", "j"):
            if m in its[0]:
                xs = [it[m] for it in its]
                row[m] = sum(xs) / len(xs)
                row[m + "_ci95"] = ci95(xs)
        summary[cat] = row
    summary["memory"] = memory_stats(args.store)

    json.dump({"summary": summary, "items": items}, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

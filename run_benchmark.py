"""Standalone reproducible runner for the 4-way multilingual concept deduplication benchmark.

Uses only the Python 3 standard library. Supports dry-run validation, per-batch JSON
checkpoint caching, retry with backoff, a hard spend guard, and OpenRouter REST calls.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

MODELS = {
    "embeddings": "google/gemini-embedding-2",
    "decision": "google/gemini-decision-2",
    "flash-lite": "google/gemini-3.1-flash-lite",
}

BATCH_SIZES = {
    "embeddings": 100,
    "decision": 50,
    "flash-lite": 20,
}

EMBEDDING_DIMENSIONS = 1536
EMBEDDING_GATE = 0.68
DECISION_CUTOFF = 0.90

# Unit cost estimates derived from the published 2,300-pair benchmark run.
ESTIMATED_UNIT_COSTS_USD = {
    "embedding_per_text": 0.0137546 / 4600,
    "decision_per_pair": 0.060008 / 2300,
    "flash_lite_per_pair": 0.16128825 / 2300,
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRIES = 4
INITIAL_BACKOFF_SECONDS = 1.5
REQUEST_TIMEOUT_SECONDS = 120


class BenchmarkError(Exception):
    """Raised when inputs, configuration, budget, or API responses are invalid."""


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pairs(path):
    if not path.is_file():
        raise BenchmarkError(f"Pairs file not found: {path}")
    pairs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        raise BenchmarkError("Pairs file must contain a non-empty JSON array.")

    required_fields = (
        "pairId",
        "language",
        "category",
        "subtype",
        "mode",
        "expected",
        "conceptA",
        "conceptB",
    )
    seen_ids = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise BenchmarkError(f"Pair at index {index} must be an object.")
        for field in required_fields:
            if field not in pair:
                raise BenchmarkError(f"Pair at index {index} is missing '{field}'.")
        pair_id = pair["pairId"]
        if pair_id in seen_ids:
            raise BenchmarkError(f"Duplicate pairId detected: {pair_id}")
        seen_ids.add(pair_id)
        if pair["expected"] not in ("merge", "distinct"):
            raise BenchmarkError(f"{pair_id}: expected must be 'merge' or 'distinct'.")
        for side in ("conceptA", "conceptB"):
            concept = pair[side]
            if not isinstance(concept, dict) or not concept.get("semanticDescription"):
                raise BenchmarkError(f"{pair_id}.{side} must include 'semanticDescription'.")
    return pairs


def load_prompt_template(path):
    if not path.is_file():
        raise BenchmarkError(f"Prompt template not found: {path}")
    prompt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(prompt, dict):
        raise BenchmarkError("Prompt template must be a JSON object.")

    for key in ("question", "criteria", "state"):
        if key not in prompt:
            raise BenchmarkError(f"Prompt template missing required key '{key}'.")
    if not isinstance(prompt["question"], str) or not prompt["question"].strip():
        raise BenchmarkError("Prompt 'question' must be a non-empty string.")

    criteria = prompt["criteria"]
    if not isinstance(criteria, dict):
        raise BenchmarkError("Prompt 'criteria' must be an object.")
    for label in ("true", "false"):
        if not isinstance(criteria.get(label), str) or not criteria[label].strip():
            raise BenchmarkError(f"Prompt 'criteria.{label}' must be a non-empty string.")

    state = prompt["state"]
    if not isinstance(state, dict):
        raise BenchmarkError("Prompt 'state' must be an object.")
    if not isinstance(state.get("task"), str) or not state["task"].strip():
        raise BenchmarkError("Prompt 'state.task' must be a non-empty string.")
    if not isinstance(state.get("principles"), list) or not state["principles"]:
        raise BenchmarkError("Prompt 'state.principles' must be a non-empty list.")
    if not isinstance(state.get("examples"), list):
        raise BenchmarkError("Prompt 'state.examples' must be a list.")
    return prompt


def collect_unique_texts(pairs):
    unique = []
    seen = set()
    for pair in pairs:
        for side in ("conceptA", "conceptB"):
            text = pair[side]["semanticDescription"]
            if text not in seen:
                seen.add(text)
                unique.append(text)
    return unique


def chunk_list(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def estimate_plan(pairs, stage):
    unique_texts = collect_unique_texts(pairs)
    num_pairs = len(pairs)
    plan = {}

    if stage in ("all", "embeddings"):
        emb_batches = math.ceil(len(unique_texts) / BATCH_SIZES["embeddings"])
        emb_cost = len(unique_texts) * ESTIMATED_UNIT_COSTS_USD["embedding_per_text"]
        plan["embeddings"] = {
            "model": MODELS["embeddings"],
            "items": len(unique_texts),
            "batchSize": BATCH_SIZES["embeddings"],
            "batches": emb_batches,
            "estimatedCostUsd": emb_cost,
        }

    if stage in ("all", "decision"):
        dec_batches = math.ceil(num_pairs / BATCH_SIZES["decision"])
        dec_cost = num_pairs * ESTIMATED_UNIT_COSTS_USD["decision_per_pair"]
        plan["decision"] = {
            "model": MODELS["decision"],
            "items": num_pairs,
            "batchSize": BATCH_SIZES["decision"],
            "batches": dec_batches,
            "estimatedCostUsd": dec_cost,
        }

    if stage in ("all", "flash-lite"):
        fl_batches = math.ceil(num_pairs / BATCH_SIZES["flash-lite"])
        fl_cost = num_pairs * ESTIMATED_UNIT_COSTS_USD["flash_lite_per_pair"]
        plan["flash-lite"] = {
            "model": MODELS["flash-lite"],
            "items": num_pairs,
            "batchSize": BATCH_SIZES["flash-lite"],
            "batches": fl_batches,
            "estimatedCostUsd": fl_cost,
        }

    total_batches = sum(item["batches"] for item in plan.values())
    total_cost = sum(item["estimatedCostUsd"] for item in plan.values())
    return plan, total_batches, total_cost


def openrouter_post(endpoint, payload, api_key):
    url = f"{OPENROUTER_BASE_URL}/{endpoint.lstrip('/')}"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                data = json.loads(response.read().decode("utf-8"))
                return data, elapsed_ms
        except urllib.error.HTTPError as err:
            raw_body = err.read().decode("utf-8", errors="replace")
            last_error = BenchmarkError(f"HTTP {err.code} from {endpoint}: {raw_body[:400]}")
            if err.code not in RETRYABLE_STATUS_CODES or attempt == MAX_RETRIES:
                raise last_error from err
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_error = BenchmarkError(f"Request error on {endpoint}: {err}")
            if attempt == MAX_RETRIES:
                raise last_error from err

        delay = INITIAL_BACKOFF_SECONDS * (2 ** attempt)
        time.sleep(delay)

    raise last_error or BenchmarkError(f"Request failed on {endpoint}")


def extract_cost(response_data):
    usage = response_data.get("usage")
    if isinstance(usage, dict):
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and math.isfinite(cost):
            return float(cost)
    return 0.0


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_cache(cache_path):
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return None


def save_cache(cache_path, data):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def check_budget(spent_usd, max_cost_usd):
    if spent_usd > max_cost_usd:
        raise BenchmarkError(
            f"Spend guard triggered: ${spent_usd:.6f} exceeded --max-cost ${max_cost_usd:.6f}."
        )


def run_embeddings_stage(pairs, api_key, cache_dir, max_cost_usd, spent_tracker):
    unique_texts = collect_unique_texts(pairs)
    vectors = {}
    latencies = []
    stage_cost = 0.0

    for batch_idx, batch in enumerate(chunk_list(unique_texts, BATCH_SIZES["embeddings"])):
        cache_file = cache_dir / "embeddings" / f"batch-{batch_idx:04d}.json"
        cached = load_cache(cache_file)
        if cached is not None:
            for item in cached["items"]:
                vectors[item["text"]] = item["embedding"]
            latencies.append(cached["elapsedMs"])
            stage_cost += cached["costUsd"]
            continue

        payload = {
            "model": MODELS["embeddings"],
            "input": batch,
            "dimensions": EMBEDDING_DIMENSIONS,
        }
        response, elapsed_ms = openrouter_post("/embeddings", payload, api_key)
        cost = extract_cost(response)
        spent_tracker["usd"] += cost
        stage_cost += cost
        check_budget(spent_tracker["usd"], max_cost_usd)

        data_rows = response.get("data", [])
        if len(data_rows) != len(batch):
            raise BenchmarkError(
                f"Embeddings batch {batch_idx}: expected {len(batch)} vectors, got {len(data_rows)}."
            )
        cached_items = []
        for text, row in zip(batch, sorted(data_rows, key=lambda entry: entry.get("index", 0))):
            embedding = row["embedding"]
            vectors[text] = embedding
            cached_items.append({"text": text, "embedding": embedding})

        save_cache(cache_file, {"items": cached_items, "elapsedMs": elapsed_ms, "costUsd": cost})
        latencies.append(elapsed_ms)

    similarities = {}
    for pair in pairs:
        vec_a = vectors[pair["conceptA"]["semanticDescription"]]
        vec_b = vectors[pair["conceptB"]["semanticDescription"]]
        similarities[pair["pairId"]] = cosine_similarity(vec_a, vec_b)

    return similarities, {"costUsd": stage_cost, "latenciesMs": latencies}


def run_decision_stage(pairs, prompt_template, api_key, cache_dir, max_cost_usd, spent_tracker):
    scores = {}
    latencies = []
    stage_cost = 0.0

    for batch_idx, batch in enumerate(chunk_list(pairs, BATCH_SIZES["decision"])):
        cache_file = cache_dir / "decision" / f"batch-{batch_idx:04d}.json"
        cached = load_cache(cache_file)
        if cached is not None:
            scores.update(cached["scores"])
            latencies.append(cached["elapsedMs"])
            stage_cost += cached["costUsd"]
            continue

        questions = {}
        key_to_pair_id = {}
        for item_idx, pair in enumerate(batch):
            q_key = f"pair_{item_idx}"
            key_to_pair_id[q_key] = pair["pairId"]
            pair_context = json.dumps(
                {"conceptA": pair["conceptA"], "conceptB": pair["conceptB"]},
                ensure_ascii=False,
            )
            questions[q_key] = {
                "type": "noul",
                "instructions": f"{prompt_template['question']}\nPair:\n{pair_context}",
                "criteria": {
                    "yes_when": prompt_template["criteria"]["true"],
                    "no_when": prompt_template["criteria"]["false"],
                },
            }

        payload = {
            "model": MODELS["decision"],
            "state": prompt_template["state"],
            "questions": questions,
        }
        response, elapsed_ms = openrouter_post("/decisions", payload, api_key)
        cost = extract_cost(response)
        spent_tracker["usd"] += cost
        stage_cost += cost
        check_budget(spent_tracker["usd"], max_cost_usd)

        answers = response.get("answers", {})
        batch_scores = {}
        for q_key, pair_id in key_to_pair_id.items():
            answer = answers.get(q_key)
            if not isinstance(answer, dict) or "probability" not in answer:
                raise BenchmarkError(f"Decision batch {batch_idx}: missing probability for {pair_id}.")
            batch_scores[pair_id] = float(answer["probability"])

        scores.update(batch_scores)
        save_cache(cache_file, {"scores": batch_scores, "elapsedMs": elapsed_ms, "costUsd": cost})
        latencies.append(elapsed_ms)

    return scores, {"costUsd": stage_cost, "latenciesMs": latencies}


def build_flash_lite_schema():
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "pair_dedup_batch",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "pairId": {"type": "string"},
                                "decision": {"type": "string", "enum": ["merge", "distinct"]},
                                "confidence": {"type": "number"},
                            },
                            "required": ["pairId", "decision", "confidence"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["results"],
                "additionalProperties": False,
            },
        },
    }


def run_flash_lite_stage(pairs, prompt_template, api_key, cache_dir, max_cost_usd, spent_tracker):
    decisions = {}
    latencies = []
    stage_cost = 0.0
    response_format = build_flash_lite_schema()

    system_prompt = json.dumps(
        {
            "task": prompt_template["state"]["task"],
            "question": prompt_template["question"],
            "criteria": prompt_template["criteria"],
            "principles": prompt_template["state"]["principles"],
        },
        ensure_ascii=False,
    )

    for batch_idx, batch in enumerate(chunk_list(pairs, BATCH_SIZES["flash-lite"])):
        cache_file = cache_dir / "flash-lite" / f"batch-{batch_idx:04d}.json"
        cached = load_cache(cache_file)
        if cached is not None:
            decisions.update(cached["decisions"])
            latencies.append(cached["elapsedMs"])
            stage_cost += cached["costUsd"]
            continue

        batch_items = [
            {
                "pairId": pair["pairId"],
                "conceptA": pair["conceptA"],
                "conceptB": pair["conceptB"],
            }
            for pair in batch
        ]
        payload = {
            "model": MODELS["flash-lite"],
            "temperature": 0,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps({"pairs": batch_items}, ensure_ascii=False)},
            ],
        }
        response, elapsed_ms = openrouter_post("/chat/completions", payload, api_key)
        cost = extract_cost(response)
        spent_tracker["usd"] += cost
        stage_cost += cost
        check_budget(spent_tracker["usd"], max_cost_usd)

        content = response["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        batch_decisions = {}
        for item in parsed.get("results", []):
            batch_decisions[item["pairId"]] = {
                "decision": item["decision"],
                "confidence": float(item["confidence"]),
            }

        expected_ids = {pair["pairId"] for pair in batch}
        if set(batch_decisions) != expected_ids:
            missing = sorted(expected_ids - set(batch_decisions))
            raise BenchmarkError(f"Flash Lite batch {batch_idx}: missing pairIds {missing[:5]}.")

        decisions.update(batch_decisions)
        save_cache(cache_file, {"decisions": batch_decisions, "elapsedMs": elapsed_ms, "costUsd": cost})
        latencies.append(elapsed_ms)

    return decisions, {"costUsd": stage_cost, "latenciesMs": latencies}


def compute_metrics(rows, predictor):
    counts = Counter((row["expected"] == "merge", predictor(row)) for row in rows)
    tp = counts[(True, True)]
    tn = counts[(False, False)]
    fp = counts[(False, True)]
    fn = counts[(True, False)]
    total = tp + tn + fp + fn
    return {
        "count": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def write_outputs(out_dir, pairs, pairs_path, prompt_path, similarities, decision_scores, flash_decisions, stage_stats):
    out_dir.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for pair in pairs:
        pair_id = pair["pairId"]
        cos = similarities.get(pair_id)
        dec_score = decision_scores.get(pair_id)
        fl = flash_decisions.get(pair_id)

        vec_decision = ""
        passed_filter = ""
        if cos is not None:
            passed = cos >= EMBEDDING_GATE
            vec_decision = "merge" if passed else "distinct"
            passed_filter = "true" if passed else "false"

        dec_decision = ""
        if dec_score is not None:
            dec_decision = "merge" if dec_score >= DECISION_CUTOFF else "distinct"

        hybrid_decision = ""
        hybrid_outcome = ""
        if cos is not None and dec_score is not None:
            merged = cos >= EMBEDDING_GATE and dec_score >= DECISION_CUTOFF
            hybrid_decision = "merge" if merged else "distinct"
            hybrid_outcome = "correct" if hybrid_decision == pair["expected"] else "incorrect"

        result_rows.append({
            "pairId": pair_id,
            "language": pair["language"],
            "category": pair["category"],
            "subtype": pair["subtype"],
            "mode": pair["mode"],
            "expected": pair["expected"],
            "cosineSimilarity": "" if cos is None else cos,
            "vectorDecision068": vec_decision,
            "flashLiteDecision": "" if fl is None else fl["decision"],
            "flashLiteConfidence": "" if fl is None else fl["confidence"],
            "decisionScore": "" if dec_score is None else dec_score,
            "decisionDecision090": dec_decision,
            "hybridPassedFilter": passed_filter,
            "hybridDecision": hybrid_decision,
            "hybridOutcome": hybrid_outcome,
        })

    csv_path = out_dir / "results.csv"
    fieldnames = list(result_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)

    methods = {}
    if similarities:
        methods["vector_only_068"] = compute_metrics(
            result_rows, lambda r: r["vectorDecision068"] == "merge"
        )
    if flash_decisions:
        methods["flash_lite_only"] = compute_metrics(
            result_rows, lambda r: r["flashLiteDecision"] == "merge"
        )
    if decision_scores:
        methods["decision_only_090"] = compute_metrics(
            result_rows, lambda r: r["decisionDecision090"] == "merge"
        )
    if similarities and decision_scores:
        methods["linjoy_hybrid_068_090"] = compute_metrics(
            result_rows, lambda r: r["hybridDecision"] == "merge"
        )

    summary = {
        "pairsDigest": sha256_file(pairs_path),
        "promptDigest": sha256_file(prompt_path),
        "models": MODELS,
        "batchSizes": BATCH_SIZES,
        "thresholds": {"recall": EMBEDDING_GATE, "merge": DECISION_CUTOFF},
        "totalPairs": len(pairs),
        "spend": {
            "openRouterCostUsd": sum(info["costUsd"] for info in stage_stats.values()),
            "stages": {
                name: {
                    "batches": len(info["latenciesMs"]),
                    "openRouterCostUsd": info["costUsd"],
                }
                for name, info in stage_stats.items()
            },
        },
        "methods": methods,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the 4-way multilingual concept deduplication benchmark via OpenRouter."
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "dataset" / "pairs.json",
        help="Path to the labeled pairs JSON file.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=ROOT / "prompts" / "example_prompt.json",
        help="Path to the prompt template JSON file.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "embeddings", "decision", "flash-lite"),
        default="all",
        help="Benchmark stage(s) to execute.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "custom",
        help="Directory for checkpoint cache and output artifacts.",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=1.00,
        help="Hard spend cap in USD (aborts if exceeded).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, compute batch counts and cost estimates, and make 0 API calls.",
    )
    return parser.parse_args()


def format_display_path(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def print_dry_run_report(pairs_path, prompt_path, pairs, plan, total_batches, total_cost, max_cost):
    categories = dict(sorted(Counter(pair["category"] for pair in pairs).items()))
    languages = len({pair["language"] for pair in pairs})
    subtypes = len({pair["subtype"] for pair in pairs})
    print("DRY RUN — 0 API calls made")
    print(
        f"Pairs file:    {format_display_path(pairs_path)} "
        f"({len(pairs)} pairs, {languages} languages, {subtypes} subtypes)"
    )
    print(f"Pairs SHA256:  {sha256_file(pairs_path)}")
    print(f"Categories:    {categories}")
    print(f"Prompt file:   {format_display_path(prompt_path)} (schema OK)")
    print(f"Prompt SHA256: {sha256_file(prompt_path)}")
    print("")
    print(f"{'Stage':<12} {'Model':<30} {'Items':>7} {'Batch':>6} {'Batches':>8} {'Est. USD':>10}")
    for name, info in plan.items():
        print(
            f"{name:<12} {info['model']:<30} {info['items']:>7} "
            f"{info['batchSize']:>6} {info['batches']:>8} ${info['estimatedCostUsd']:>9.6f}"
        )
    print(f"\nTotal planned batches: {total_batches}")
    print(f"Total estimated cost:  ${total_cost:.6f} (max-cost cap: ${max_cost:.2f})")
    if total_cost > max_cost:
        raise BenchmarkError(
            f"Estimated cost ${total_cost:.6f} exceeds --max-cost ${max_cost:.2f}."
        )
    print("PASS: Inputs valid, budget check OK, ready to run with OPENROUTER_API_KEY.")


def main():
    args = parse_args()
    try:
        if args.max_cost <= 0:
            raise BenchmarkError("--max-cost must be greater than 0.")

        pairs = load_pairs(args.pairs)
        prompt_template = load_prompt_template(args.prompt_file)
        plan, total_batches, total_cost = estimate_plan(pairs, args.stage)

        if args.dry_run:
            print_dry_run_report(
                args.pairs,
                args.prompt_file,
                pairs,
                plan,
                total_batches,
                total_cost,
                args.max_cost,
            )
            return 0

        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise BenchmarkError(
                "OPENROUTER_API_KEY environment variable is required when not using --dry-run."
            )
        if total_cost > args.max_cost:
            raise BenchmarkError(
                f"Estimated cost ${total_cost:.6f} exceeds --max-cost ${args.max_cost:.2f}."
            )

        cache_dir = args.out_dir / "cache"
        spent_tracker = {"usd": 0.0}
        stage_stats = {}
        similarities = {}
        decision_scores = {}
        flash_decisions = {}

        if args.stage in ("all", "embeddings"):
            similarities, stage_stats["embeddings"] = run_embeddings_stage(
                pairs, api_key, cache_dir, args.max_cost, spent_tracker
            )
        if args.stage in ("all", "decision"):
            decision_scores, stage_stats["decision"] = run_decision_stage(
                pairs, prompt_template, api_key, cache_dir, args.max_cost, spent_tracker
            )
        if args.stage in ("all", "flash-lite"):
            flash_decisions, stage_stats["flash-lite"] = run_flash_lite_stage(
                pairs, prompt_template, api_key, cache_dir, args.max_cost, spent_tracker
            )

        csv_path, summary_path = write_outputs(
            args.out_dir,
            pairs,
            args.pairs,
            args.prompt_file,
            similarities,
            decision_scores,
            flash_decisions,
            stage_stats,
        )
        print(f"Completed stage '{args.stage}'. Spend: ${spent_tracker['usd']:.6f}")
        print(f"Wrote {csv_path} and {summary_path}")
        return 0
    except BenchmarkError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

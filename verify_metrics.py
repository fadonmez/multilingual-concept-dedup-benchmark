"""Verify Linjoy's published metrics using only the saved benchmark artifacts."""

import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMBEDDING_GATE = 0.68
DECISION_CUTOFF = 0.90
EMBEDDING_GRID = (0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.75, 0.80)
DECISION_GRID = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
DECISION_TUNED_THRESHOLDS = (0.80, 0.70)
VECTOR_SWEEP = (*EMBEDDING_GRID, 0.85, 0.90)
EDGE_SWEEP = (0.90, 0.85, 0.80)
CV_FOLDS = 5
CV_SEED = "hybrid-benchmark-2300-cv-v1"


class VerificationError(Exception):
    """A published artifact disagrees with the benchmark data."""


def check(context, actual, expected):
    if actual != expected:
        raise VerificationError(f"{context}: expected {expected!r}, got {actual!r}")


def check_fields(context, actual, expected):
    for field, value in expected.items():
        check(f"{context}.{field}", actual[field], value)


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, strict=True))


def verify_digest(path, **digests):
    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    for source, expected in digests.items():
        check(f"{path} SHA-256 ({source})", digest, expected)


def index_rows(rows, *fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise VerificationError(f"Duplicate row for {fields}: {key}")
        indexed[key] = row
    return indexed


def verify_pair_labels(pairs, results, fields, count):
    labels = index_rows(pairs, "pairId")
    outcomes = index_rows(results, "pairId")
    check("Labeled pair count", len(labels), count)
    check("Result pair IDs", sorted(outcomes), sorted(labels))
    for key, pair in labels.items():
        check_fields(key[0], outcomes[key], {field: pair[field] for field in fields})
        merge_label(pair["expected"])


def merge_label(label):
    if label not in ("merge", "distinct"):
        raise VerificationError(f"Invalid merge label: {label!r}")
    return label == "merge"


def score(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise VerificationError(f"{row['pairId']}.{field}: invalid score {value}")
    return value


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics_from_counts(tp, tn, fp, fn):
    count = tp + tn + fp + fn
    return {
        "count": count,
        "accuracy": ratio(tp + tn, count),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def metrics(rows, predict):
    counts = Counter((row["expected"] == "merge", predict(row)) for row in rows)
    return metrics_from_counts(
        counts[True, True], counts[False, False], counts[False, True], counts[True, False]
    )


def group_rows(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def verify_csv_fields(context, row, expected):
    for field, value in expected.items():
        if value is None:
            check(f"{context}.{field}", row[field], "")
        else:
            check(f"{context}.{field}", type(value)(row[field]), value)


def vector_predictor(threshold):
    return lambda row: row["cosineSimilarity"] >= threshold


def decision_predictor(threshold):
    return lambda row: row["decisionScore"] >= threshold


def hybrid_predictor(embedding_threshold, decision_threshold):
    passes_gate = vector_predictor(embedding_threshold)
    passes_decision = decision_predictor(decision_threshold)
    return lambda row: passes_gate(row) and passes_decision(row)


def flash_prediction(row):
    return merge_label(row["flashLiteDecision"])


def verify_vector_sweep(rows, summary):
    recorded = index_rows(summary["vectorSweep"], "threshold")
    check("Vector sweep thresholds", sorted(recorded), [(t,) for t in VECTOR_SWEEP])
    replay = {threshold: metrics(rows, vector_predictor(threshold)) for threshold in VECTOR_SWEEP}
    for threshold, expected in replay.items():
        check_fields(f"Vector sweep {threshold:.2f}", recorded[threshold,], expected)
    best = max(replay, key=lambda threshold: replay[threshold]["f1"])
    check("Best vector threshold", best, 0.80)
    check("Recorded best vector threshold", summary["thresholds"]["bestVectorF1"], best)
    return best


def verify_grid(rows, summary):
    path = "results/threshold-grid.csv"
    grid_rows = read_csv(path)
    for row in grid_rows:
        for field in ("embeddingThreshold", "decisionThreshold"):
            row[field] = float(row[field])
    csv_grid = index_rows(grid_rows, "embeddingThreshold", "decisionThreshold")
    json_grid = index_rows(summary["thresholdGrid"], "embeddingThreshold", "decisionThreshold")
    thresholds = [(gate, cutoff) for gate in EMBEDDING_GRID for cutoff in DECISION_GRID]
    check(f"{path} thresholds", sorted(csv_grid), thresholds)
    check("Summary grid thresholds", sorted(json_grid), thresholds)

    stages = summary["spend"]["stages"]
    embedding_cost = stages["embeddings"]["openRouterCostUsd"]
    decision_unit_cost = stages["decision"]["openRouterCostUsd"] / len(rows)
    pass_counts = {gate: sum(map(vector_predictor(gate), rows)) for gate in EMBEDDING_GRID}
    replay = {}
    for gate, cutoff in thresholds:
        expected = metrics(rows, hybrid_predictor(gate, cutoff))
        pass_count = pass_counts[gate]
        expected["passRate"] = pass_count / len(rows)
        expected["estimatedHybridCostPer1kUsd"] = (
            1000 * (embedding_cost + decision_unit_cost * pass_count) / len(rows)
        )
        context = f"Threshold grid {gate:.2f}/{cutoff:.2f}"
        check_fields(f"{context} JSON", json_grid[gate, cutoff], expected)
        # The CSV publishes a subset of the summary metrics.
        csv_metrics = {field: expected[field] for field in (
            "accuracy", "precision", "recall", "f1", "fp", "fn",
            "passRate", "estimatedHybridCostPer1kUsd",
        )}
        verify_csv_fields(f"{context} CSV", csv_grid[gate, cutoff], csv_metrics)
        replay[gate, cutoff] = expected

    peak = max(replay, key=lambda key: (
        replay[key]["f1"], -replay[key]["estimatedHybridCostPer1kUsd"]
    ))
    check("Lowest-cost peak F1 thresholds", peak, (0.65, 0.70))
    check_fields("Hybrid gate summary", summary["hybrid"], {
        "passCount": pass_counts[EMBEDDING_GATE],
        "passRate": replay[EMBEDDING_GATE, DECISION_CUTOFF]["passRate"],
        "embeddingRecallMisses": 3,
    })
    return replay


def verify_breakdown(rows, methods, summary, field, path, count):
    groups = group_rows(rows, field)
    check(f"{field} group count", len(groups), count)
    stored_groups = summary["breakdowns"][field]
    check(f"{field} summary groups", sorted(stored_groups), sorted(groups))
    breakdown = index_rows(read_csv(path), field, "method")
    check(f"{path} row keys", sorted(breakdown), sorted(
        (group, method) for group in groups for method in methods
    ))
    for group, subset in groups.items():
        check(f"{field} {group} summary methods", sorted(stored_groups[group]), sorted(methods))
        for method, predict in methods.items():
            context = f"{field} {group}, {method}"
            expected = metrics(subset, predict)
            recorded = stored_groups[group][method]
            check_fields(f"{context} JSON", recorded, expected)
            verify_csv_fields(f"{context} CSV", breakdown[group, method], recorded)


def verify_main_predictions(source_rows, rows):
    passes_gate = vector_predictor(EMBEDDING_GATE)
    decision = decision_predictor(DECISION_CUTOFF)
    hybrid = hybrid_predictor(EMBEDDING_GATE, DECISION_CUTOFF)
    for source, row in zip(source_rows, rows):
        prediction = "merge" if hybrid(row) else "distinct"
        check_fields(row["pairId"], source, {
            "vectorDecision068": "merge" if passes_gate(row) else "distinct",
            "decisionDecision090": "merge" if decision(row) else "distinct",
            "hybridPassedFilter": "true" if passes_gate(row) else "false",
            "hybridDecision": prediction,
            "hybridOutcome": "correct" if prediction == row["expected"] else "incorrect",
        })


def verify_errors(source_rows, pairs):
    errors = index_rows(read_csv("results/errors-hybrid.csv"), "pairId")
    expected = index_rows([row for row in source_rows if row["hybridOutcome"] == "incorrect"], "pairId")
    check("Conservative hybrid error count", len(expected), 119)
    check("Conservative hybrid error IDs", sorted(errors), sorted(expected))
    stages = Counter()
    pair_by_id = index_rows(pairs, "pairId")
    for key, row in expected.items():
        stage = "embedding_filter_miss"
        if row["hybridPassedFilter"] == "true":
            stage = "decision_fn" if row["expected"] == "merge" else "decision_fp"
        pair = pair_by_id[key]
        check_fields(f"Error {key[0]}", errors[key], {
            **row,
            "semanticDescriptionA": pair["conceptA"]["semanticDescription"],
            "semanticDescriptionB": pair["conceptB"]["semanticDescription"],
            "correctionA": pair["conceptA"].get("correction", ""),
            "correctionB": pair["conceptB"].get("correction", ""),
            "failureStage": stage,
        })
        stages[stage] += 1
    check("Conservative hybrid failure stages", stages, {"embedding_filter_miss": 3, "decision_fn": 116})


def verify_main():
    manifest = read_json("dataset/manifest.json")
    summary = read_json("results/summary.json")
    verify_digest("dataset/pairs.json", manifest=manifest["pairsSha256"], summary=summary["pairsDigest"])
    pairs = read_json("dataset/pairs.json")
    source_rows = read_csv("results/results.csv")
    verify_pair_labels(pairs, source_rows, ("expected", "language", "category", "subtype", "mode"), 2300)
    for source, document in (("Manifest", manifest), ("Summary", summary)):
        check(f"{source} pair count", document["totalPairs"], len(pairs))
    check_fields("Summary thresholds", summary["thresholds"], {
        "recall": EMBEDDING_GATE, "merge": DECISION_CUTOFF,
    })
    rows = [{**row, "cosineSimilarity": score(row, "cosineSimilarity"),
             "decisionScore": score(row, "decisionScore")} for row in source_rows]
    verify_main_predictions(source_rows, rows)
    best_vector_threshold = verify_vector_sweep(rows, summary)
    methods = {
        "vector_only_068": vector_predictor(EMBEDDING_GATE),
        "vector_only_best_f1": vector_predictor(best_vector_threshold),
        "flash_lite_only": flash_prediction,
        "decision_only_090": decision_predictor(DECISION_CUTOFF),
        "linjoy_hybrid_068_090": hybrid_predictor(EMBEDDING_GATE, DECISION_CUTOFF),
    }
    check("Summary methods", sorted(summary["methods"]), sorted(methods))
    overall = {name: metrics(rows, predict) for name, predict in methods.items()}
    for name, expected in overall.items():
        check_fields(name, summary["methods"][name], expected)

    grid = verify_grid(rows, summary)
    for name, cutoffs in {
        "linjoy_hybrid_068_080": (0.68, 0.80),
        "linjoy_hybrid_068_070": (0.68, 0.70),
        "linjoy_hybrid_065_070 (peak F1)": (0.65, 0.70),
    }.items():
        overall[name] = grid[cutoffs]
    check_fields("Conservative hybrid grid metrics", grid[EMBEDDING_GATE, DECISION_CUTOFF],
                 overall["linjoy_hybrid_068_090"])
    verify_breakdown(rows, methods, summary, "language", "results/languages.csv", 23)
    verify_breakdown(rows, methods, summary, "subtype", "results/subtypes.csv", 14)
    verify_errors(source_rows, pairs)

    negatives = [row["decisionScore"] for row in rows if row["expected"] == "distinct"]
    check("Negative pair count", len(negatives), 1380)
    check("Maximum negative score (4 decimal places)", f"{max(negatives):.4f}", "0.5331")
    check("Negative scores below 0.10", sum(value < 0.10 for value in negatives), 1375)

    decision_tuned = {
        f"decision_only_{int(round(threshold * 100)):03d}": metrics(rows, decision_predictor(threshold))
        for threshold in DECISION_TUNED_THRESHOLDS
    }
    return summary["promptDigest"], overall, decision_tuned, rows


def build_stratified_folds(rows, num_folds=CV_FOLDS, seed=CV_SEED):
    strata = defaultdict(list)
    for row in rows:
        strata[(row["language"], row["subtype"])].append(row)

    rng = random.Random(seed)
    folds = [[] for _ in range(num_folds)]
    cursor = 0
    # Order by (subtype, language) so global round-robin balances every subtype and language per fold.
    for key in sorted(strata, key=lambda item: (item[1], item[0])):
        bucket = sorted(strata[key], key=lambda item: item["pairId"])
        rng.shuffle(bucket)
        for row in bucket:
            folds[cursor % num_folds].append(row)
            cursor += 1

    expected_size = len(rows) // num_folds
    all_languages = {row["language"] for row in rows}
    all_subtypes = {row["subtype"] for row in rows}
    seen_ids = set()
    for index, fold in enumerate(folds):
        check(f"CV fold {index} size", len(fold), expected_size)
        check(f"CV fold {index} languages", len({row["language"] for row in fold}), len(all_languages))
        check(f"CV fold {index} subtypes", len({row["subtype"] for row in fold}), len(all_subtypes))
        for row in fold:
            if row["pairId"] in seen_ids:
                raise VerificationError(f"Duplicate pairId in CV folds: {row['pairId']}")
            seen_ids.add(row["pairId"])
    check("CV total unique pairs", len(seen_ids), len(rows))
    return folds


def select_cv_thresholds(train_rows, embedding_candidates):
    best_thresholds = None
    best_rank = None
    for emb_th in embedding_candidates:
        for dec_th in DECISION_GRID:
            score_metrics = metrics(train_rows, hybrid_predictor(emb_th, dec_th))
            if score_metrics["fp"] != 0:
                continue
            # Maximize F1, then minimize projected hybrid cost (higher emb_th, then higher dec_th).
            rank = (score_metrics["f1"], emb_th, dec_th)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_thresholds = (emb_th, dec_th)
    if best_thresholds is None:
        raise VerificationError("No zero-FP threshold found during cross-validation")
    return best_thresholds


def evaluate_stratified_cv(folds, embedding_candidates):
    fold_results = []
    totals = Counter()
    for fold_idx in range(len(folds)):
        train_rows = [row for idx, fold in enumerate(folds) if idx != fold_idx for row in fold]
        test_rows = folds[fold_idx]
        emb_th, dec_th = select_cv_thresholds(train_rows, embedding_candidates)
        test_metrics = metrics(test_rows, hybrid_predictor(emb_th, dec_th))
        fold_results.append({
            "fold": fold_idx,
            "emb": emb_th,
            "dec": dec_th,
            **test_metrics,
        })
        for field in ("tp", "tn", "fp", "fn"):
            totals[field] += test_metrics[field]

    summary_stats = {}
    for field in ("accuracy", "precision", "recall", "f1"):
        values = [entry[field] for entry in fold_results]
        summary_stats[field] = (statistics.mean(values), statistics.stdev(values))

    check("CV out-of-fold total predictions", sum(totals.values()), sum(len(fold) for fold in folds))
    return fold_results, summary_stats, totals


def print_cv_report(title, fold_results, summary_stats, totals):
    print(f"\n{title}")
    print(f"{'Fold':<6} {'Selected':>12} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FP':>4} {'FN':>4}")
    for entry in fold_results:
        selected = f"{entry['emb']:.2f}/{entry['dec']:.2f}"
        print(
            f"{entry['fold']:<6} {selected:>12} "
            f"{entry['accuracy']:9.2%} {entry['precision']:10.2%} "
            f"{entry['recall']:8.2%} {entry['f1']:8.2%} "
            f"{entry['fp']:4} {entry['fn']:4}"
        )
    acc_m, acc_s = summary_stats["accuracy"]
    prec_m, prec_s = summary_stats["precision"]
    rec_m, rec_s = summary_stats["recall"]
    f1_m, f1_s = summary_stats["f1"]
    print(
        f"Mean ± Std (5 folds): "
        f"Acc {acc_m:.2%} ± {acc_s:.2%}, "
        f"Prec {prec_m:.2%} ± {prec_s:.2%}, "
        f"Rec {rec_m:.2%} ± {rec_s:.2%}, "
        f"F1 {f1_m:.2%} ± {f1_s:.2%}"
    )
    print(f"Total OOF (2,300 pairs): TP={totals['tp']}, TN={totals['tn']}, FP={totals['fp']}, FN={totals['fn']}")


def edge_metrics(quality):
    quality = dict(quality)
    count = quality.pop("count")
    return {"total": count, "evaluated": count, **quality}


def verify_edge_version(rows, recorded, version, context):
    scores = {row["pairId"]: score(row, f"{version}Score") for row in rows}
    sweep = index_rows(recorded["thresholdSweep"], "threshold")
    check(f"{context} sweep thresholds", sorted(sweep), sorted((t,) for t in EDGE_SWEEP))
    for threshold in EDGE_SWEEP:
        predict = lambda row: scores[row["pairId"]] >= threshold
        expected = metrics(rows, predict)
        check_fields(f"{context} at {threshold:.2f}", sweep[threshold,], edge_metrics(expected))
        if threshold == DECISION_CUTOFF:
            check_fields(f"{context} overall", recorded["overall"], edge_metrics(expected))
            groups = group_rows(rows, "edgeCaseType")
            check(f"{context} types", sorted(recorded["byEdgeCaseType"]), sorted(groups))
            for group, subset in groups.items():
                check_fields(f"{context} {group}", recorded["byEdgeCaseType"][group],
                             edge_metrics(metrics(subset, predict)))
            for row in rows:
                label = "merge" if predict(row) else "distinct"
                check(f"{context} {row['pairId']} decision", row[f"{version}Decision"], label)


def verify_archived_v3(archive, current, rows):
    check_fields("Archived run configuration", archive, {
        field: current[field] for field in ("model", "batchSize", "threshold", "pairOrder", "shuffleSeed")
    })
    check("Archived V1 prompt digest", archive["promptDigests"]["v1"], current["promptDigests"]["v1"])
    check("Archived V1 metrics", archive["versions"]["v1"], current["versions"]["v1"])
    archived = archive["versions"]["v3"]
    # The archive retains aggregate counts for V3. Verify the rates and published ablation values.
    check("Archived V3 thresholds", [row["threshold"] for row in archived["thresholdSweep"]], list(EDGE_SWEEP))
    for row, tp in zip(archived["thresholdSweep"], (48, 55, 58)):
        check_fields(f"Archived V3 at {row['threshold']:.2f}", row,
                     edge_metrics(metrics_from_counts(tp, 60, 0, 60 - tp)))
    check_fields("Archived V3 overall", archived["overall"],
                 edge_metrics(metrics_from_counts(48, 60, 0, 12)))

    groups = group_rows(rows, "edgeCaseType")
    recorded = archived["byEdgeCaseType"]
    check("Archived V3 edge-case types", sorted(recorded), sorted(groups))
    totals = Counter()
    for group, subset in groups.items():
        report = recorded[group]
        positive_count = sum(row["expected"] == "merge" for row in subset)
        check(f"Archived V3 {group} positive labels", report["tp"] + report["fn"], positive_count)
        check(f"Archived V3 {group} negative labels", report["tn"] + report["fp"], len(subset) - positive_count)
        counts = {field: report[field] for field in ("tp", "tn", "fp", "fn")}
        check_fields(f"Archived V3 {group}", report, edge_metrics(metrics_from_counts(**counts)))
        totals.update(counts)
    check_fields("Archived V3 subtype totals", archived["overall"], totals)
    check("Archived V3 compound edit matches", recorded["compound_edit_same"]["tp"], 9)
    check("Archived V3 total tokens", archived["totalTokens"], 30027)


def verify_edge_cases(prompt_digest):
    base = "step1-edge-cases"
    current = read_json(f"{base}/summary.json")
    archive = read_json(f"{base}/archive-v3/summary.json")
    verify_digest(f"{base}/pairs.json", current=current["pairsDigest"], archive=archive["pairsDigest"])
    check("V3.1 prompt digest", current["promptDigests"]["v3"], prompt_digest)
    check("Edge-case primary threshold", current["threshold"], DECISION_CUTOFF)
    rows = read_csv(f"{base}/comparison.csv")
    pairs = read_json(f"{base}/pairs.json")
    verify_pair_labels(pairs, rows, ("expected", "language", "edgeCaseType"), 120)
    check("Edge-case pair order", [row["pairId"] for row in rows], current["pairOrder"])
    for version, label in (("v1", "V1"), ("v3", "V3.1")):
        verify_edge_version(rows, current["versions"][version], version, label)
    verify_archived_v3(archive, current, rows)
    return {
        "Edge cases V1 @ 0.90": current["versions"]["v1"]["overall"],
        "Edge cases V3 @ 0.90 (archive)": archive["versions"]["v3"]["overall"],
        "Edge cases V3.1 @ 0.90": current["versions"]["v3"]["overall"],
    }


def main():
    try:
        prompt_digest, results, decision_tuned, main_rows = verify_main()
        results.update(verify_edge_cases(prompt_digest))
        folds = build_stratified_folds(main_rows)
        cv_grid = evaluate_stratified_cv(folds, EMBEDDING_GRID)
        cv_fixed = evaluate_stratified_cv(folds, (EMBEDDING_GATE,))
    except (VerificationError, OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1

    print(f"{'Method':36} {'Accuracy':>9} {'F1':>8} {'FP':>4} {'FN':>4}")
    for label, row in results.items():
        print(f"{label:36} {row['accuracy']:9.2%} {row['f1']:8.2%} {row['fp']:4} {row['fn']:4}")

    print("\nDecision-Only Tuned Baselines (from results/results.csv)")
    print(f"{'Method':24} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FP':>4} {'FN':>4}")
    for label, row in decision_tuned.items():
        print(
            f"{label:24} {row['accuracy']:9.2%} {row['precision']:10.2%} "
            f"{row['recall']:8.2%} {row['f1']:8.2%} {row['fp']:4} {row['fn']:4}"
        )

    print_cv_report(
        "Stratified 5-Fold CV — 48-Point Grid (emb 0.50..0.80 x dec 0.70..0.95, zero-FP max-F1)",
        *cv_grid,
    )
    print_cv_report(
        "Stratified 5-Fold CV — Fixed emb=0.68 (dec 0.70..0.95, zero-FP max-F1)",
        *cv_fixed,
    )

    print("\nPASS: 2 dataset hashes, 2,300 benchmark pairs, 48 grid rows, 23 languages, 14 subtypes")
    print("PASS: 119 hybrid errors (3 embedding_filter_miss, 116 decision_fn)")
    print("PASS: negative Decision max 0.5331, 1,375/1,380 below 0.10")
    print("PASS: 120 edge cases, V1 and V3.1 sweeps at 0.90/0.85/0.80, archived V3 summary")
    print("PASS: Decision-Only tuned baselines (0.80, 0.70) and stratified 5-fold CV (2 experiments)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

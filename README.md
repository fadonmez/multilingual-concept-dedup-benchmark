# Linjoy hybrid benchmark for multilingual concept deduplication

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Languages: 23](https://img.shields.io/badge/Languages-23-0f766e.svg)
![Pairs: 2,300](https://img.shields.io/badge/Pairs-2%2C300-1e3a5f.svg)
![Hybrid False Merges: 0](https://img.shields.io/badge/Hybrid%20False%20Merges-0-0f766e.svg)
![Verification: Python 3 stdlib](https://img.shields.io/badge/Verification-Python%203%20stdlib-4f46e5.svg)

> **TL;DR — Key Findings**
> - **Zero false merges across 23 languages:** Both the conservative hybrid (`0.68 / 0.90`) and tuned hybrid (`0.68 / 0.70`) recorded **0 FP** across all 1,380 labeled negatives (max negative Decision score: `0.5331`), vs. **58 FP** for Flash Lite and **865 FP** for Vector@0.68.
> - **Hard-negative resilience:** On `compound_edit_split` (shared sentence edit, distinct teaching points), Flash Lite dropped to **72.46%** (38 false merges); Decision and Hybrid held **100.00%**.
> - **Scalability beats exhaustive scoring:** Decision-Only matches Hybrid's accuracy ceiling on pre-selected pairs, but Hybrid's indexed vector gate shrinks `O(N)` exhaustive comparisons to `O(K)` candidates — **>99% projected cost reduction** at 500–2,000 stored concepts.
> - **CV-validated stability:** Stratified 5-fold cross-validation confirms consistent out-of-fold performance (**97.72% ± 0.37% F1**, **0 FP** on the 48-point grid; **97.55% ± 0.24% F1**, **0 FP** at fixed `emb = 0.68`).

## Executive Summary

Linjoy deduplicates pedagogical concepts across 23 languages so equivalent teaching points share a learner-progress record. A false merge combines distinct concepts and can corrupt progress tracking. A false negative leaves equivalent concepts separate. This benchmark evaluates both outcomes and emphasizes false merges.

The four architectures were evaluated on 2,300 independent pairs. Vector similarity alone retained most equivalent pairs at the retrieval threshold but made 865 false merges. Flash Lite had high recall and made 58 false merges. Decision alone and the conservative hybrid each recorded 0 false merges, with lower recall. Replaying the hybrid at 0.68/0.70 raised F1 to 97.55% with 0 false merges. The main benchmark cost **$0.235 across 207 OpenRouter requests**. The original run recorded 0 request failures and 0 Decision refusals. [Run summary](results/summary.json) · [Threshold grid](results/threshold-grid.csv)

## System Architecture

```mermaid
flowchart LR
    A["New Concept<br/>(semantic description + optional edit)"] --> B["Embedding<br/>google/gemini-embedding-2<br/>(1536d)"]
    B --> C{"Vector Retrieval Gate<br/>cosine ≥ 0.68<br/>(99.67% recall)"}
    C -- "Below gate" --> D["Keep Distinct<br/>(filtered at O(K) stage)"]
    C -- "Candidate survives" --> E{"Specialized Decision Model<br/>google/gemini-decision-2<br/>(score ≥ 0.90, 0 FP)"}
    E -- "≥ 0.90" --> F["Merge Concepts<br/>(shared progress record)"]
    E -- "< 0.90" --> D
```

## Evaluation Dataset (2,300 Independent Multilingual Pairs)

The locked synthetic corpus contains 23 languages × 100 pairs. The descriptions are unique across all 4,600/4,600 description slots. There are 2,346 unique corrections across 2,484 edit slots. In each of the 138 `compound_edit_split` pairs, both sides intentionally share the source correction while identifying different teaching points. The overlap audit found zero matches with prior development, pilot, and edge-case corpora across descriptions, corrections, complete pairs, and sentence edits. [Dataset manifest](dataset/manifest.json)

A language model authored the synthetic pairs. Before locking the dataset, an automated cross-side audit checked description-to-correction alignment in 1,150 pairs (2,300 descriptions), corrected 102 description mismatches across 99 pairs, and recorded 0 remaining cross-side mismatches. Human linguist review is pending. The digest below identifies the locked pair file. [Dataset pairs](dataset/pairs.json) · [Dataset manifest](dataset/manifest.json)

```text
SHA-256 53b4e4c281e62a40f8756d9c1479af34b171a45d82af10d8c760549fdcecc4e9
```

| Dimension | Label | Pairs | Share |
| --- | --- | ---: | ---: |
| Category | `same` | 920 | 40% |
| Category | `near` | 920 | 40% |
| Category | `far` | 460 | 20% |
| Mode | `with_edits` | 1,150 | 50% |
| Mode | `description_only` | 966 | 42% |
| Mode | `one_sided_edit` | 184 | 8% |

The `same` label means the two concepts are equivalent for teaching and should merge. The `near` and `far` labels both require distinct decisions. Near pairs share language, form, or context that can make the distinction difficult. With-edits pairs provide a correction on both sides, one-sided pairs provide one correction, and description-only pairs provide no corrections. The subtype table gives all 14 counts. [Subtype breakdown](#hard-negative--failure-analysis)

## Four-Way Architecture Comparison

![Architecture Comparison](assets/architecture-comparison.svg)

- **Vector similarity only** embeds each distinct description with `google/gemini-embedding-2` and applies a cosine cutoff. The 0.80 cutoff maximized F1 among the evaluated vector thresholds.
- **Generative LLM only** passes both concepts and any supplied corrections to `google/gemini-3.1-flash-lite` and requests structured JSON decisions in batches of 20 pairs.
- **Decision model only** applies `google/gemini-decision-2` in batches of 50 pairs and merges at or above the configured threshold (`0.90` conservative, or tuned `0.80` / `0.70` for a fair ceiling comparison).
- **Linjoy hybrid** uses cosine similarity to select candidates and applies the Decision threshold to survivors. The benchmark collected Decision scores for every pair so the hybrid and threshold variants could be evaluated offline.

| Method | Accuracy | Precision | Recall | F1 | FP | FN | Median batch (ms) | p95 batch (ms) | Mean ms/pair | Total USD | USD / 1K pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector Similarity Only (0.68) | 62.26% | 51.46% | 99.67% | 67.88% | 865 | 3 | 2,896.2 | 4,026.5 | 59.5 | $0.013755 | $0.005980 |
| Vector Similarity Only (0.80, best swept F1) | 76.65% | 64.65% | 91.85% | 75.89% | 462 | 75 | 2,896.2 | 4,026.5 | 59.5 | $0.013755 | $0.005980 |
| Generative LLM Only (Flash Lite) | 97.39% | 94.06% | 99.78% | 96.84% | 58 | 2 | 1,548.1 | 1,751.4 | 77.9 | $0.161288 | $0.070125 |
| Decision Model Only (0.90) | 94.91% | 100.00% | 87.28% | 93.21% | 0 | 117 | 603.2 | 1,011.7 | 13.0 | $0.060008 | $0.026090 |
| Decision Model Only (tuned 0.80) | 97.30% | 100.00% | 93.26% | 96.51% | 0 | 62 | 603.2 | 1,011.7 | 13.0 | $0.060008 | $0.026090 |
| Decision Model Only (tuned 0.70) | 98.22% | 100.00% | 95.54% | 97.72% | 0 | 41 | 603.2 | 1,011.7 | 13.0 | $0.060008 | $0.026090 |
| Linjoy Hybrid (0.68 → 0.90) | 94.83% | 100.00% | 87.07% | 93.09% | 0 | 119 | 1,501.3 | 3,670.4 | 69.5 | $0.060248 | $0.026195 |
| Linjoy Hybrid (tuned 0.68 → 0.80) | 97.17% | 100.00% | 92.93% | 96.34% | 0 | 65 | 1,501.3 | 3,670.4 | 69.5 | $0.060248 | $0.026195 |
| Linjoy Hybrid (tuned 0.68 → 0.70) | 98.09% | 100.00% | 95.22% | 97.55% | 0 | 44 | 1,501.3 | 3,670.4 | 69.5 | $0.060248 | $0.026195 |

Merge is the positive class. FP counts incorrect merges and FN counts missed merges. Accuracy, precision, recall, and F1 are displayed to two decimal places. Batch latency uses successful-request elapsed times and excludes retry and backoff time. The hybrid combines prorated elapsed times from original stage batches. Mean ms/pair is aggregate applicable batch time divided by evaluated pairs and differs from wall-clock latency for an individual query. The tuned settings share cost and latency estimates with their corresponding base configuration because the embedding gate fixes which pairs reach Decision. [Run summary](results/summary.json) · [Pair-level scores](results/results.csv)

### Retrieval and production scaling

At 0.68, cosine similarity achieved **99.67% recall**, losing 3/920 equivalent pairs and removing 426/460 far pairs (92.6%). Used as a merge rule, it produced 865 false merges at 0.68 and 462 at 0.80. High similarity frequently reflects shared vocabulary, forms, or context, while a merge requires the same pedagogical distinction.

Decision-Only is the accuracy ceiling for the hybrid at every matched threshold (`0.90`, `0.80`, and `0.70`) because it scores every pair without a retrieval gate. At `0.68`, the gate cost the hybrid only 2–3 additional missed merges out of 920 `same` pairs (e.g., `98.22%` → `98.09%` accuracy at `0.70`) with `100.00%` precision throughout. Hybrid's architectural value is therefore **not** beating Decision-Only on pre-selected pairs — it is turning `O(N)` exhaustive comparisons into `O(K)` candidate scoring in an indexed store. Because the benchmark deliberately made 80% of pairs `same` or hard `near`, 77.48% passed the gate, and embedding both sides from scratch offset the Decision-stage savings, making the hybrid 0.4% more expensive on this static pair set and masking the savings of an indexed store. [Run summary](results/summary.json)

#### Production Scaling Projection

This illustrative projection uses observed benchmark API unit costs. It assumes one journal entry yields **5 new concepts** to deduplicate against **500 or 2,000** stored concepts. Exhaustive scoring sends all `5 × N` pairs to the model, so Decision-Only grows from 50 to 200 API requests per entry as the store grows from 500 to 2,000 concepts. That linear growth in requests and cost makes exhaustive scoring impractical for routine deduplication at scale.

Linjoy Hybrid reuses the indexed embeddings and embeds the five new concepts in one request. It sends the `K` pairs that pass the 0.68 gate to Decision in one request in each illustrated case. `K = 15` represents three surviving candidates per new concept on average, and the stress case `K = 50` represents ten.

The projection uses the unrounded rates from the benchmark totals. Embeddings cost $0.01375460 for 4,600 unique texts (about $0.00000299 per concept), Decision cost $0.06000800 for 2,300 pairs (about $0.00002609 per pair at 50 pairs per batch), and Flash Lite cost $0.16128825 for 2,300 pairs (about $0.00007013 per pair at 20 pairs per batch). [Run summary](results/summary.json)

| Existing concepts (N) | Architecture | Pairs evaluated | API requests | Projected cost / entry (USD) | Cost reduction vs. Decision-Only |
| ---: | --- | ---: | --- | ---: | ---: |
| 500 | Exhaustive Decision-Only | 2,500 | 50 | $0.065226 | 0.00% |
| 500 | Exhaustive Flash Lite-Only | 2,500 | 125 | $0.175313 | −168.78% |
| 500 | Linjoy Hybrid (indexed, K = 15) | 15 | 1 embedding + 1 Decision | $0.000406 | 99.38% |
| 500 | Linjoy Hybrid (indexed, K = 50 stress case) | 50 | 1 embedding + 1 Decision | $0.001319 | 97.98% |
| 2,000 | Exhaustive Decision-Only | 10,000 | 200 | $0.260904 | 0.00% |
| 2,000 | Exhaustive Flash Lite-Only | 10,000 | 500 | $0.701253 | −168.78% |
| 2,000 | Linjoy Hybrid (indexed, K = 15) | 15 | 1 embedding + 1 Decision | $0.000406 | 99.84% |
| 2,000 | Linjoy Hybrid (indexed, K = 50 stress case) | 50 | 1 embedding + 1 Decision | $0.001319 | 99.49% |

*Decision’s fixed state-prompt overhead is spread over fewer pairs in a 15-pair batch, so its actual per-pair cost can be slightly higher than the 50-pair benchmark average used here.*

## Hard-Negative & Failure Analysis

![Subtype Breakdown](assets/subtype-breakdown.svg)

The subtype table reports accuracy. Within negative subtypes, each error is a false merge. Within positive subtypes, each error is a missed merge. Conservative results come from the subtype CSV. The tuned columns reapply the thresholds to the pair-level scores. [Subtype metrics](results/subtypes.csv) · [Pair-level scores](results/results.csv)

| Category | Subtype | Pairs | Vec@0.68 | Flash Lite | Hybrid 0.68/0.90 | Hybrid 0.68/0.80 | Hybrid 0.68/0.70 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| same | `compound_edit_same` | 92 | 100.00% | 98.91% | 85.87% | 95.65% | 97.83% |
| same | `grammar_paraphrase` | 184 | 100.00% | 100.00% | 81.52% | 91.85% | 96.20% |
| same | `grammar_with_edits` | 230 | 98.70% | 99.57% | 88.26% | 91.74% | 94.78% |
| same | `lexical_paraphrase` | 230 | 100.00% | 100.00% | 97.83% | 98.70% | 99.13% |
| same | `lexical_vs_complement_same` | 92 | 100.00% | 100.00% | 80.43% | 85.87% | 88.04% |
| same | `one_sided_edit_same` | 92 | 100.00% | 100.00% | 76.09% | 88.04% | 89.13% |
| near | `close_grammar_or_role_contrast` | 138 | 5.80% | 95.65% | 100.00% | 100.00% | 100.00% |
| near | `compound_edit_split` | 138 | 51.45% | 72.46% | 100.00% | 100.00% | 100.00% |
| near | `one_sided_edit_distinct` | 92 | 1.09% | 98.91% | 100.00% | 100.00% | 100.00% |
| near | `polysemy_distinct` | 138 | 0.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| near | `same_form_diff_function` | 230 | 3.48% | 97.83% | 100.00% | 100.00% | 100.00% |
| near | `synonym_distinct` | 184 | 0.54% | 95.65% | 100.00% | 100.00% | 100.00% |
| far | `far_description_only` | 230 | 96.96% | 100.00% | 100.00% | 100.00% | 100.00% |
| far | `far_with_edits` | 230 | 88.26% | 100.00% | 100.00% | 100.00% | 100.00% |

- **The largest group of generative false merges had shared corrections.** On `compound_edit_split`, Flash Lite achieved 72.46% accuracy (38 false merges). Decision and all three hybrid settings achieved 100.00% (0 false merges). A shared sentence edit can contain multiple teaching points. Textual overlap alone gives weak evidence that the selected points are equivalent.
- **Similar lexical forms also confused cosine similarity.** Across `polysemy_distinct`, `synonym_distinct`, and `same_form_diff_function`, vector accuracy ranged from 0.00% to 3.48%. Flash Lite ranged from 95.65% to 100.00%. Decision and the hybrid classified all these pairs correctly.
- **Decision V3.1 scores showed a margin on labeled negatives.** The maximum score among all 1,380 negatives was `0.5331`. Of those negatives, 1,375/1,380 scored below `0.10`. This is an observed score distribution on the locked corpus. [Pair-level scores](results/results.csv)
- **The conservative hybrid's 119 errors were all missed merges.** The 3 `embedding_filter_miss` rows had cosine scores from `0.6656` to `0.6778`. The other 116 were `decision_fn` rows that passed the gate and scored below the Decision cutoff. The largest groups were `grammar_paraphrase` (34), `grammar_with_edits` (24), `one_sided_edit_same` (22), and `lexical_vs_complement_same` (18). [Hybrid error rows](results/errors-hybrid.csv)

## Threshold Optimization & Cross-Validation

![Threshold Trade-off](assets/threshold-tradeoff.svg)

The two-dimensional grid replays both cutoffs against the stored scores and incurs zero additional API cost. With the embedding threshold held at 0.68, lowering the Decision threshold changes merge outcomes while leaving candidate volume and projected API cost constant. [Threshold grid](results/threshold-grid.csv)

| Embedding | Decision | Accuracy | Precision | Recall | F1 | FP | FN | Pass rate | Est. USD / 1K pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.68 | 0.95 | 89.39% | 100.00% | 73.48% | 84.71% | 0 | 244 | 77.48% | $0.026195 |
| 0.68 | 0.90 | 94.83% | 100.00% | 87.07% | 93.09% | 0 | 119 | 77.48% | $0.026195 |
| 0.68 | 0.85 | 96.57% | 100.00% | 91.41% | 95.51% | 0 | 79 | 77.48% | $0.026195 |
| 0.68 | 0.80 | 97.17% | 100.00% | 92.93% | 96.34% | 0 | 65 | 77.48% | $0.026195 |
| 0.68 | 0.75 | 97.74% | 100.00% | 94.35% | 97.09% | 0 | 52 | 77.48% | $0.026195 |
| 0.68 | 0.70 | 98.09% | 100.00% | 95.22% | 97.55% | 0 | 44 | 77.48% | $0.026195 |

- **Conservative production setting (0.68/0.90)** yielded 93.09% F1 and 0 false merges.
- **Next candidate (0.68/0.85)** cut missed merges by 33.6% (`119` → `79` FN) at 95.51% F1 and 0 false merges.
- **Balanced setting (0.68/0.80)** yielded 96.34% F1 and 0 false merges at the same estimated cost.
- **Peak swept F1 (0.65/0.70)** reached 97.72% with 0 false merges and a pass rate of 81.22%. This setting had the lowest projected cost among the tied peak-F1 points.

### Stratified 5-Fold Cross-Validation (Held-Out)

To test whether threshold selection overfits the evaluation set, [`verify_metrics.py`](verify_metrics.py) runs deterministic stratified 5-fold cross-validation (`460` pairs/fold, every fold containing all 23 languages and all 14 subtypes, seed `hybrid-benchmark-2300-cv-v1`). On each 1,840-pair training split, the selector chooses the zero-FP operating point maximizing F1 (tie-broken by highest embedding threshold, then highest Decision threshold) and evaluates it strictly on the unseen 460-pair fold.

| CV Experiment | Selected in all 5 folds | Mean Accuracy ± Std | Mean Precision ± Std | Mean Recall ± Std | Mean F1 ± Std | Total OOF FP | Total OOF FN |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48-point grid (`emb 0.50..0.80 × dec 0.70..0.95`) | `0.65 / 0.70` (5/5) | 98.22% ± 0.28% | 100.00% ± 0.00% | 95.54% ± 0.70% | 97.72% ± 0.37% | 0 | 41 |
| Fixed embedding gate (`emb = 0.68`, `dec 0.70..0.95`) | `0.68 / 0.70` (5/5) | 98.09% ± 0.18% | 100.00% ± 0.00% | 95.22% ± 0.45% | 97.55% ± 0.24% | 0 | 44 |

Out-of-fold results match the full-set numbers with low variance across all five folds, showing no threshold-selection instability on this corpus. Note that `0.70` is the lower edge of the swept Decision grid (`[0.70..0.95]`) and every labeled negative in the synthetic dataset scored `≤ 0.5331`; real production traffic may contain harder ambiguous pairs, so lowering the conservative `0.90` production cutoff still requires validation on independently labeled production-log samples.

## Multilingual Consistency (23 Languages)

Each language contributed 100 pairs. Both tabulated hybrid settings recorded 0 false merges across all 23 languages, covering Latin, Cyrillic, Arabic, Devanagari, Chinese and Japanese writing systems, Hangul, Thai, and Greek. Conservative and Flash Lite results come from the language CSV. The tuned results are replayed from the stored scores. [Language metrics](results/languages.csv) · [Pair-level scores](results/results.csv)

| Language | Hybrid 0.68/0.90 acc. | FP | Hybrid 0.68/0.80 acc. | FP | Flash Lite acc. | FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic (AR) | 96.00% | 0 | 98.00% | 0 | 98.00% | 2 |
| Azerbaijani (AZ) | 95.00% | 0 | 99.00% | 0 | 98.00% | 2 |
| German (DE) | 95.00% | 0 | 98.00% | 0 | 97.00% | 3 |
| Greek (EL) | 96.00% | 0 | 99.00% | 0 | 98.00% | 2 |
| English (EN) | 97.00% | 0 | 99.00% | 0 | 97.00% | 3 |
| Spanish (ES) | 94.00% | 0 | 96.00% | 0 | 97.00% | 3 |
| French (FR) | 95.00% | 0 | 95.00% | 0 | 98.00% | 2 |
| Hindi (HI) | 93.00% | 0 | 97.00% | 0 | 98.00% | 2 |
| Indonesian (ID) | 97.00% | 0 | 98.00% | 0 | 96.00% | 4 |
| Italian (IT) | 92.00% | 0 | 97.00% | 0 | 96.00% | 3 |
| Japanese (JA) | 95.00% | 0 | 97.00% | 0 | 97.00% | 2 |
| Korean (KO) | 93.00% | 0 | 97.00% | 0 | 98.00% | 2 |
| Malay (MS) | 97.00% | 0 | 98.00% | 0 | 98.00% | 2 |
| Dutch (NL) | 96.00% | 0 | 97.00% | 0 | 99.00% | 1 |
| Polish (PL) | 93.00% | 0 | 94.00% | 0 | 97.00% | 3 |
| Portuguese (PT) | 92.00% | 0 | 95.00% | 0 | 98.00% | 2 |
| Russian (RU) | 95.00% | 0 | 97.00% | 0 | 95.00% | 5 |
| Swedish (SV) | 96.00% | 0 | 99.00% | 0 | 98.00% | 2 |
| Thai (TH) | 99.00% | 0 | 100.00% | 0 | 98.00% | 2 |
| Turkish (TR) | 96.00% | 0 | 97.00% | 0 | 98.00% | 2 |
| Ukrainian (UK) | 93.00% | 0 | 97.00% | 0 | 95.00% | 5 |
| Vietnamese (VI) | 95.00% | 0 | 96.00% | 0 | 99.00% | 1 |
| Chinese (ZH) | 91.00% | 0 | 95.00% | 0 | 97.00% | 3 |

## Pre-Benchmark Prompt Ablation (Step 1, V1 vs. V3 vs. V3.1 on 120 Edge Cases)

All variants used the same pair order, model, and 0.90 Decision cutoff. The archived summary records V3. The current summary's `v3` entry is V3.1, identified by the prompt digest shared with the main benchmark run. [Current summary](step1-edge-cases/summary.json) · [Archived summary](step1-edge-cases/archive-v3/summary.json)

| Version | Accuracy | Recall | FP | FN | `compound_edit_same` correct | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 94.17% | 88.33% | 0 | 7 | 15/15 (100.00%) | 52,092 |
| V3 | 90.00% | 80.00% | 0 | 12 | 9/15 (60.00%) | 30,027 |
| V3.1 | 97.50% | 95.00% | 0 | 3 | 15/15 (100.00%) | 33,387 |

The targeted audit caught the `compound_edit_same` regression from 100.00% in V1 to 60.00% in V3. V3.1 restored 15/15 correct on that subtype and used 35.9% fewer tokens than V1. The highest negative score also fell substantially from V1 to V3.1. [Pair-level ablation scores](step1-edge-cases/comparison.json)

## Limitations, Reproducibility & Artifact Inventory

- **Synthetic labels.** LLM authorship and automated cross-side checks give controlled coverage of known failure modes. Human linguists have yet to verify labels, idiomaticity, and pedagogical distinctions. The observed false-positive rate is specific to the sampled negatives.
- **Pair mix.** The corpus is 40% same, 40% hard-near, and 20% far. The production scaling argument assumes database retrieval is dominated by far pairs. The benchmark measures synthetic-pair discrimination, and production prevalence can materially change precision and the cost of candidate review.
- **API measurements.** Spend and latency come from a single run. Hybrid costs estimate the retained share of Decision spend, plus the measured embedding spend. Actual filtered batches may have different overhead, token mix, provider routing, or latency. The estimates cover model API charges. Retrieval infrastructure and end-to-end application latency were outside the measurement scope.
- **Threshold selection.** While stratified 5-fold cross-validation confirms consistent out-of-fold results on this synthetic corpus, tuned thresholds below `0.90` still require validation on human-labeled production traffic.

### Reproducibility & Independent Verification

All three scripts use **only the Python 3 standard library** (zero third-party packages required). Run them from the repository root:

1. **Verify saved metrics, tuned Decision baselines, and stratified 5-fold CV (0 API cost):**

   ```sh
   python3 verify_metrics.py
   ```

   Checks locked SHA-256 dataset digests, replays all classifications, 48-point threshold grid, error counts, language/subtype breakdowns, edge-case ablation summaries, tuned `Decision-Only` (`0.80` / `0.70`) baselines, and both 5-fold cross-validation experiments.

2. **Regenerate all three publication SVG charts directly from `results/` (0 API cost):**

   ```sh
   python3 generate_charts.py
   ```

3. **Re-run the 4-way benchmark independently against OpenRouter (optional):**

   ```sh
   # Validate dataset, prompt schema, batch counts, and cost estimate (0 API calls)
   python3 run_benchmark.py --dry-run

   # Execute with your own API key and prompt template
   OPENROUTER_API_KEY=... python3 run_benchmark.py \
     --prompt-file prompts/example_prompt.json \
     --out-dir runs/custom \
     --max-cost 1.00
   ```

   Linjoy's proprietary production prompt (digest `e8c07cbc...`) is intentionally omitted from this public repository. [`prompts/example_prompt.json`](prompts/example_prompt.json) provides a generic, open-source template illustrating the expected schema so anyone can reproduce or adapt the 4-way experiment with their own instructions and OpenRouter key.

### Artifact Inventory

| Artifact | Contents |
| --- | --- |
| [`LICENSE`](LICENSE) | MIT License |
| [`dataset/pairs.json`](dataset/pairs.json) | Locked labeled pair inputs with descriptions and optional corrections |
| [`dataset/manifest.json`](dataset/manifest.json) | Dataset hash, label distributions, uniqueness, overlap checks, and audit counts |
| [`results/results.csv`](results/results.csv) | Pair labels, cosine similarities, model scores, and predictions |
| [`results/threshold-grid.csv`](results/threshold-grid.csv) | Offline threshold sweep and projected hybrid cost |
| [`results/languages.csv`](results/languages.csv) | Per-language metrics for the primary methods |
| [`results/subtypes.csv`](results/subtypes.csv) | Per-subtype metrics for the primary methods |
| [`results/errors-hybrid.csv`](results/errors-hybrid.csv) | Conservative hybrid errors and failure-stage labels |
| [`results/summary.json`](results/summary.json) | Aggregate metrics, costs, latency, and accounting definitions |
| [`step1-edge-cases/pairs.json`](step1-edge-cases/pairs.json) | Locked labels and inputs for the 120 edge cases |
| [Edge-case comparison CSV](step1-edge-cases/comparison.csv) and [JSON](step1-edge-cases/comparison.json) | Pair-level V1 and V3.1 scores and decisions |
| [Current edge-case summary](step1-edge-cases/summary.json) and [archived edge-case summary](step1-edge-cases/archive-v3/summary.json) | Prompt ablation metrics for the active and archived comparisons |
| [`verify_metrics.py`](verify_metrics.py) | Standalone verifier for hashes, metrics, tuned Decision baselines, and 5-fold CV |
| [`generate_charts.py`](generate_charts.py) | Pure-stdlib SVG chart generator reading directly from `results/` |
| [`run_benchmark.py`](run_benchmark.py) | Standalone OpenRouter runner with dry-run, caching, retry, and budget guard |
| [`prompts/example_prompt.json`](prompts/example_prompt.json) | Generic open-source prompt template for reproducible runs |
| [`assets/architecture-comparison.svg`](assets/architecture-comparison.svg) | Quality vs. false-merge safety and cost comparison chart |
| [`assets/subtype-breakdown.svg`](assets/subtype-breakdown.svg) | 14-subtype accuracy breakdown highlighting hard-negative failures |
| [`assets/threshold-tradeoff.svg`](assets/threshold-tradeoff.svg) | Fixed `emb = 0.68` threshold trade-off curve with operating-point callouts |

### Next Steps / Roadmap

- **Human linguist audit:** Sample and double-annotate anonymized real learner concept pairs across languages to measure agreement against the synthetic labels and estimate real-world precision.
- **End-to-end retrieval benchmark:** Measure vector-database indexing, recall, query latency, and batch-repacking overhead under realistic store sizes (`N = 500` to `10,000+`) dominated by `far` candidates.
- **Production threshold calibration:** Shadow-log pairs falling in the `[0.85, 0.90)` Decision band on live traffic to confirm zero false merges before relaxing the conservative `0.90` production cutoff.

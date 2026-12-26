# reranker-pilot

Code and data of the paper *No Re-ranker Wins Everywhere: A Small Labelled Pilot Chooses Between Decision Models and
Cross-Encoders* (ICAART 2027).

A search system can re-rank its candidates with a cross-encoder, with a commercial decision model that gives a
probability of relevance, or with both. The study compares these pipelines on 29 collections, and simulates a pilot that
chooses one of them for a new collection from about 20 labelled queries. This repository has the scores, judgements and
API responses of the study, and the code that computes the results from them.

## Contents

| path | content |
|---|---|
| `reranker_pilot/` | the library: collections, metrics, statistics, pipelines, pilot, cost model, prompts, cache and model clients |
| `analysis/` | one script for each table, figure or group of numbers of the paper |
| `figures.py` | the five figures |
| `reproduce.py` | runs all of the above |
| `exploration/` | analyses that the paper does not report, with what came out of each in `exploration/README.md` |
| `experiments/` | the steps that download texts or call a model |
| `preregistration/` | the protocol of each of the seven tests, as written before any label was read |
| `data/eval/` | relevance judgements, as ids and grades |
| `results/runs/`, `results/rerank/` | first-stage lists, and the score of every ranker for every candidate |
| `results/pipeline/` | the rankings of five collections with the first ten documents reordered by a generative model |
| `results/cache/` | the responses of the paid models, found by the hash of the request |
| `results/derived/` | grades of the LLM judges, lengths of the passages, and recall of BM25 with each language setting |
| `results/analysis/`, `results/exploration/`, `figures/` | what the scripts write |
| `tests/` | tests of the library, of the hashes in `preregistration/` and of the request formats |

Each collection has its original labels in `qrels.jsonl`, and in some cases other files:

| file in `data/eval/<collection>/` | labels |
|---|---|
| `qrels_dup.jsonl` | the near-duplicates of the correct passage also count (Regulation-BR, ANEEL) |
| `qrels_fill.jsonl` | the LLM judge graded the unjudged documents of the main pipelines (JurisTCU, NormasTCU, Ulysses-RF) |
| `qrels_adj.jsonl` | the LLM judge graded the unjudged documents of every system (Regulation-BR, ANEEL) |
| `judged.jsonl` | every pair the assessors graded, with the irrelevant ones that `qrels.jsonl` leaves out |
| `validated.jsonl`, `auditors.jsonl` | the labels of JurisTCU including grade 0, and the grade of each auditor of NormasTCU |

The files in `results/rerank/<collection>/<first stage>@<depth>/` are named after the system: `ce` for a cross-encoder,
`dm` for a decision model, `hosted` for the re-ranker of Cohere, `open` and `laya` for other open models, and `llm-list`
for the generative re-ranker. For the decision models, the name also has:

| part of the name | meaning |
|---|---|
| `luna`, `jev` | the OpenAI model `gpt-6-luna`, and Jev 1.13 |
| `point`, `list`, `listrev` | one call per passage, one call per list, and the same with the list reversed |
| `en`, `pt` | the prompt of the paper, in English, and its version in Portuguese |
| `enrel`, `enrel10` | an English prompt that asks for relevance to a search query, with 4 and with 10 grades |
| `rep1`, `rep2` | the same calls repeated, to measure the variation between runs |

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/arturnovais/reranker-pilot.git
cd reranker-pilot
uv sync
uv run pytest
```

Two tests are skipped unless the extra `experiments` is installed (`uv sync --extra experiments`).

## Reproducing the paper

```bash
uv run python reproduce.py                 # the tables, figures and numbers of the paper
uv run python reproduce.py --exploration   # also the analyses the paper does not report
```

This uses only the files of the repository: no text of a collection, API key, GPU or network. It takes a few minutes on
a laptop, prints each table, and ends with the list of scripts and outputs. Each script also runs alone, with `uv run`
before the command of this table:

| result in the paper | command |
|---|---|
| Table 1 | `python -m analysis.collections_table` |
| Table 2, wins and losses | `python -m analysis.main_table` |
| Table 3 | `python -m analysis.hedge`, `python -m analysis.second_cross_encoder` |
| Table 4 | `python -m analysis.new_collections` |
| Table 5 | `python -m analysis.pilot_policies`, `python -m analysis.second_cross_encoder` |
| Table 6, break-even use of the GPU, pipelines with a generative model | `python -m analysis.costs` |
| Table 7 | `python -m analysis.cost_aware_pilot` |
| Figures 1 to 5 | `python figures.py`, after the scripts of `analysis/` |
| Setup: agreement of the LLM judge | `python -m analysis.judge_agreement` |
| RQ1: variation between runs of Jev | `python -m analysis.run_variation` |
| RQ1: calibration (Figure 2) | `python -m analysis.calibration` |
| RQ2: threshold chosen on other collections | `python -m analysis.thresholds` |
| RQ2: truncation, cascade and uncertain band (Figure 3) | `python -m analysis.budget_quality` |
| RQ2: accepted counts shuffled between queries | `python -m analysis.accept_counts` |
| RQ2: equivalence with fusion and with the looser gate | `python -m analysis.equivalence` |
| RQ2: when selection helps | `python -m analysis.when_selection_helps` |
| RQ3: outcome of Tests 1 to 7 | `python -m analysis.preregistered_tests` |
| RQ3: size of the pilot, adaptive pilots, Proposition 1 (Figure 4) | `python -m analysis.pilot_budget` |
| RQ3: pilot graded by the LLM judge | `python -m analysis.pilot_judge` |
| RQ3: label-free checks | `python -m analysis.label_free_checks` |
| RQ3: pilot on judged-only lists | `python -m analysis.pilot_judged_only` |
| RQ4: label regimes (Figure 5), share left ungraded on JurisTCU | `python -m analysis.label_regimes` |
| RQ4: depletion with known truth | `python -m analysis.pool_depletion` |
| RQ4: pool completed by the LLM judge | `python -m analysis.completed_pools` |
| Limitations: other prompts and the list-wise variant | `python -m analysis.prompt_variants` |

Some numbers of the paper cannot be computed from the files of the repository alone:

- The determinism of the OpenAI model on 1,000 pairs needs new calls (`experiments/repeat_decisions.py`), because the
  repeated answers were not stored.
- The recall that BM25 loses with the Portuguese settings needs the texts (`experiments/bm25_language.py`). Its output
  is in `results/derived/bm25_language.json`.
- The prices, the speed of the cross-encoder on an H100, measured in an earlier study, and its assumed speed on an L4
  are constants in `reranker_pilot/costs.py`.
- The latencies of the hosted models are those recorded when the calls were made.

The scores and the grades of the LLM judges are inputs here. The next section says how they were made.

## Running the experiments again

```bash
uv sync --extra experiments
uv run python -m experiments.build_collections regulation   # download the texts
uv run python -m experiments.first_stage e5 regulation      # retrieve the candidates
uv run python -m experiments.score openai regulation        # score them
```

`experiments/judge.py` grades passages with the LLM judges, and `experiments/complete_labels.py` writes the alternative
labels from those grades. Every client looks in `results/cache/` first, so a call made in the study is not paid again.
New calls need `OPENAI_API_KEY`, `OPENROUTER_API_KEY` (Jev and DeepSeek), `GEMINI_API_KEY` or `COHERE_API_KEY` in the
environment.

## Notes on the data

- The texts of the collections are not redistributed. `experiments/build_collections.py` downloads them from their
  public sources, at the revisions listed in `experiments/sources.py`.
- The six collections of Tests 6 and 7 are in English, but their candidates were retrieved with the Portuguese stemmer
  and stop words of BM25, which lowers recall@30 by at most 0.05. BSARD, in French, was retrieved with the French
  stemmer and the Portuguese stop words. All rankers saw the same candidates.
- The second cross-encoder, mMiniLMv2, is stored as logits. `load_scores` converts them to [0, 1] with a sigmoid, the
  scale that the sum of two scores needs.
- A query is left out of a comparison when one of its calls failed or when it has no label. CQADupStack-unix has 199
  queries instead of 200 for the first reason, and Quati 49 instead of 50 for the second.
- The costs averaged over five collections use 300 of the 646 queries of Ulysses-RF.
- On JurisTCU, 97 of the 1,500 documents in the top-10 of the OpenAI model, and 154 of those of Jev, were never graded.
  They count as irrelevant under the completed labels.
- BRIGHT corrected some of its labels in November 2026. The study uses the labels published before.
- A decision model may give slightly different answers to the same request. When two candidates of a query have the same
  text, the cache keeps one answer for both, while the stored scores keep the two that were received.
- The simulated pilots graded by the LLM judge cover 22 collections. BRIGHT is not among them, because its documents are
  long.
- The caches of the LLM judges have the short justification of each grade, of at most 200 characters. Some of them quote
  a few words of the passage.
- No external service recorded the hashes of the protocols in `preregistration/`, so the hashes do not prove a date.

## Licence

The code is under the MIT licence, and so are our own results: the first-stage lists (except those of JurisTCU and Quati,
which come with the data), the scores, the grades of the LLM judges and everything the scripts write. The judgements in
`data/eval/` belong to the collections they come from and keep their licences. These are the licences that the sources
state (December 2026):

| collection | source | licence |
|---|---|---|
| JurisTCU | [MTEB-BR/juristcu-reranking](https://huggingface.co/datasets/MTEB-BR/juristcu-reranking) | CC BY 4.0 |
| Quati | [MTEB-BR/quati-reranking](https://huggingface.co/datasets/MTEB-BR/quati-reranking) | CC BY 4.0 |
| NormasTCU | [LeandroRibeiro/NormasTCU](https://huggingface.co/datasets/LeandroRibeiro/NormasTCU) | CC BY 4.0 |
| BRIGHT | [xlangai/BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT) | CC BY 4.0 |
| BSARD | [maastrichtlawtech/bsard](https://huggingface.co/datasets/maastrichtlawtech/bsard) | CC BY-NC-SA 4.0 |
| SciFact, TREC-COVID, NFCorpus, Touché-2020, FiQA, NQ, Quora, ArguAna, DBPedia, SciDocs | [BeIR](https://huggingface.co/BeIR) | CC BY-SA 4.0 for the version of BEIR, which asks users to check the original licence too |
| CQADupStack | [mteb/cqadupstack-*](https://huggingface.co/mteb) | Apache 2.0 |
| TREC DL (en) | [MS MARCO](https://microsoft.github.io/msmarco/) and [NIST](https://trec.nist.gov/data/deep2019.html) | MS MARCO is for non-commercial research only |
| TREC DL (pt) | [unicamp-dl/mmarco](https://huggingface.co/datasets/unicamp-dl/mmarco) | Apache 2.0, for a translation of MS MARCO |
| mMARCO-pt | [arturmatos/msmarco-br](https://huggingface.co/datasets/arturmatos/msmarco-br) | see the source, and that of MS MARCO |
| Regulation-BR | [arturmatos/regulation-br](https://huggingface.co/datasets/arturmatos/regulation-br) | see the source |
| ANEEL | [arturmatos/generated-triplets-final](https://huggingface.co/datasets/arturmatos/generated-triplets-final) | see the source |
| Ulysses-RF | [ufca-llms/Ulysses-RFCorpus](https://huggingface.co/datasets/ufca-llms/Ulysses-RFCorpus) | none stated; see the source |
| BR-TaxQA-R | [ufca-llms/BR-TaxQA](https://huggingface.co/datasets/ufca-llms/BR-TaxQA) | none stated; see the source |

## Cite

```bibtex
@inproceedings{novais2027reranker,
  author    = {Artur Novais and Thiago Pedroso de Jesus and Daniel Pedrozo and Gustavo Pereira and Victor Arantes and
               Vin{\'i}cius Aguiar and S{\'a}vio Teles de Oliveira and Anderson Soares},
  title     = {No Re-ranker Wins Everywhere: A Small Labelled Pilot Chooses Between Decision Models and Cross-Encoders},
  booktitle = {Proceedings of the International Conference on Agents and Artificial Intelligence (ICAART)},
  year      = {2027},
  note      = {To appear}
}
```

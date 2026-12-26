# Analyses that the paper does not report

Each script answers one question from the stored scores and writes `results/exploration/<name>.json`. Run one with
`python -m exploration.<name>`, or all of them with `python reproduce.py --exploration`. DM is the decision model, CE the
cross-encoder, and selection lets the CE order the candidates that the DM accepts with p ≥ 0.9.

| script | question | what came out |
|---|---|---|
| **Pipelines** | | |
| `accepted_set` | How good is the accepted set? | 47% to 87% of the candidates accepted by the OpenAI model are relevant. The DM alone beats the CE where at most two are accepted, the CE beats the DM where three or more are, and selection is never below either. |
| `ingredients` | What makes selection work: which candidates are accepted, or how many? | Which. The same number taken from the top of the first stage is significantly worse on 9 of 13 collections, and at random on all 13. |
| `gate_variants` | Should the CE order other candidates? | The uncertain ones: worse, above the CE on 3 collections instead of 7. A minimum number: worse. All but the rejected: above the CE on 8, but no better as a hedge. |
| `cutoffs` | Is the threshold of 0.9 critical? | No for the decision models, whose results are almost flat from 0.5 to 0.95. The hosted re-ranker needs 0.9 or more. |
| `fusion_variants` | Do other fusions change the picture? | No. Reciprocal rank fusion beats the CE on 9 of 13 collections and loses on 1, with one win and one loss against selection. Adding the hosted re-ranker to the CE gains 0.033 on five collections. |
| `cascade_order` | Which model should go first in a cascade? | Neither order is consistently better, and the sum of the two is better than both. |
| `three_stage_cascade` | Can a cascade of Jev, CE and Gemini stop early? | Not with a gain. With the original labels it equals Jev with the CE on every question. |
| `escalation` | Can the confidence of a cheap ranker say which questions need a better one? | Little: slightly better than choosing at random, and far from the best possible choice. |
| `adding_an_llm` | Should a generative model reorder the first ten? | It adds from nothing to 0.05. Calling it only for questions in doubt saves little, because 71% to 97% of them are. |
| `query_router` | Can a trained router choose the better ranker per query? | No. It is never better than selection, and significantly worse on 6 of 13 collections. |
| `deeper_candidates` | Do more candidates help? | On BSARD (0.506 to 0.534 with 100) and TREC DL (0.625 to 0.664), not on Regulation-BR. |
| `first_stages` | How good is each first stage, and does a stronger one change the picture? | No. With Qwen3-Embedding or BGE-M3, fusion and selection still beat the CE on Regulation-BR. |
| **When selection helps** | | |
| `gain_model` | Can one number predict the gain of selection? | The advantage of the selector weighted by the share of the top 10 it fills explains 96% of the variance, against 84% for the advantage alone. |
| `gap_between_rankers` | Does selection fall short when the DM is much worse? | Against the better ranker the trend is not significant (p = 0.28); against the sum it is (p = 0.03). |
| `gating_pilot` | How many labelled queries tell whether selection beats the CE alone? | With 20, the decision is right 76% to 80% of the time; with 50, 80% to 88%. |
| `pilot_rules` | Is there a better way to read the pilot than the best mean? | Not clearly. Keeping selection unless it is 0.01 to 0.03 behind gives about the same mean with fewer CE pairs, but a worse worst collection. |
| `pooled_effects` | How much does the pooled result depend on labels and collections? | The gain over the CE goes from 0.01 to 0.025, and its interval includes zero for every choice. The OpenAI model is non-inferior to the better ranker for every choice; Jev is not with the original labels. |
| **Other rankers** | | |
| `every_run` | How good is every stored run on its own? | The hosted re-ranker is the best on Regulation-BR (0.832). Laya, an open decision model, is far below all others (0.405). |
| `other_rankers` | Do the conclusions hold with other models? | The hosted re-ranker never gains from selection. A small open re-ranker (Qwen3-Reranker) gains from it on 3 of 4 collections, and never beats the CE when it does the selecting. |
| `list_positions` | Is the list-wise variant biased by position? | Yes. The correct passage is chosen 67% of the time in position 1 and 47% in position 30. Averaging with the reversed list removes the bias; dividing by the learned bias does not. |
| `hard_cases` | Do the rankers fail on hard negatives or long passages? | The correct passage scores above a synthetic negative 92% to 96% of the time. The CE falls from 0.827 to 0.727 on passages of 1,024 tokens or more, and the DMs fall less. |
| **Probabilities** | | |
| `calibration_variants` | Which models are calibrated, and can their scores be repaired? | One of the two DMs has the lowest error on 3 of 4 collections. Scaling learned on the others helps the CE on three, and the DMs only on TREC DL. A label-free map to the DM improves the CE on all four. |
| `calibration_on_regulation` | How do the labels change calibration on Regulation-BR? | A lot: the error of the OpenAI model is 0.112 with the original labels and 0.042 with the completed ones. |
| `context_for_an_llm` | Which passages should go to the model that writes the answer? | p ≥ 0.9 sends fewer tokens with more precision than the first five of the CE on Regulation-BR, BSARD and Ulysses, not on NormasTCU or TREC DL. A cut-off chosen on other collections costs the DMs up to 0.11 of F1. |
| **Labels** | | |
| `other_metrics` | Do other metrics change the picture? | Little. MRR and recall put each pipeline on the same side of the CE as nDCG in 33 of 39 cases, precision at 1 in 29. Linear gains change no verdict. |
| `first_passage` | Are the unlabelled first passages of mMARCO-pt irrelevant? | Mostly not. With a judge, precision at 1 rises from 0.72 to 0.93 for the CE and from 0.62 to 0.90 for the OpenAI model, and that difference is no longer significant. Jev stays significantly below. |
| `incomplete_labels` | How much can unjudged documents hide? | On the four collections with few judgements, the sign of DM minus CE depends on them. A shallow pool turns the tie on TREC-COVID into a loss of 0.117. |
| `judge_errors` | Do the errors of the LLM judge change the result on Ulysses? | The DM stays above the CE in 1,000 redraws of the judge's grades and when 10% of the grades it benefits from are lowered, but not when all are. |
| `decision_model_as_judge` | Can a decision model save judge calls? | Sending only the 8% to 30% uncertain pairs to the judge keeps the agreement with humans, but changes the order of the systems. |

Two conventions matter when the numbers are compared with other code. Ties keep the order of the first stage. A query whose
call to a list-wise model failed is left out of `list_positions` and `cascade_order`.

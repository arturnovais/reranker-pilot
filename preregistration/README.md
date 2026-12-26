# Pre-registration records

The protocols and predictions written before the labels of each collection were read. They are kept exactly as they were
written, in Portuguese, so they cite the names that the scripts had during the study.

| file | what it registers |
|---|---|
| `protocolo_heldout.md` | Test 1: FiQA, Touché-2020 and BR-TaxQA-R |
| `previsoes_heldout.json` | Test 1: predictions computed from the scores alone, before any label was read |
| `protocolo_bright.md` | Test 2: five StackExchange domains of BRIGHT |
| `protocolo_nq.md` | Test 3: Natural Questions |
| `protocolo_teste4.md` | Test 4: Quora and CQADupStack-english |
| `protocolo_teste5.md` | Test 5: ArguAna, DBPedia and CQADupStack-physics |
| `protocolo_teste6.md` | Test 6: earth science and StackOverflow, from BRIGHT |
| `protocolo_teste7.md` | Test 7: SciDocs and CQADupStack gaming, unix and webmasters |
| `registro_previsoes.md` | when the predictions for the 56 combinations with other orderers were written |
| `new_orderers_pred.json`, `new_orderers_score.json` | those predictions, and their comparison with the outcome |
| `registro_limiar.md` | diary entries that show when the threshold of 0.9 was fixed |
| `HASHES.txt` | SHA-256 of each protocol |

## Checking the hashes

Each hash covers the protocol as it was before any label was read. In Tests 2 to 6 the outcome was added to the end of
the file after the evaluation, and in Test 1 the hash of its predictions, so the hash covers only the first lines.
`HASHES.txt` says how many:

```bash
head -n 16 protocolo_heldout.md | shasum -a 256
shasum -a 256 previsoes_heldout.json new_orderers_pred.json new_orderers_score.json
```

`tests/test_preregistration.py` checks all of them. The hashes of the last two files are in `registro_previsoes.md`. No
external service recorded the hashes, so they show that a text did not change, but not when it was written.

No outcome was added to the protocols of Tests 1 and 7. Both outcomes are in the paper (RQ3) and in
`results/analysis/preregistered_tests.json`, which `analysis/preregistered_tests.py` writes for all the tests.

## Where the cited scripts are now

| cited in the records | in this repository |
|---|---|
| `heldout_predict.py` | `analysis/label_free_checks.py`, which computes the registered predictions again |
| `bright_eval.py`, `nq_eval.py`, `test4_eval.py` to `test7_eval.py` | `analysis/preregistered_tests.py`, `analysis/new_collections.py` |
| `adaptive_pilot.py` | `analysis/pilot_policies.py`, `analysis/pilot_budget.py` |
| `new_orderers.py` | `analysis/when_selection_helps.py` |
| `selector.py` | `exploration/cutoffs.py`, `exploration/context_for_an_llm.py` |
| `build_test7.sh` | `experiments/build_collections.py`, `experiments/first_stage.py` |
| `test6_run.sh`, `test7_run.sh` | `experiments/first_stage.py`, `experiments/score.py` |
| `reproduce.sh` | `reproduce.py` |

The laboratory log `fuzz-notebook.jsonl`, cited in `registro_previsoes.md`, is not part of this repository. "Luna" is
the OpenAI decision model, `gpt-6-luna`. "Algoritmo 2" is the pilot, and "arrependimento" is what the paper calls
shortfall.

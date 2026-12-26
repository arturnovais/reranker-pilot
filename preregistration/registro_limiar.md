# Laboratory diary excerpt: when the selection threshold was fixed

Study day 1 is 2026-10-08. Times are local. Entries are copied verbatim from the laboratory diary (Portuguese).

## E46 — the selection rule is defined with p >= 0.9 (0.5 also looked at for Jev)
**18:53 — E46: o modelo de decisão como controlador de custo** (`scripts/selector.py`, offline, regulation).
(a) CE só nos trechos com p da decisão ≥ t (o resto fica abaixo, na ordem da decisão):
| seletor | t | pares no CE (de 30) | nDCG@10 original | quase-dup | adjudicado |
|---|---|---|---|---|---|
| — (CE em todos) | — | 30 | 0,795 | 0,817 | 0,879 |
| Luna | 0,9 | 3,1 | **0,818*** | 0,848* | 0,934* |
| Jev | 0,9 | 2,2 | **0,814*** | 0,848* | 0,934* |
| Jev | 0,5 | 5,5 | 0,811* | 0,839* | 0,921* |
(* p<0,05 vs CE em todos) → **~90% menos pares no CE e qualidade maior**.
(b) Contexto para o LLM (relevante = juiz ≥2): CE top-5: 5 trechos, 3.307 tokens, 75% dos relevantes, 56% de precisão; **decisão p≥0,8 (Luna):
3,5 trechos, 2.289 tokens, 76%, 90%**; decisão p≥0,5 (Jev): 5,5 trechos, 89%, 77%. → mesma cobertura com ~30% menos contexto e precisão muito
maior. Ressalva: rótulos do juiz LLM.


## E61 — the threshold sweep (t from 0.5 to 0.99), run after E46
**21:17 — E61: sensibilidade do limiar do seletor** (t de 0,5 a 0,99; 2,5–4,4 pares no CE): todos acima do CE nas 3 buscas × 2 gabaritos;
platô 0,8–0,95, máximo em 0,9 em todos. → t=0,9 não foi sorte de ajuste no híbrido-e5.

At E46 the rule was defined with p >= 0.9 for both decision models on Regulation-BR, and 0.5 was also looked at for Jev there; 0.9 was then kept unchanged for every other collection. The full sweep (0.5 to 0.99) came at E61, on three first stages and two label regimes of Regulation-BR, and later on BSARD, Ulysses, TREC DL and NormasTCU (E-entries of day 2).

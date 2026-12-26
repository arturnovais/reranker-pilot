# Teste 7 — protocolo pré-registrado (2026-10-25T16:03, antes de montar as coleções e de ler qualquer rótulo)

Objetivo: confirmar prospectivamente as duas escolhas post hoc do estudo — o corte de 0,03 (a seleção protege onde o DM sozinho
fica no máximo 0,03 abaixo do CE) e a margem de não inferioridade de 0,01 — e o piloto (Algoritmo 2, lambda = 0).

Coleções (nunca usadas): SciDocs (BEIR) e CQADupStack gaming, unix e webmasters (MTEB); 200 consultas aleatórias (semente 0)
de cada; rótulos nativos. BM25@30; CE bge-reranker-v2-m3; decision model OpenAI (gpt-6-luna); seleção com tau = 0,9.
Nada é ajustado nelas.

Hipóteses:
H1 (corte, lado protegido): nas coleções em que o DM sozinho fica no máximo 0,03 abaixo do CE, a seleção menos o melhor de
CE/DM é não inferior a margem 0,01 (efeitos aleatórios com Hartung–Knapp e bootstrap que reescolhe o melhor ranker, como na
Tabela 4; p < 0,05). Se houver uma só coleção nesse grupo, a estimativa pontual deve ficar acima de −0,01.
H2 (corte, lado da falha): em cada coleção em que o DM sozinho fica mais de 0,03 abaixo do CE, a seleção fica mais de 0,01
abaixo do melhor ranker.
H3 (piloto): em cada coleção, o shortfall médio do piloto de 20 consultas (300 sorteios, avaliado nas demais) é no máximo 0,01.
Se um dos grupos de H1/H2 ficar vazio, a hipótese correspondente não é testada (registrado como 'não testável').
Scripts: scripts/build_test7.sh, scripts/test7_run.sh (sem rótulos), scripts/test7_eval.py.

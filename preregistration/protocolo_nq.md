# Protocolo pré-registrado 3: Natural Questions (BEIR) (registrado 2026-10-17 21:08 -03, antes de qualquer escore)

Objetivo (pedido de revisor): sondar o lado do hedge em que o cross-encoder deveria ser o ranker mais forte (perguntas reais de
busca sobre a Wikipédia, domínio próximo dos dados de treino de re-rankers). Coleção nunca usada no estudo: BEIR NQ (teste),
200 consultas sorteadas com semente 0; rótulos humanos (anotadores do NQ). Protocolo idêntico: BM25 (stemmer inglês) sobre o
corpus completo, N = 30, cross-encoder bge-reranker-v2-m3, modelos de decisão OpenAI e Jev (prompt "en", 4.000 caracteres),
tau = 0,9, r = (p + g/3)/2, soma c + r, nDCG@10 nativo.
Hipóteses (modelo OpenAI; em ordem): N1: seleção − max(CE, DM) não inferior com margem 0,01 (bootstrap por consultas que
reescolhe o melhor ranker; p unilateral < 0,05). N2: seleção − soma não inferior com margem 0,01. Relatar também qual ranker
é o melhor (se o DM for melhor, o teste não sonda o lado pretendido, e isso será dito).

## Resultado (avaliado 2026-10-17 21:19 -03, scripts/nq_eval.py)
CE é de fato o melhor ranker (0,514 vs DM 0,455, p=0,001). N1 FALHA: seleção 0,503, −0,012 abaixo do melhor (limite unilateral 95% −0,032; p NI 0,55). N2 FALHA: soma 0,517, seleção −0,015. Jev: mesmas falhas. A seleção recupera ~80% da diferença, não toda.

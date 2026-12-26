# Protocolo pré-registrado 4: o procedimento do Algoritmo 2 onde o CE deve ser mais forte (registrado 2026-10-17 21:31 -03, antes de qualquer escore)

Coleções (nunca usadas): BEIR Quora (perguntas duplicadas marcadas por usuários) e BEIR CQADupStack-english (duplicatas marcadas
no StackExchange); 200 consultas sorteadas (semente 0) cada; BM25 (stemmer inglês), N = 30; CE bge-reranker-v2-m3; DM OpenAI
(principal) e Jev; tau = 0,9; nDCG@10 nativo. Escolhidas porque a pergunta do DM ("contém a resposta?") se ajusta mal a
duplicatas, então o CE deve ser o ranker mais forte (o lado em que a seleção falhou no Teste 3).
Hipótese primária D1 (por coleção): o procedimento do Algoritmo 2 (piloto de 20 consultas rotuladas escolhe entre CE sozinho,
seleção e soma pela maior média; avaliado nas consultas restantes; 300 sorteios) tem arrependimento médio contra o melhor de
CE/DM sozinho (nas mesmas consultas restantes) ≤ 0,01. Relatar também o percentil 95 do arrependimento por sorteio, P(arrep. > 0,02),
a fração média de pares do CE, e (descritivo) seleção sempre ligada contra o melhor ranker.

## Resultado (avaliado 2026-10-17 21:40 -03, scripts/test4_eval.py)
D1 PASSA nas duas: Quora arrependimento médio 0,0007 (p95 0,000; CE 0,889 vs DM 0,636; seleção sempre ligada −0,252); CQADupStack −0,0024 (p95 0,006). Jev: passa também (0,0008; 0,0029).

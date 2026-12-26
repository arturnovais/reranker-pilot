# Protocolo pré-registrado 5: Algoritmo 2 exatamente como impresso (registrado 2026-10-18 02:01 -03, antes de qualquer escore)

Coleções nunca usadas (BEIR, rótulos humanos): ArguAna (contra-argumentos do site de debates), DBPedia-entity (julgamentos
graduados de assessores, poço profundo) e CQADupStack-physics (duplicatas marcadas no StackExchange); 200 consultas sorteadas
(semente 0) cada; BM25 (stemmer inglês), N = 30; CE bge-reranker-v2-m3; DM OpenAI (principal) e Jev; tau = 0,9; soma c + r; nDCG@10.
Procedimento (Algoritmo 2 do artigo, ramo padrão): piloto de 20 consultas rotuladas escolhe a maior média entre CE sozinho, seleção
e soma; avaliado nas consultas restantes; 300 sorteios.
Hipótese E1 (por coleção): arrependimento médio do procedimento contra o melhor de CE/DM sozinho (nas mesmas consultas restantes)
≤ 0,01. Relatar também o percentil 95 por sorteio, e o arrependimento de sempre CE, sempre seleção e sempre soma.

## Resultado (2026-10-18 02:23 -03, scripts/test5_eval.py)
E1 PASSA nas três, com os dois DMs: OpenAI ArguAna 0,000, DBPedia 0,006, CQADupStack-physics 0,004 (Jev 0,007/0,002/0,006); sempre seleção −0,19/−0,027/−0,040. DBPedia (DM sozinho −0,044) contradiz o corte post hoc de 0,05: só cortes até 0,03 seguem válidos.

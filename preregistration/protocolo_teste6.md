# Teste 6 — protocolo pré-registrado (2026-10-22T23:58, antes de ler qualquer rótulo das duas coleções)

Objetivo: testar prospectivamente o caso que os Testes 4–5 não cobriram — coleções em que o CE sozinho deve FALHAR (o DM é
mais forte), para ver se o piloto evita essa falha.

Coleções (nunca usadas): BRIGHT StackExchange earth_science (116 consultas) e stackoverflow (117), todas as consultas;
rótulos nativos (documentos citados em respostas aceitas, verificados por anotadores). Primeiro estágio BM25@30; CE
bge-reranker-v2-m3; decision model OpenAI (gpt-6-luna), mesmo prompt; seleção com tau = 0,9. Nada é ajustado nelas.

Avaliação: 300 ordens aleatórias de consultas por coleção; cada política é pontuada nas consultas depois das 30 primeiras
da ordem, como shortfall = melhor de CE/DM sozinho nessas consultas menos o braço escolhido (nDCG@10). Pilotos usam rótulos
nativos das consultas do piloto (simulação, como na Tabela 6).

Hipóteses (cada uma vale para AS DUAS coleções):
H1 (a falha a evitar existe): shortfall médio de "sempre CE" > 0,01.
H2 (Algoritmo 2, 20 consultas): shortfall médio do piloto <= 0,01.
H3 (piloto barato, 10 consultas): shortfall médio <= 0,015.
H4 (seleção como hedge): nDCG@10(seleção) >= melhor de CE/DM sozinho - 0,01 (estimativa pontual, todas as consultas).
Descritivo (não testado): sempre seleção, sempre soma, sequential halving 10+10, julgamentos por piloto.
Scripts: scripts/test6_run.sh (rodadas, sem rótulos), scripts/adaptive_pilot.py --extra e scripts/test6_eval.py (avaliação).

## Resultado (registrado depois da avaliação, 23/10; scripts/test6_eval.py)
- earth_science: CE 0,233, DM 0,233, soma 0,248, seleção 0,233. H1 FALHOU (sempre CE fica só 0,003 abaixo; os rankers empatam). H2 sim (−0,006), H3 sim (−0,002), H4 sim (−0,001).
- stackoverflow: CE 0,154, DM 0,224, soma 0,217, seleção 0,221. H1 sim (sempre CE 0,070 abaixo), H2 sim (0,006), H3 sim (0,012), H4 sim (−0,002).

# Protocolo pré-registrado 2: cinco domínios do BRIGHT (registrado 2026-10-17 20:42 -03, antes de qualquer escore)

Coleções (nunca usadas no estudo): BRIGHT (Su et al., ICLR 2025), domínios StackExchange biology, economics, psychology, robotics,
sustainable_living; todas as consultas (101–108 por domínio); relevantes = gold_ids (documentos citados em respostas aceitas,
verificados por anotadores). Escolha dos domínios: os cinco StackExchange de corpus menor (earth_science, maior, e stackoverflow,
código, ficam de fora), sem olhar resultados.

Protocolo fixo, idêntico ao do artigo: BM25 com stemmer inglês, N = 30; cross-encoder bge-reranker-v2-m3; modelos de decisão
OpenAI (gpt-6-luna) e Jev 1.13, prompt "en", passagens cortadas em 4.000 caracteres; seleção com tau = 0,9, r = (p + g/3)/2;
soma c + r; RRF (k = 60) de CE e DM; nDCG@10 com os rótulos nativos; todas as consultas.

Hipóteses (modelo OpenAI; a primária é H1, testada primeiro; H2 e H3 só se H1 passar — gatekeeping):
H1 (primária): agregado sobre os cinco domínios (efeitos aleatórios, intervalo de Hartung–Knapp, bootstrap por consultas
   que reescolhe o melhor ranker), seleção − max(CE, DM sozinho) não inferior com margem 0,01 (p unilateral < 0,05).
H2: seleção − soma não inferior com margem 0,01 (mesmo método), usando no máximo 30% dos pares do CE em média.
H3: seleção − CE > 0 no agregado (Hartung–Knapp, p unilateral < 0,05).
Jev: as mesmas análises, relatadas como secundárias.
Decisão de filtrar: piloto de 20 consultas rotuladas (500 sorteios) por pipeline; relatado com arrependimento contra sempre filtrar.

## Resultado (avaliado 2026-10-17 21:05 -03, scripts/bright_eval.py)
OpenAI: H1 passa (−0,0006, HKSJ [−0,0025; 0,0013], p NI 0,01 < 0,001); H2 passa (seleção − soma +0,021 [0,005; 0,037]; 0,8% dos pares); H3 passa (+0,069 [0,046; 0,091], p = 0,0005). Jev: mesmos vereditos. Piloto de 20: 98% de acertos. Ressalva: o DM é muito melhor que o CE em todos os domínios (+0,08), então o teste sonda só um lado do hedge.

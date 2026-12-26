# Protocolo pré-registrado: coleções novas com rótulos humanos (registrado 2026-10-17 17:17 -03, antes de qualquer escore)

Coleções (nunca usadas no estudo): FiQA-2018 (en, finanças; respostas de usuários, 2,6 relevantes/consulta; 200 consultas
sorteadas com semente 0), Webis-Touché 2020 v2 (en, argumentos; julgamentos de assessores com poço do shared task; 49 consultas),
BR-TaxQA-R (pt, FAQ do IRPF da Receita Federal; relevância definida pela estrutura do FAQ, 1,7/consulta; 200 consultas sorteadas com semente 0).

Protocolo fixo (o mesmo do artigo, sem nenhuma escolha nova): BM25 com stemmer da língua, N = 30; cross-encoder bge-reranker-v2-m3;
modelos de decisão OpenAI (gpt-6-luna) e Jev 1.13, prompt "en", passagens cortadas em 4.000 caracteres; seleção com tau = 0,9 e
r = (p + g/3)/2; nDCG@10 com rótulos nativos.

Previsões (escritas depois dos escores dos modelos e ANTES de ler os rótulos; arquivo previsoes_heldout.json com SHA-256 abaixo):
P1 (decisão sem rótulos, Algoritmo 2 com k = 0): para cada pipeline (seletor OpenAI ou Jev; ordenador CE), gate sse a_hat > theta,
   a_hat = nDCG esperado sob o outro DM; theta ajustado nas 13 coleções do artigo.
P2 (hedge, modelo OpenAI): seleção >= max(CE, DM) - 0,022 em média por coleção (pior caso visto nas 13).
P3 (Delta_S): seleção >= DM sozinho - 0,005 em cada coleção.
Critério de sucesso global: P2 em todas as três coleções; P1 com arrependimento menor que sempre filtrar.

## Registro das previsões
2026-10-17 17:30 -03: previsoes_heldout.json escrito por scripts/heldout_predict.py (só escores dos modelos, nenhum rótulo lido),
SHA-256 f4e3e2d4a006280aba1de1f65a5e109d0d6bce0229877681dc2e848717eeb120. P1: filtrar nas seis pipelines.

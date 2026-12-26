"""Every prompt sent to a model. A change to any character gives a new request, which the cache does not hold."""

from typing import NamedTuple

PASSAGE_CHARACTERS = 4000


class Wording(NamedTuple):
    """The questions asked to a decision model about a query and its passages."""

    query: str
    passage: str
    candidates: str
    predicate: str
    grade: str
    levels: tuple[str, ...]
    best: str

    def about_passage(self, query: str, passage: str) -> str:
        return f"{self.query}:\n{query}\n\n{self.passage}:\n{passage[:PASSAGE_CHARACTERS]}"

    def about_list(self, query: str, passages: dict[str, str]) -> str:
        body = "\n\n".join(f"[{label}]\n{text[:PASSAGE_CHARACTERS]}" for label, text in passages.items())
        return f"{self.query}:\n{query}\n\n{self.candidates}:\n\n{body}"


ENGLISH = Wording(
    query="QUERY",
    passage="PASSAGE",
    candidates="CANDIDATES",
    predicate="Does `PASSAGE` contain the information that answers `QUERY`?",
    grade="How well does `PASSAGE` answer `QUERY`?",
    levels=(
        "Irrelevant: unrelated to the query",
        "Related: same topic, but does not answer the query",
        "Partial: answers part of the query or only implies the answer",
        "Answers: directly and fully answers the query",
    ),
    best="Which candidate passage best answers `QUERY`?",
)

PORTUGUESE = Wording(
    query="PERGUNTA",
    passage="TRECHO",
    candidates="CANDIDATOS",
    predicate="O `TRECHO` contém a informação que responde à `PERGUNTA`?",
    grade="Quão bem o `TRECHO` responde à `PERGUNTA`?",
    levels=(
        "Irrelevante: não tem relação com a pergunta",
        "Relacionado: mesmo tema, mas não responde à pergunta",
        "Parcial: responde parte da pergunta ou só sugere a resposta",
        "Responde: responde direta e completamente à pergunta",
    ),
    best="Qual trecho candidato responde melhor à `PERGUNTA`?",
)

SEARCH = Wording(
    query="QUERY",
    passage="PASSAGE",
    candidates="CANDIDATOS",  # Portuguese in an English prompt, kept because this is what was sent
    predicate="Is `PASSAGE` relevant to the search query `QUERY`?",
    grade="How relevant is `PASSAGE` to the search query `QUERY`?",
    levels=(
        "Irrelevant: unrelated to the query",
        "Marginal: mentions the subject of the query only in passing",
        "Relevant: addresses the subject of the query",
        "Highly relevant: directly and specifically about what the query asks or names",
    ),
    best="Which candidate passage is most relevant to the search query `QUERY`?",
)

SEARCH_TEN_LEVELS = SEARCH._replace(
    levels=(
        "0 - unrelated to the query",
        "1 - same broad area, different subject",
        "2 - mentions the query's subject only in passing",
        "3 - related subject, but not what the query is about",
        "4 - partly about the query's subject",
        "5 - about the query's subject, in general terms",
        "6 - about the query's subject, with some specific content",
        "7 - mostly about exactly what the query asks or names",
        "8 - directly about exactly what the query asks or names",
        "9 - directly, specifically and completely about what the query asks or names",
    )
)

# The keys are the last part of the name of the score files.
WORDINGS = {"en": ENGLISH, "pt": PORTUGUESE, "enrel": SEARCH, "enrel10": SEARCH_TEN_LEVELS}


class JudgePrompt(NamedTuple):
    template: str
    characters: int = 6000
    trimmed: bool = False

    def about(self, query: str, passage: str) -> str:
        text = passage.strip() if self.trimmed else passage
        return self.template.format(query=query, passage=text[: self.characters])


JUDGE = {
    "regulatory": JudgePrompt(
        """Você é um avaliador de relevância para um sistema de busca de normas regulatórias brasileiras.
Dada uma PERGUNTA e um TRECHO, atribua uma nota:
3 = o trecho contém a resposta direta e completa à pergunta;
2 = o trecho responde em parte, ou a resposta exige pequena inferência a partir do trecho;
1 = o trecho trata do mesmo tema, mas não responde à pergunta;
0 = o trecho não tem relação com a pergunta.
Avalie apenas o conteúdo do trecho. Responda somente com JSON: {{"nota": <0-3>, "justificativa": "<até 25 palavras>"}}

PERGUNTA:
{query}

TRECHO:
{passage}"""
    ),
    "case_law": JudgePrompt(
        """Você é um avaliador de relevância para um sistema de busca de jurisprudência do Tribunal de Contas da União.
Dada uma CONSULTA de busca e um TRECHO, atribua uma nota:
3 = o trecho trata direta e especificamente do que a consulta pede;
2 = o trecho trata do assunto da consulta, de forma menos específica;
1 = o trecho é do mesmo tema geral, mas não do assunto da consulta;
0 = o trecho não tem relação com a consulta.
Avalie apenas o conteúdo do trecho. Responda somente com JSON: {{"nota": <0-3>, "justificativa": "<até 25 palavras>"}}

CONSULTA:
{query}

TRECHO:
{passage}"""
    ),
    "search": JudgePrompt(
        """Você é um avaliador de relevância para um sistema de busca.
Dada uma CONSULTA de busca e um TRECHO, atribua uma nota:
3 = o trecho responde ou trata direta e especificamente do que a consulta pede;
2 = o trecho responde em parte ou trata do assunto da consulta de forma menos específica;
1 = o trecho é do mesmo tema geral, mas não responde nem trata do assunto da consulta;
0 = o trecho não tem relação com a consulta.
Avalie apenas o conteúdo do trecho. Responda somente com JSON: {{"nota": <0-3>, "justificativa": "<até 25 palavras>"}}

CONSULTA:
{query}

TRECHO:
{passage}"""
    ),
    "english": JudgePrompt(
        """You are a relevance assessor for a search system.
Given a QUERY and a PASSAGE, assign a grade:
3 = the passage contains the direct and complete answer to the query;
2 = the passage answers in part, or the answer requires a small inference from the passage;
1 = the passage is on the same topic but does not answer the query;
0 = the passage is unrelated to the query.
Judge only the content of the passage. Respond only with JSON: {{"nota": <0-3>, "justificativa": "<up to 25 words>"}}

QUERY:
{query}

PASSAGE:
{passage}""",
        characters=4000,
        trimmed=True,
    ),
}

LISTWISE = """Você receberá uma pergunta e {n} trechos candidatos numerados [1]..[{n}].
Ordene TODOS os trechos do mais útil para o menos útil para responder à pergunta.
Responda somente com JSON: {{"ranking": [<números dos trechos, do melhor ao pior>]}}

PERGUNTA: {query}

{passages}"""

YES_OR_NO_SYSTEM = "You answer with a single word: yes or no."
YES_OR_NO = """QUERY: {query}

PASSAGE: {passage}

Does PASSAGE contain the information that answers QUERY? Answer yes or no."""

TRANSLATION = (
    "Traduza para o português do Brasil esta consulta de um buscador, mantendo o estilo (curta, sem pontuação extra, "
    "sem explicar). Responda só com a tradução.\n\nConsulta: {query}"
)

# Instructions of Qwen3-Reranker: the first for the scores of the paper, the second is the one of its model card.
QWEN_REGULATORY = "Given a question about Brazilian regulations, retrieve passages that answer the question"
QWEN_GENERIC = "Given a web search query, retrieve relevant passages that answer the query"
QWEN_QUERY = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: {instruction}\n<Query>: {query}\n"
)
QWEN_DOCUMENT = "<Document>: {passage}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

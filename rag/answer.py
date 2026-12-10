"""Answer generation that cites clauses and refuses when they do not answer."""
import json
import os
import re
from dataclasses import dataclass

PROMPT = """Answer the question using only the policy clauses below.

Rules:
- Cite the clause ID for every fact, like [P07-3.1].
- If the clauses do not contain the answer, reply exactly: NOT_IN_DOCUMENTS
- Do not use outside knowledge about insurance. Do not guess numbers.

Return JSON: {{"answer": "...", "citations": ["P07-3.1"]}}

Clauses:
{context}

Question: {question}"""

REFUSAL = "NOT_IN_DOCUMENTS"


@dataclass
class Answer:
    text: str
    citations: list[str]
    refused: bool


def format_context(hits) -> str:
    return "\n\n".join(f"[{c.chunk_id}] {c.title} | {c.heading}\n{c.text}" for c, _ in hits)


class Answerer:
    def __init__(self, model: str | None = None, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY", "ollama"))
        self.client = client
        self.model = model or os.getenv("ANSWER_MODEL", "gpt-4o-mini")

    def answer(self, question: str, hits) -> Answer:
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": PROMPT.format(context=format_context(hits), question=question)}],
        )
        return parse(resp.choices[0].message.content, {c.chunk_id for c, _ in hits})


def parse(raw: str, allowed_ids: set[str]) -> Answer:
    try:
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except (AttributeError, json.JSONDecodeError):
        return Answer(raw.strip(), [], REFUSAL in raw)
    text = str(data.get("answer", "")).strip()
    if REFUSAL in text:
        return Answer(REFUSAL, [], True)
    # Drop citations to clauses that were never shown to the model.
    cites = [c for c in data.get("citations", []) if c in allowed_ids]
    if not cites:
        return Answer(REFUSAL, [], True)
    return Answer(text, cites, False)

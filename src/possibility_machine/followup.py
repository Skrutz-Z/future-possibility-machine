"""Follow-up bot: ask questions about one scenario, answered only from that scenario.

The bot's knowledge is exactly: the scenario (assumptions, probability, signposts),
its calculations, its agents' grounded findings and recommendations, and the
user's data. Retrieval is TF-IDF, so it runs offline. With a language model the
answer is written by the model from the retrieved passages and then checked: if
it contains numbers that are not in those passages, the bot falls back to quoting
them directly. Every answer states the scenario's probability.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import fmt
from .grounding import ungrounded_numbers
from .llm import Provider, build_provider
from .models import Evidence, Run

SYSTEM = """You answer follow-up questions about ONE future scenario for a planning team.
Use ONLY the context passages. Cite passage IDs in [brackets] after the sentences they support.
Every number you write must appear in the passages. If the passages do not answer the
question, say so plainly and suggest what data would. Start by stating how likely the scenario
is. Keep it under 150 words."""

_PROB_Q = re.compile(r"\b(likely|likelihood|probab|chance|odds|risk of)\b", re.I)
# Everyday words mapped to the vocabulary the report uses.
_EXPAND = [
    (r"\b(lose|loss|losing|lost|drop|fall|hit|cost us|impact)\b", "change shortfall horizon"),
    (r"\b(cover|afford|survive|cash|money|fund)\b", "cash cover credit financing"),
    (r"\b(worst|bad|terrible)\b", "severe stress"),
    (r"\b(avoid|prevent|stop)\b", "avoid prevent recommendation"),
    (r"\b(handle|deal with|respond)\b", "handle mitigate recommendation contingency"),
    (r"\b(watch|warning|signs?|signals?)\b", "early-warning signpost watch"),
    (r"\b(weather|rain|wet|storm)\b", "rainy_days weather rain"),
    (r"\b(profit|margin|earn)\b", "profit costs"),
]


@dataclass
class Answer:
    text: str
    citations: list[str]
    probability: float
    grounded: bool
    mode: str  # "extractive" | "model" | "model-fallback" | "no-answer"
    passages: list[dict] = field(default_factory=list)


class FollowUpBot:
    def __init__(
        self,
        run: Run,
        scenario_id: str,
        provider: str | Provider | None = None,
        top_k: int = 5,
        min_score: float = 0.1,
        confident_score: float = 0.25,
    ):
        rep = next((r for r in run.reports if r.scenario.id == scenario_id), None)
        if rep is None:
            raise ValueError(
                f"no scenario {scenario_id}; have {[r.scenario.id for r in run.reports]}"
            )
        self.report, self.scenario = rep, rep.scenario
        self.provider = build_provider(provider)
        self.top_k, self.min_score, self.confident = top_k, min_score, confident_score
        self.history: list[tuple[str, str]] = []
        sid, kid = self.scenario.id, "K" + self.scenario.id[1:]
        docs: list[tuple[str, str]] = []
        for e in run.evidence:
            if e.id.startswith((f"{sid}.", f"{kid}.", "K0.")) or e.id[0] in "DC":
                docs.append((e.id, e.text))
        for a in rep.agents:
            for i, f in enumerate(a.findings, start=1):
                docs.append((f"{a.agent}.finding{i}", f"{a.agent.title()} analysis: {f.statement}"))
        for i, r in enumerate(rep.recommendations, start=1):
            label = {
                "prevent": "To avoid it",
                "mitigate": "To handle it",
                "contingency": "If it happens",
                "monitor": "To watch",
            }.get(r.type, r.type)
            docs.append(
                (
                    f"rec{i}",
                    f"Recommendation ({label}, priority {r.priority}, from "
                    f"{', '.join(r.agents)}): {r.action}",
                )
            )
        self.docs = docs
        # Prefer this scenario's own figures and assumptions over general data.
        self.boost = np.array(
            [1.5 if i.startswith((f"{kid}.", f"{sid}.")) else 1.0 for i, _ in docs]
        )
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform([t for _, t in docs])

    @property
    def intro(self) -> str:
        s = self.scenario
        return (
            f"In {s.id} ({s.title}), which is about {fmt(s.probability * 100)}% likely "
            f"({s.probability_method})"
        )

    def retrieve(self, question: str) -> list[tuple[str, str, float]]:
        expanded = (
            question
            + " "
            + " ".join(extra for pattern, extra in _EXPAND if re.search(pattern, question, re.I))
        )
        q = self.vec.transform([expanded])
        scores = (self.matrix @ q.T).toarray().ravel() * self.boost
        order = np.argsort(-scores)[: self.top_k]
        hits = [
            (self.docs[i][0], self.docs[i][1], float(scores[i]))
            for i in order
            if scores[i] >= self.min_score
        ]
        if _PROB_Q.search(question):
            pid = f"{self.scenario.id}.probability"
            if all(h[0] != pid for h in hits):
                hits.insert(0, next((d[0], d[1], 1.0) for d in self.docs if d[0] == pid))
        return hits

    def ask(self, question: str) -> Answer:
        question = question.strip()
        p = self.scenario.probability
        if not question:
            return Answer("Ask a question about this scenario.", [], p, True, "no-answer")
        hits = self.retrieve(question)
        if not hits:
            text = (
                f"{self.intro}, I don't have data that answers that. This scenario covers "
                f"{self.scenario.title.lower()} for {', '.join(self.scenario.shocks)}; try "
                "asking about its impact, risks, recommendations or early-warning signs, or "
                "add data (a file or connector) that covers your question."
            )
            return self._done(question, Answer(text, [], p, True, "no-answer"))
        passages = [{"id": i, "text": t, "score": round(s, 3)} for i, t, s in hits]
        if self.provider.offline:
            return self._done(question, self._extractive(hits, passages))
        context = "\n".join(f"[{i}] {t}" for i, t, _ in hits)
        context = f"[{self.scenario.id}.probability] {self.intro}.\n" + context
        past = "\n".join(f"Q: {q}\nA: {a}" for q, a in self.history[-3:])
        user = (
            f"Earlier in this conversation:\n{past}\n\n" if past else ""
        ) + f"Context passages:\n{context}\n\nQuestion: {question}"
        try:
            text = self.provider.complete(SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            ans = self._extractive(hits, passages)
            ans.text += f"\n\n(The language model was unavailable: {e}.)"
            ans.mode = "model-fallback"
            return self._done(question, ans)
        sources = [Evidence(i, "", "", t) for i, t, _ in hits] + [
            Evidence("intro", "", "", self.intro)
        ]
        if ungrounded_numbers(text, sources):
            ans = self._extractive(hits, passages)
            ans.text = (
                "The model's answer included numbers I could not verify, so here are the "
                "relevant facts directly.\n\n" + ans.text
            )
            ans.mode = "model-fallback"
            return self._done(question, ans)
        cited = [i for i, _, _ in hits if f"[{i}]" in text]
        return self._done(question, Answer(text.strip(), cited, p, True, "model", passages))

    def _extractive(self, hits, passages) -> Answer:
        lines = [f"- {t} [{i}]" for i, t, _ in hits[:4]]
        if hits[0][2] >= self.confident:
            lead = f"{self.intro}, here is what the analysis says:"
        else:
            lead = (
                f"{self.intro}. I couldn't find a direct answer to that; these are the closest "
                "passages, which may not answer your question:"
            )
        text = lead + "\n" + "\n".join(lines)
        return Answer(
            text,
            [i for i, _, _ in hits[:4]],
            self.scenario.probability,
            True,
            "extractive",
            passages,
        )

    def _done(self, question: str, answer: Answer) -> Answer:
        self.history.append((question, answer.text))
        return answer

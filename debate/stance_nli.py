"""Side detection with a dedicated NLI cross-encoder (CPU, ~70M params, a few tens of ms per turn).

Asking the debate LLM itself "does this turn argue OWN or OPPONENT?" failed in practice: a small model reads
"talks about time travel and the Holocaust" as on-side, even when Ada spent ten turns arguing Basil's case.
Natural-language-inference models are trained for exactly this judgement: does a premise entail or
contradict a hypothesis? We score

    margin = [P(entail own thesis) - P(contradict own thesis)] - [P(entail opp thesis) - P(contradict opp thesis)]

on the turn's concluding sentences (where speakers state where they end up) and on the whole turn, and
combine it with the LLM's SUPPORTS/OPPOSES verdict on the resolution. The same scorer vets planned moves
before they are spoken, so the planner can no longer hand a debater the opponent's argument.
"""
from __future__ import annotations

import logging
import re

log = logging.getLogger("stance_nli")
_SPLIT = re.compile(r"(?<=[.!?])\s+")


class StanceNLI:
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-xsmall", device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device)
        self.i_con, self.i_ent = 0, 1                     # cross-encoder/nli-* convention: contradiction, entailment, neutral
        try:
            id2label = self.model.model.config.id2label   # prefer the model's own label map when available
            lab = {str(v).lower(): int(k) for k, v in id2label.items()}
            self.i_con, self.i_ent = lab.get("contradiction", 0), lab.get("entailment", 1)
        except Exception:  # noqa: BLE001
            pass

    def _support(self, premises: list[str], hyp: str) -> list[float]:
        probs = self.model.predict([(p, hyp) for p in premises], apply_softmax=True, show_progress_bar=False)
        return [float(p[self.i_ent] - p[self.i_con]) for p in probs]

    def verify(self, reference: str, claim: str) -> tuple[float, float]:
        """(max P(contradiction), max P(entailment)) of the claim over the reference's sentences."""
        sents = [s for s in _SPLIT.split(reference.strip()) if len(s.split()) >= 4][:12] or [reference[:1000]]
        probs = self.model.predict([(s, claim) for s in sents], apply_softmax=True, show_progress_bar=False)
        return max(float(p[self.i_con]) for p in probs), max(float(p[self.i_ent]) for p in probs)

    def sentence_margin(self, sentence: str, h1: str, h2: str) -> float:
        """For a single declarative sentence (e.g. an extracted conclusion): support(h1) - support(h2)."""
        a, b = self._support([sentence], h1)[0], self._support([sentence], h2)[0]
        return a - b

    def margin(self, text: str, own: str, other: str) -> float:
        """> 0 leans to `own`, < 0 leans to `other`. Weighted toward the conclusion of the text."""
        sents = [s for s in _SPLIT.split(text.strip()) if len(s.split()) >= 4]
        if not sents:
            return 0.0
        tail = " ".join(sents[-2:])
        whole = " ".join(sents)[:2000]
        own_s = self._support([tail, whole], own)
        opp_s = self._support([tail, whole], other)
        return 0.6 * (own_s[0] - opp_s[0]) + 0.4 * (own_s[1] - opp_s[1])

"""LLM-as-judge for end-to-end QA accuracy.

This is the methodology LOCOMO / LongMemEval report on: given the retrieved
context, answer the question, then have an LLM grade the answer against the gold
reference as correct/incorrect. The judge reuses HippocampAI's own provider
adapters (:class:`hippocampai.adapters.llm_base.BaseLLM`).
"""

from __future__ import annotations

import logging
import re
import string
import unicodedata
from collections import Counter
from typing import Any, Optional

from hippocampai.adapters.llm_base import BaseLLM

logger = logging.getLogger(__name__)

_ANSWER_SYSTEM = (
    "You are answering a question using ONLY the provided memory context. "
    "If the context does not contain the answer, reply exactly with 'NO ANSWER'. "
    "Be concise -- answer in a single short sentence."
)

_LOCOMO_ANSWER_SYSTEM = (
    "You are answering a question using ONLY the provided memory context. "
    "If the context does not contain the answer, reply exactly 'No information available'. "
    "Be concise -- answer in a single short sentence."
)

_JUDGE_SYSTEM = (
    "You are a strict grader. Decide whether the PREDICTED answer is correct given "
    "the GOLD reference answer. Accept paraphrases, extra detail, and different "
    "wording as long as the core facts match the gold answer. Reply with exactly "
    "one word: CORRECT or INCORRECT."
)


class LLMJudge:
    """Answer questions from context and grade them against gold answers."""

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    def answer(self, question: str, context: str) -> str:
        """Produce an answer to ``question`` using only ``context``."""
        prompt = f"Memory context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        return self.llm.generate(
            prompt=prompt, system=_ANSWER_SYSTEM, max_tokens=256, temperature=0.0
        ).strip()

    def grade(self, question: str, gold: str, predicted: str) -> bool | None:
        """Return None when no usable verdict is available."""
        if not predicted.strip():
            return None
        prompt = (
            f"Question: {question}\n"
            f"GOLD answer: {gold}\n"
            f"PREDICTED answer: {predicted}\n\n"
            "Is the predicted answer correct?"
        )
        verdict = self.llm.generate(
            prompt=prompt, system=_JUDGE_SYSTEM, max_tokens=8, temperature=0.0
        )
        normalized = verdict.strip().upper()
        if normalized not in {"CORRECT", "INCORRECT"}:
            return None
        return normalized == "CORRECT"

    def answer_and_grade(self, question: str, gold: str, context: str) -> tuple[str, bool | None]:
        """Exclude unavailable answers/grades from QA accuracy, not retrieval metrics."""
        predicted = ""
        try:
            predicted = self.answer(question, context)
            return predicted, self.grade(question, gold, predicted)
        except Exception:
            logger.warning("Evaluation provider failed; QA question left unscored")
            return predicted, None

    def answer_longmemeval(
        self, question: str, context: str, *, question_date: Optional[str] = None
    ) -> str:
        date_line = f"Question date: {question_date}\n\n" if question_date else ""
        prompt = f"Memory context:\n{context}\n\n{date_line}Question: {question}\n\nAnswer:"
        return self.llm.generate(
            prompt=prompt, system=_ANSWER_SYSTEM, max_tokens=256, temperature=0.0
        ).strip()

    def grade_longmemeval(
        self,
        category: str,
        question: str,
        gold: str,
        predicted: str,
        *,
        abstention: bool = False,
    ) -> bool | None:
        if not str(predicted).strip():
            return None
        prompt = longmemeval_judge_prompt(
            category, question, gold, predicted, abstention=abstention
        )
        verdict = self.llm.generate(
            prompt=prompt, system="", max_tokens=10, temperature=0.0
        )
        lowered = str(verdict or "").strip().lower()
        if "yes" not in lowered and "no" not in lowered:
            return None
        return "yes" in lowered

    def answer_and_score_locomo(
        self,
        question: str,
        gold: str,
        context: str,
        *,
        category: str | int = "",
    ) -> tuple[str, float | None]:
        """Answer with a LoCoMo-compatible abstention phrase and score with official F1 rules."""
        predicted = ""
        try:
            prompt = f"Memory context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
            predicted = self.llm.generate(
                prompt=prompt, system=_LOCOMO_ANSWER_SYSTEM, max_tokens=256, temperature=0.0
            ).strip()
            return predicted, score_locomo_answer(predicted, gold, category)
        except Exception:
            logger.warning("LoCoMo provider failed; QA question left unscored")
            return predicted, None

    def answer_and_grade_longmemeval(
        self,
        category: str,
        question: str,
        gold: str,
        context: str,
        *,
        abstention: bool = False,
        question_date: Optional[str] = None,
    ) -> tuple[str, bool | None]:
        predicted = ""
        try:
            predicted = self.answer_longmemeval(
                question, context, question_date=question_date
            )
            return predicted, self.grade_longmemeval(
                category, question, gold, predicted, abstention=abstention
            )
        except Exception:
            logger.warning("LongMemEval provider failed; QA question left unscored")
            return predicted, None




# ---------------------------------------------------------------------------
# LongMemEval official answer-check prompts (Wu et al., ICLR 2025)
# ---------------------------------------------------------------------------

_LME_JUDGE_TEMPLATES = {
    "single-session-user": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response is equivalent to the correct answer or contains "
        "all the intermediate steps to get the correct answer, you should also answer "
        "yes. If the response only contains a subset of the information required by "
        "the answer, answer no.\n\nQuestion: {question}\n\nCorrect Answer: {answer}"
        "\n\nModel Response: {response}\n\nIs the model response correct? Answer yes "
        "or no only."
    ),
    "single-session-assistant": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response is equivalent to the correct answer or contains "
        "all the intermediate steps to get the correct answer, you should also answer "
        "yes. If the response only contains a subset of the information required by "
        "the answer, answer no.\n\nQuestion: {question}\n\nCorrect Answer: {answer}"
        "\n\nModel Response: {response}\n\nIs the model response correct? Answer yes "
        "or no only."
    ),
    "multi-session": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response is equivalent to the correct answer or contains "
        "all the intermediate steps to get the correct answer, you should also answer "
        "yes. If the response only contains a subset of the information required by "
        "the answer, answer no.\n\nQuestion: {question}\n\nCorrect Answer: {answer}"
        "\n\nModel Response: {response}\n\nIs the model response correct? Answer yes "
        "or no only."
    ),
    "temporal-reasoning": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response is equivalent to the correct answer or contains "
        "all the intermediate steps to get the correct answer, you should also answer "
        "yes. If the response only contains a subset of the information required by "
        "the answer, answer no. In addition, do not penalize off-by-one errors for "
        "the number of days. If the question asks for the number of days/weeks/months, "
        "etc., and the model makes off-by-one errors (e.g., predicting 19 days when "
        "the answer is 18), the model's response is still correct.\n\nQuestion: "
        "{question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\nIs "
        "the model response correct? Answer yes or no only."
    ),
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response contains some previous information along with an "
        "updated answer, the response should be considered as correct as long as the "
        "updated answer is the required answer.\n\nQuestion: {question}\n\nCorrect "
        "Answer: {answer}\n\nModel Response: {response}\n\nIs the model response "
        "correct? Answer yes or no only."
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and "
        "a response from a model. Please answer yes if the response satisfies the "
        "desired response. Otherwise, answer no. The model does not need to reflect "
        "all the points in the rubric. The response is correct as long as it recalls "
        "and utilizes the user's personal information correctly.\n\nQuestion: "
        "{question}\n\nRubric: {answer}\n\nModel Response: {response}\n\nIs the "
        "model response correct? Answer yes or no only."
    ),
}
_LME_ABSTENTION_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from "
    "a model. Please answer yes if the model correctly identifies the question as "
    "unanswerable. The model could say that the information is incomplete, or some "
    "other information is given but the asked information is not.\n\nQuestion: "
    "{question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\nDoes "
    "the model correctly identify the question as unanswerable? Answer yes or no only."
)


def longmemeval_judge_prompt(
    category: str,
    question: str,
    answer: str,
    response: str,
    *,
    abstention: bool = False,
) -> str:
    """Official LongMemEval task-aware judge prompt."""
    if abstention:
        return _LME_ABSTENTION_TEMPLATE.format(
            question=question, answer=answer, response=response
        )
    template = _LME_JUDGE_TEMPLATES.get(category, _LME_JUDGE_TEMPLATES["multi-session"])
    return template.format(question=question, answer=answer, response=response)


# ---------------------------------------------------------------------------
# LoCoMo deterministic answer scoring (Maharana et al., ACL 2024)
# ---------------------------------------------------------------------------


def _simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", unicodedata.normalize("NFD", text or ""), flags=re.UNICODE)


def normalize_answer(text: str) -> str:
    """LoCoMo official normalization: lower, drop punctuation/articles, collapse whitespace."""
    value = str(text).replace(",", "").lower()
    value = re.sub(r"\b(a|an|the|and)\b", " ", value)
    value = "".join(ch for ch in value if ch not in string.punctuation)
    return " ".join(value.split())


def _stem_token(token: str) -> str:
    try:
        from nltk.stem import PorterStemmer  # type: ignore[import-not-found]

        return str(PorterStemmer().stem(token))
    except Exception:  # noqa: BLE001 - optional dependency fallback
        return _fallback_stem(token)


def _fallback_stem(token: str) -> str:
    """Small deterministic suffix stemmer used when NLTK is unavailable."""
    word = token
    for suffix, replacement in (
        ("ational", "ate"),
        ("tional", "tion"),
        ("ization", "ize"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("ement", ""),
        ("ment", ""),
        ("ness", ""),
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ers", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)] + replacement
            break
    return word


def locomo_scorer_mode() -> str:
    try:
        import nltk  # noqa: F401
        from nltk.stem import PorterStemmer  # noqa: F401

        return "nltk_porter"
    except Exception:  # noqa: BLE001
        return "fallback_suffix"


def locomo_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = [_stem_token(token) for token in normalize_answer(prediction).split()]
    gold_tokens = [_stem_token(token) for token in normalize_answer(ground_truth).split()]
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def locomo_multi_f1(prediction: str, ground_truth: str) -> float:
    predictions = [part.strip() for part in prediction.split(",") if part.strip()]
    gold_parts = [part.strip() for part in ground_truth.split(",") if part.strip()]
    if not predictions or not gold_parts:
        return 0.0
    scores = [max(locomo_f1_score(pred, gold) for pred in predictions) for gold in gold_parts]
    return sum(scores) / len(scores)


def score_locomo_answer(predicted: str, gold: str, category: str | int) -> float:
    """Official LoCoMo category-specific deterministic F1/flags score."""
    category_key = str(category)
    key = {
        "multi_hop": "1",
        "temporal": "2",
        "open_domain": "3",
        "single_hop": "4",
        "adversarial": "5",
    }.get(category_key, category_key)
    if key == "1":
        return locomo_multi_f1(predicted, gold)
    if key in {"2", "3", "4"}:
        answer = str(gold).split(";")[0].strip() if key == "3" else str(gold)
        return locomo_f1_score(predicted, answer)
    if key == "5":
        lowered = (predicted or "").lower()
        return 1.0 if ("no information available" in lowered or "not mentioned" in lowered) else 0.0
    return locomo_f1_score(predicted, gold)


def _verdict_is_yes(verdict: Any) -> bool:
    lowered = str(verdict or "").strip().lower()
    if "yes" in lowered:
        return True
    if "no" in lowered:
        return False
    return False


def build_default_judge(llm: Optional[BaseLLM]) -> Optional[LLMJudge]:
    """Wrap an LLM in a judge, or return None when no LLM is configured."""
    return LLMJudge(llm) if llm is not None else None

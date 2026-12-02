# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dependency-light answer parsers and scorers for the understanding benchmarks.

Adapted from the lmms-eval task utilities and VLMEvalKit answer-extraction
conventions.
"""

from __future__ import annotations

import ast
import re
import string
from collections import defaultdict
from typing import Any


def chartqa_relaxed_correct(
    prediction: str,
    target: str,
    max_relative_change: float = 0.05,
) -> bool:
    """Match lmms-eval's ChartQA relaxed accuracy."""

    def to_float(text: str) -> float | None:
        try:
            if text.endswith("%"):
                return float(text.rstrip("%")) / 100.0
            return float(text)
        except ValueError:
            return None

    predicted = to_float(prediction.strip())
    expected = to_float(target.strip())
    if predicted is not None and expected:
        return abs(predicted - expected) / abs(expected) <= max_relative_change
    return prediction.strip().lower() == target.strip().lower()


def _fold_fullwidth_ascii(text: str) -> str:
    # Fullwidth forms U+FF01..U+FF5E map to ASCII 0x21..0x7E; the ideographic
    # space U+3000 maps to a plain space.
    return "".join(
        (
            chr(ord(char) - 0xFEE0)
            if 0xFF01 <= ord(char) <= 0xFF5E
            else " " if char == "\u3000" else char
        )
        for char in text
    )


def ocrbench_correct(prediction: str, answers: Any, dataset: str) -> bool:
    """Match OCRBench's reference-containment scoring."""

    predicted = prediction.strip()
    references = answers if isinstance(answers, list) else [answers]
    for answer in references:
        if dataset == "HME100k":
            reference = str(answer).strip().replace("\n", " ").replace(" ", "")
            candidate = predicted.replace("\n", " ").replace(" ", "")
        else:
            reference = (
                _fold_fullwidth_ascii(str(answer)).lower().strip().replace("\n", " ")
            )
            candidate = (
                _fold_fullwidth_ascii(predicted).lower().strip().replace("\n", " ")
            )
        if reference in candidate:
            return True
    return False


def extract_choice_letter(
    prediction: str,
    choices: list[str] | tuple[str, ...],
) -> str | None:
    """Extract an MCQ choice using VLMEvalKit-compatible conventions.

    Accepts JSON-style ``answer`` fields, ``Answer: B``, ``Option B`` and a
    terminal standalone letter. Text before a closing think tag, if any, is
    ignored.
    """

    response = str(prediction).rsplit("</think>", 1)[-1].strip()
    if not response:
        return None
    normalized_choices = tuple(str(choice).upper() for choice in choices)
    choice_class = re.escape("".join(normalized_choices))
    patterns = (
        rf'["\']?answer["\']?\s*[:=]\s*["\']?([{choice_class}])\b',
        rf"\bthe\s+(?:correct\s+)?answer\s+is\s*\(?([{choice_class}])\)?\b",
        rf"\banswer\s*:\s*\(?([{choice_class}])\)?\b",
        rf"(?m)^\s*\(?([{choice_class}])\)?[\s\.,:;!]*$",
        rf"\boption\s*\(?([{choice_class}])\)?\b",
    )
    for pattern in patterns:
        matches = re.findall(pattern, response, flags=re.IGNORECASE)
        if matches:
            candidate = matches[-1].upper()
            return candidate if candidate in normalized_choices else None

    # VLMEvalKit's can_infer path favors a late explicit option token when the
    # response contains free-form reasoning but no structured answer field.
    tokens = re.findall(
        rf"(?<![A-Za-z])([{choice_class}])(?![A-Za-z])",
        response,
        flags=re.IGNORECASE,
    )
    if tokens:
        candidate = tokens[-1].upper()
        return candidate if candidate in normalized_choices else None
    return None


def mmstar_exact_match(prediction: str, target: str) -> bool:
    """MMStar answer extraction compatible with VLMEvalKit output."""

    answer = str(target).upper().replace("\n", " ").strip()
    return extract_choice_letter(prediction, ("A", "B", "C", "D")) == answer


def normalize_exact_match(value: Any) -> str:
    """Lowercase, drop ASCII punctuation, strip (GQA and RealWorldQA exact match)."""
    return (
        str(value).lower().translate(str.maketrans("", "", string.punctuation)).strip()
    )


def parse_mme_answer(prediction: str) -> str:
    answer = prediction.lower().strip().replace(".", "")
    if answer in {"yes", "no"}:
        return answer
    if answer == "y":
        return "yes"
    if answer == "n":
        return "no"
    prefix = answer[:4]
    if "yes" in prefix:
        return "yes"
    if "no" in prefix:
        return "no"
    return "other"


def mme_perception_aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """MME score: per category 100*(acc + acc+) over question pairs, summed."""
    category_to_questions: dict[str, dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        category_to_questions[record["category"]][record["id"]].append(
            bool(record["correct"])
        )
    category_scores = {}
    for category, questions in category_to_questions.items():
        scores = []
        for pair in questions.values():
            if len(pair) != 2:
                raise ValueError(
                    f"MME question pair is incomplete in {category}: {len(pair)}"
                )
            scores.append(100.0 * (sum(pair) / 2.0 + float(all(pair))))
        category_scores[category] = sum(scores) / len(scores)
    return {
        "metric": "mme_perception_score",
        "value": sum(category_scores.values()),
        "category_scores": category_scores,
        "num_examples": len(records),
    }


NUMBER_WORDS_TO_DIGITS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def filter_realworldqa_prediction(prediction: str, question: str) -> str:
    """Mirror RealWorldQA's NumberWordsToDigits + choice-regex filters."""

    response = str(prediction).rsplit("</think>", 1)[-1].strip()
    json_answers = re.findall(
        r'["\']?answer["\']?\s*:\s*["\']?([^"\'\n}]+)',
        response,
        re.I,
    )
    if json_answers:
        return json_answers[-1].strip()
    response = NUMBER_WORDS_TO_DIGITS.get(response.lower(), response)
    choices = re.findall(r"(?m)^([A-Z])\.\s+([^\n]*)", question)
    if not choices:
        return response

    cleaned = re.sub(r"[^\w\s]", "", response).strip()
    text_to_choice = {text.strip(): choice for choice, text in choices}
    matches = [text for text in text_to_choice if text and text in cleaned]
    if matches:
        # The upstream filter's alternation follows question order and returns
        # the first matching option text.
        return text_to_choice[matches[0]]
    return cleaned


def parse_ai2d_prediction(prediction: str) -> str:
    # lmms-eval MultiChoiceRegexFilter: a leading "B. explanation" becomes B;
    # any other text is kept as is.
    match = re.match(r"^\s*([A-Z])\.", prediction)
    return match.group(1) if match else prediction.strip()


def mmmu_choice_info(options: list[str]) -> tuple[dict[str, str], list[str]]:
    choices = [chr(ord("A") + index) for index in range(len(options))]
    return dict(zip(choices, options)), choices


def parse_mmmu_choice(
    response: str,
    all_choices: list[str],
    index_to_answer: dict[str, str],
) -> str:
    extracted = extract_choice_letter(response, tuple(all_choices))
    if extracted is not None:
        return extracted
    for character in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(character)
    response = f" {response} "
    candidates = [choice for choice in all_choices if f"({choice})" in response]
    bracketed = bool(candidates)
    indexed = True
    if not candidates:
        candidates = [choice for choice in all_choices if f"{choice} " in response]
    if not candidates:
        candidates = [choice for choice in all_choices if f"{choice}." in response]
    if not candidates and len(response.split()) > 5:
        candidates = [
            choice
            for choice, answer in index_to_answer.items()
            if answer.lower() in response.lower()
        ]
        indexed = False
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]
    if indexed:

        def needle(choice: str) -> str:
            return f"({choice})" if bracketed else f" {choice} "

        return max(candidates, key=lambda choice: response.rfind(needle(choice)))
    return max(
        candidates,
        key=lambda choice: response.lower().rfind(index_to_answer[choice].lower()),
    )


def _extract_numbers(value: str) -> list[str]:
    return (
        re.findall(r"-?\b\d{1,3}(?:,\d{3})+\b", value)
        + re.findall(r"-?\d+(?:\.\d+)?[eE][+-]?\d+", value)
        + re.findall(r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])", value)
    )


def _normalize_mmmu(value: Any) -> list[str | float]:
    value = str(value).strip()
    try:
        return [round(float(value.replace(",", "")), 2)]
    except ValueError:
        value = value.lower()
        return [f" {value}", f"{value} "] if len(value) == 1 else [value]


def parse_mmmu_open(response: str) -> list[str | float]:
    response = response.strip().strip(".").lower()
    pieces = re.split(r"\.\s(?=[A-Z])|\n", response)
    indicators = [
        "could be ",
        "so ",
        "is ",
        "thus ",
        "therefore ",
        "final ",
        "answer ",
        "result ",
    ]
    key_responses: list[str] = []
    for index, piece in enumerate(pieces):
        active_indicators = indicators + (["="] if index == len(pieces) - 1 else [])
        tails = [
            piece.split(indicator)[-1].strip()
            for indicator in active_indicators
            if indicator in piece
        ]
        if tails:
            shortest = min(tails, key=len)
            if shortest not in {":", ",", ".", "!", "?", ";", "'"}:
                key_responses.append(shortest)
    if not key_responses:
        key_responses = [response]
    candidates: list[str | float] = []
    for candidate in key_responses:
        for item in [candidate, *_extract_numbers(candidate)]:
            candidates.extend(_normalize_mmmu(item))
    return list(set(candidates))


def score_mmmu(doc: dict[str, Any], prediction: str) -> tuple[Any, bool]:
    if doc["question_type"] == "multiple-choice":
        options = ast.literal_eval(doc["options"])
        index_to_answer, all_choices = mmmu_choice_info(options)
        parsed = parse_mmmu_choice(prediction, all_choices, index_to_answer)
        return parsed, parsed == doc["answer"]
    parsed = parse_mmmu_open(prediction)
    raw_gold: Any = doc["answer"]
    if isinstance(raw_gold, str) and raw_gold.strip().startswith("["):
        try:
            literal_gold = ast.literal_eval(raw_gold)
            if isinstance(literal_gold, list):
                raw_gold = literal_gold
        except (SyntaxError, ValueError):
            pass
    gold: list[str | float] = []
    for answer in raw_gold if isinstance(raw_gold, list) else [raw_gold]:
        gold.extend(_normalize_mmmu(answer))
    correct = False
    for candidate in parsed:
        if isinstance(candidate, str):
            correct = any(
                isinstance(answer, str) and answer in candidate for answer in gold
            )
        else:
            correct = candidate in gold
        if correct:
            break
    return parsed, correct

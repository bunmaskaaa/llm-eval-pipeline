"""
LLM Evaluation Engine
Scores LLM responses on: Faithfulness, Answer Relevance, Latency
Uses Claude as the judge model (LLM-as-a-judge pattern).
"""

import time
import json
import os
from dataclasses import dataclass, asdict
from typing import Optional
from anthropic import Anthropic

client = Anthropic()
JUDGE_MODEL = "claude-sonnet-4-20250514"
ANSWER_MODEL = "claude-haiku-4-5-20251001"  # cheaper model being evaluated


@dataclass
class EvalResult:
    question: str
    context: str
    answer: str
    faithfulness: float
    relevance: float
    faithfulness_reason: str
    relevance_reason: str
    latency_ms: int
    passed: bool
    overall: float


def generate_answer(context: str, question: str) -> tuple[str, int]:
    """Generate an answer using the model under test. Returns (answer, latency_ms)."""
    t0 = time.time()
    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=512,
        system="You are a helpful assistant. Answer the question using ONLY the provided context. Do not add information not in the context.",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    latency_ms = int((time.time() - t0) * 1000)
    return response.content[0].text, latency_ms


def score_response(context: str, question: str, answer: str) -> dict:
    """Use Claude as judge to score faithfulness and relevance."""
    prompt = f"""You are an LLM evaluator. Score the following on a scale from 0.0 to 1.0.

FAITHFULNESS: Does the answer contain ONLY facts from the context? 
- 1.0 = every claim is grounded in the context
- 0.0 = answer contains hallucinated facts not in the context

ANSWER RELEVANCE: Does the answer directly address the question?
- 1.0 = fully answers the question
- 0.0 = completely off-topic

Context:
{context}

Question:
{question}

Answer:
{answer}

Respond ONLY with valid JSON (no markdown, no explanation):
{{"faithfulness": 0.0, "relevance": 0.0, "faithfulness_reason": "one sentence", "relevance_reason": "one sentence"}}"""

    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    return json.loads(raw)


def run_eval(
    context: str,
    question: str,
    faith_threshold: float = 0.7,
    relevance_threshold: float = 0.7,
    latency_threshold_ms: int = 4000,
) -> EvalResult:
    """Run a single eval: generate answer, score it, return EvalResult."""
    answer, latency_ms = generate_answer(context, question)
    scores = score_response(context, question, answer)

    faith = max(0.0, min(1.0, float(scores["faithfulness"])))
    rel = max(0.0, min(1.0, float(scores["relevance"])))
    overall = round((faith + rel) / 2, 3)
    passed = faith >= faith_threshold and rel >= relevance_threshold and latency_ms <= latency_threshold_ms

    return EvalResult(
        question=question,
        context=context,
        answer=answer,
        faithfulness=round(faith, 3),
        relevance=round(rel, 3),
        faithfulness_reason=scores.get("faithfulness_reason", ""),
        relevance_reason=scores.get("relevance_reason", ""),
        latency_ms=latency_ms,
        passed=passed,
        overall=overall,
    )


def run_batch(test_cases: list[dict], **thresholds) -> list[EvalResult]:
    """Run eval on a list of {context, question} dicts."""
    results = []
    for i, tc in enumerate(test_cases):
        print(f"  Running case {i+1}/{len(test_cases)}: {tc['question'][:60]}...")
        result = run_eval(tc["context"], tc["question"], **thresholds)
        results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"    [{status}] F={result.faithfulness:.2f} R={result.relevance:.2f} L={result.latency_ms}ms")
    return results


def summarize(results: list[EvalResult]) -> dict:
    n = len(results)
    return {
        "total": n,
        "passed": sum(r.passed for r in results),
        "pass_rate": round(sum(r.passed for r in results) / n, 3),
        "avg_faithfulness": round(sum(r.faithfulness for r in results) / n, 3),
        "avg_relevance": round(sum(r.relevance for r in results) / n, 3),
        "avg_latency_ms": int(sum(r.latency_ms for r in results) / n),
        "avg_overall": round(sum(r.overall for r in results) / n, 3),
    }

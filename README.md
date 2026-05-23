# LLM Eval Pipeline

Production-grade evaluation harness for LLM/RAG systems. Uses **LLM-as-a-judge** (Claude) to score responses on Faithfulness, Answer Relevance, and Latency — with SQLite-backed history, regression detection, and a Streamlit dashboard.

## Architecture

```
User Question + Context
        │
        ▼
┌──────────────────┐
│  Answer Model    │  claude-haiku (model under test)
│  (generates)     │
└────────┬─────────┘
         │ answer + latency_ms
         ▼
┌──────────────────┐
│  Judge Model     │  claude-sonnet (scores faithfulness + relevance)
│  (evaluates)     │
└────────┬─────────┘
         │ EvalResult
         ▼
┌──────────────────┐
│  SQLite store    │  persistent history + regression detection
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Streamlit UI    │  dashboard + trend charts
└──────────────────┘
```

## Metrics

| Metric | What it measures | Pass threshold (default) |
|---|---|---|
| **Faithfulness** | Are all claims grounded in the context? | ≥ 0.70 |
| **Answer Relevance** | Does the answer address the question? | ≥ 0.70 |
| **Latency** | Time to first token + generation | ≤ 4000ms |
| **Overall** | Mean of faithfulness + relevance | — |

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/llm-eval-pipeline
cd llm-eval-pipeline
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

## Usage

### Streamlit dashboard
```bash
streamlit run dashboard.py
```

### CLI batch eval
```bash
python run_eval.py --input data/test_cases.json
# with custom thresholds:
python run_eval.py --input data/test_cases.json --faith-threshold 0.8 --lat-threshold 3000
```

### Python API
```python
from eval_engine import run_eval, run_batch, summarize

result = run_eval(
    context="Metformin is used for type 2 diabetes...",
    question="What is Metformin used for?",
    faith_threshold=0.7,
    relevance_threshold=0.7,
    latency_threshold_ms=4000,
)
print(result.faithfulness, result.relevance, result.passed)

# batch
results = run_batch(test_cases)
print(summarize(results))
```

## Test case format (JSON)

```json
[
  {
    "context": "Retrieved chunk from your RAG system...",
    "question": "User question..."
  }
]
```

## Tech stack

- **Anthropic Claude** — answer generation (Haiku) + LLM-as-a-judge scoring (Sonnet)
- **Streamlit** — interactive dashboard
- **SQLite** — persistent eval history
- **Pandas** — result aggregation and trend charts

## Resume talking points

- Implemented LLM-as-a-judge eval pattern — separate judge model scores faithfulness and answer relevance independently
- Built regression detection: flags >10% metric drop vs previous run
- Persistent SQLite history enables longitudinal tracking across prompt/model changes
- Supports both interactive (Streamlit) and automated CI/CD (CLI) workflows

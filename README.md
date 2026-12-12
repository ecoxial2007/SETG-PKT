# SETG-PKT

## Setup

- Python 3.12; PyTorch 2.6.0.
- Install dependencies:

```text
python -m pip install -r requirements.txt
```

## Configuration

- Copy `.env.example` to `.env`.
- Fill in `DEEPSEEK_API_KEY` and `DEEPSEEK_BASE_URL`.
- Use an HTTPS API root; `/chat/completions` is appended automatically.
- Default model: `deepseek-flash`.

## Encoders

- [**CodeBERT**](https://huggingface.co/microsoft/codebert-base)
- [**BGE**](https://huggingface.co/BAAI/bge-base-zh-v1.5)

## Data

- Format: UTF-8 JSONL, one submission per line.
- Required: `student_id`, `problem_id`, `order`, `language`, `code`, `problem_text`, `judge_status`, `correct`.
- `order`: chronological integer within each student; `correct`: 0 or 1.
- Accepted status: `Correct`, `Accepted`, or `AC`.
- Optional: `feedback`, `knowledge_context`.
- Split: JSON mapping students to `train`, `validation`, or `test`.
- Synthetic examples: `examples/toy.jsonl`, `examples/toy_split.json`.

## Run

```text
python run.py --data examples/toy.jsonl --split examples/toy_split.json --profile pta --output runs/toy --seeds 42 --epochs 2
```

- Profiles: `pta`, `codeworkout`, `helpdkt`.
- Stages: `all` (default), `diagnose`, `encode`, `train`.
- CPU: `--device cpu`.

## Test

- Offline check with synthetic data and mocked API responses:

```text
python smoke_test.py
```

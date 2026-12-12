# SETG-PKT

A compact end-to-end implementation of Semantic Error Transition Graph-based Programming Knowledge Tracing.

## Setup

Python 3.12 is recommended. Install a suitable PyTorch 2.6.0 build for your CPU or CUDA environment, then install the dependencies:

```text
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own credentials. `DEEPSEEK_BASE_URL` must be the HTTPS root of an OpenAI-compatible chat-completions API, including its version prefix when required. The program appends `/chat/completions`. The model defaults to `deepseek-flash`; use the identifier supplied by your service. No endpoint or key is bundled.

## Input

Use a UTF-8 JSONL file with one submission per line. Required fields are `student_id`, `problem_id`, `order`, `language`, `code`, `problem_text`, `judge_status`, and `correct`. Use anonymous student identifiers. `order` is an integer giving the complete chronological order within a student, including switches between problems. `correct` is the integer 0 or 1. Accepted submissions use `Correct`, `Accepted`, or `AC` as their status. `feedback` and `knowledge_context` are optional strings. Include actual compiler or judge feedback when available. For Python without supplied feedback, only a local syntax check is performed.

`examples/toy.jsonl` is synthetic and tests the input format. It is not a research dataset. Do not mix datasets into one training run.

An optional split file is a JSON object mapping each original anonymous `student_id` to `train`, `validation`, or `test`. Supply the fixed original split for numerical reproduction. Without it, the program uses a deterministic student-disjoint random split: 70/10/20 for PTA and 70/15/15 for CodeWorkout and HELP-DKT, with integer rounding. Every submission is retained, including single-submission students for graph construction and split statistics; next-submission prediction requires at least two submissions.

## Run

```text
python run.py --data examples/toy.jsonl --split examples/toy_split.json --profile pta --output runs/toy --seeds 42 --epochs 2
python run.py --data data/pta.jsonl --split data/pta_split.json --profile pta --output runs/pta
python run.py --data data/codeworkout.jsonl --split data/codeworkout_split.json --profile codeworkout --output runs/codeworkout
python run.py --data data/helpdkt.jsonl --split data/helpdkt_split.json --profile helpdkt --output runs/helpdkt
```

The default seeds are 42, 123, 2026, 3407, and 777. Add `--device cpu` for CPU execution. The first execution downloads the frozen encoders and makes billable diagnosis API calls. To run the stages separately, use `--stage diagnose`, then `--stage encode`, then `--stage train` with the same input and output directory. Diagnosis responses are cached individually so interrupted requests can resume. Training alone does not require API credentials or network access once features exist.

The pretrained encoders are `microsoft/codebert-base` with masked mean pooling and `BAAI/bge-base-zh-v1.5` with normalized CLS pooling. Both use a maximum of 512 tokens; longer inputs are truncated only for embedding. LLM diagnosis receives the complete current code and available context. Root-cause explanations are requested in Chinese for the Chinese BGE encoder. Encoder identifiers can be replaced by local model directories using `--code-encoder` and `--cause-encoder`.

## Method

The 27-category order is defined in `TYPES`; the corresponding IDs in `graph.json` are 1-based list positions. Unknown is 26 and Correct is 27. Tensor indices are zero-based. Only current language, code, problem context, judge status, feedback, and knowledge context are sent to the diagnosis API. Student identifiers, split membership, future code, and future outcomes are not sent.

Graph counts connect successive submissions by the same training student on the same problem. The directed PPMI matrix uses additive smoothing 0.5 over all 27 by 27 cells, followed by self-loops and the row-degree normalization in the method equations. Smoothing is also applied to unobserved pairs. Reliability-weighted, normalized root-cause prototypes use confidence, uncertainty reduction 0.5, and minimum weight 0.05. Empty training categories have zero prototypes. All graph statistics and prototypes are fixed before validation or testing. Problem and judge-status vocabularies are built from training students, with unseen values mapped to index zero.

The graph module uses propagation mixing 0.5, a submission-level residual scaled by 0.25, layer normalization, and a learned feature-wise reliability gate. The LSTM uses each student's complete ordered history, including problem switches, to predict the next submission without its code. It uses a separate history for each student. Padded positions do not contribute to the loss. The training objective is focal binary cross-entropy with gamma 2 and a positive weight computed from training prediction targets only. AdamW uses weight decay 0.0001; learning rates, dimensions, dropout, and maximum epochs follow the selected dataset profile. Gradient norms are clipped to 5.

Checkpoints are selected by validation AP, falling back to validation loss if validation has no positives. Early stopping uses patience 10. The classification threshold maximizes validation F1 over 0.05 to 0.95 in steps of 0.005; ties choose the smallest threshold. Test predictions are evaluated only after checkpoint and threshold selection.

## Outputs

Each run writes cached diagnoses, frozen embeddings, an anonymized split summary, a 27-dimensional graph, one checkpoint and test prediction file per seed, and `metrics.json`. AP, ROC-AUC, F1, and MCC are reported on a 0 to 1 scale. The summary uses population standard deviations across seeds. AP is null when there are no positives; ROC-AUC is null when a class is absent. Undefined F1 or MCC is zero.

This implementation follows the method equations and supplies a runnable minimal pipeline. Reproducing an existing numerical table additionally requires the exact original datasets, fixed split files, diagnosis outputs, encoder snapshots, and experimental configurations. Newly generated diagnoses can differ across service versions. No trained weights, benchmark predictions, or real student data are included.

## Offline check

```text
python smoke_test.py
```

This check uses synthetic submissions, a locally initialized tiny encoder, and mocked diagnosis responses. It requires the installed dependencies but makes no API calls or model downloads. It exercises diagnosis caching, actual tokenization and encoding, graph construction, training, checkpoint loading, validation thresholding, and evaluation. It also checks reproducibility, training-only graph construction, and isolation from target-submission code. Its predictions are test artifacts, not benchmark results.

## Anonymous package

The source contains no comments or docstrings. Credentials, local outputs, environment folders, and Git metadata are excluded from the submission archive. Do not add `.env`, real student records, generated diagnoses, or training artifacts to an anonymous source package without reviewing their contents. The archive contains only the source, dependency list, blank environment template, this README, and synthetic input examples.

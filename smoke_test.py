import copy
import io
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

import run


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    calls = []

    def response(request, timeout):
        message = json.loads(request.data)
        current = json.loads(message["messages"][1]["content"])
        assert set(current) == {"language", "code", "problem_text", "judge_status", "feedback", "knowledge_context"}
        assert message["model"] == "deepseek-flash"
        calls.append(current)
        result = dict(error_subtype="correct" if current["judge_status"] == "Correct" else "wrong_formula",
                      root_cause="提交已通过评测。" if current["judge_status"] == "Correct" else "奇偶判断中的算术或逻辑表达式不符合题意。",
                      confidence=0.9, uncertain=False)
        return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=json.dumps(result, ensure_ascii=False)))])).encode())

    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        encoder = temporary / "encoder"
        encoder.mkdir()
        vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "int", "return", "number", "(", ")", "{", "}", ";", "/", "%", "2", "0", "1", "=", "!", "."]
        (encoder / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
        BertTokenizerFast(vocab_file=str(encoder / "vocab.txt"), do_lower_case=False).save_pretrained(encoder)
        BertModel(BertConfig(vocab_size=len(vocabulary), hidden_size=24, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=32)).save_pretrained(encoder)
        output = temporary / "run"
        arguments = ["--data", str(root / "examples/toy.jsonl"), "--split", str(root / "examples/toy_split.json"),
                     "--output", str(output), "--code-encoder", str(encoder), "--cause-encoder", str(encoder),
                     "--seeds", "42", "--epochs", "2", "--device", "cpu", "--env", str(temporary / "absent.env")]
        environment = dict(DEEPSEEK_API_KEY="offline-test", DEEPSEEK_BASE_URL="https://example.invalid/v1", DEEPSEEK_MODEL="deepseek-flash")
        with patch.dict(os.environ, environment), patch.object(run.urllib.request, "urlopen", side_effect=response):
            run.main(arguments)
        assert len(calls) == 3
        first = json.loads((output / "metrics.json").read_text())
        with patch.dict(os.environ, dict(DEEPSEEK_API_KEY="", DEEPSEEK_BASE_URL="")):
            with patch.object(run.urllib.request, "urlopen", side_effect=AssertionError("Unexpected API access")):
                run.main(arguments + ["--stage", "train"])
        assert first == json.loads((output / "metrics.json").read_text())
        rows = run.read_data(root / "examples/toy.jsonl")
        split, sequences = run.split_students(rows, root / "examples/toy_split.json", [0.7, 0.1], 42)
        diagnoses = json.loads((output / "diagnoses.json").read_text())["values"]
        features = torch.load(output / "features.pt", weights_only=True)
        graph = run.graph_data(rows, diagnoses, features["cause"], split)
        changed_causes = features["cause"].clone()
        changed_diagnoses = copy.deepcopy(diagnoses)
        for i, row in enumerate(rows):
            if split[row["student_id"]] != "train":
                changed_causes[i] = 100
                changed_diagnoses[i]["error_subtype"] = "unknown"
        changed_graph = run.graph_data(rows, changed_diagnoses, changed_causes, split)
        assert all(torch.equal(a, b) for a, b in zip(graph, changed_graph))
        assert int(graph[2].sum()) == 16
        saved = torch.load(output / "seed_42.pt", weights_only=True)
        model = run.SETGPKT(24, 24, len(saved["problems"]) + 1, len(saved["statuses"]) + 1,
                            graph[0], graph[1], saved["config"])
        model.load_state_dict(saved["state"])
        before = run.evaluate(model, run.batches(sequences["test"], features, rows, saved["problems"], saved["statuses"], 32, False), "cpu", 1)[1]
        for history in sequences["test"]:
            features["code"][history[-1]] = 100
            features["cause"][history[-1]] = 100
            features["kind"][history[-1]] = 0
        after = run.evaluate(model, run.batches(sequences["test"], features, rows, saved["problems"], saved["statuses"], 32, False), "cpu", 1)[1]
        assert before == after
        assert run.metrics([0, 1], [0.5, 0.5])["ap"] == 0.5
        assert run.metrics([0, 1], [0.5, 0.5])["roc_auc"] == 0.5
        assert run.metrics([0, 0], [0.1, 0.2])["ap"] is None
        assert run.metrics([1, 1], [0.1, 0.2])["roc_auc"] is None
        assert run.canonical_diagnosis(dict(error_subtype="correct", root_cause="test", confidence=0.9, uncertain=False), False)["error_subtype"] == "unknown"
    print("Passed: offline pipeline, cache reuse, deterministic training, training-only graph, target-code isolation, tied-score metrics, and label consistency.")


if __name__ == "__main__":
    main()

"""Real-weight integration, invariance and latency checks. Not a semantic benchmark."""
import json
import argparse
import statistics
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.runtime import DecisionRuntime
from decisionmaking.schema import DecisionRequest, Question, Option

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/pilot.pt")
    p.add_argument("--out", default="reports/runtime-verification.json")
    args = p.parse_args()
    torch.set_num_threads(4)
    start = time.perf_counter()
    rt = DecisionRuntime(ROOT/args.checkpoint, ROOT/"data/assets.json", "cpu")
    load_seconds = time.perf_counter()-start
    q = Question(id="intent", type="choice", question="What does the user want to do?", options=[
        Option(id="set", description="Set an alarm or wake-up reminder"),
        Option(id="remove", description="Delete or cancel an alarm"),
        Option(id="weather", description="Ask about weather or the forecast")])
    request = DecisionRequest(state="Please cancel my morning alarm.", questions=[q])
    first = rt.decide(request)
    baseline = first["results"][0]["probabilities"]
    perm = q.model_copy(deep=True)
    perm.options = list(reversed(perm.options))
    permuted = rt.decide(DecisionRequest(state=request.state, questions=[perm]))["results"][0]["probabilities"]
    permutation_error = max(abs(baseline[k]-permuted[k]) for k in baseline)
    other = Question(id="score", type="score", question="How urgent is this?", options=[Option(id="low", description="Not urgent", value=0), Option(id="high", description="Very urgent", value=2)])
    mixed = rt.decide(DecisionRequest(state=request.state, questions=[q, other]))
    mixed_error = max(abs(baseline[k]-mixed["results"][0]["probabilities"][k]) for k in baseline)
    score = mixed["results"][1]
    assert abs(score["score"]-2*score["probabilities"]["high"]) < 1e-6
    assert permutation_error < 1e-5 and mixed_error < 1e-5
    invalid = False
    try:
        rt.decide(DecisionRequest(state="word "*700, questions=[q]))
    except ValueError:
        invalid = True
    assert invalid
    timings = {}
    for n in [1, 8, 16, 32, 100]:
        many = [q.model_copy(update={"id": f"q{i}"}) for i in range(n)]
        req = DecisionRequest(state=request.state, questions=many)
        samples = [rt.decide(req)["elapsed_ms"] for _ in range(5)]
        timings[str(n)] = {"median_ms": statistics.median(samples), "max_ms": max(samples), "samples": samples,
                           "cache": "warm state and repeated identical candidate texts; not unique-question throughput"}
    # No-cache cost for a longer state with eight genuinely distinct questions.
    long_text = "The user asks to cancel an alarm. "*45
    unique = [q.model_copy(update={"id": f"u{i}", "question": f"Which request best describes this message? Consider case {i}."}) for i in range(8)]
    long_result = rt.decide(DecisionRequest(state=long_text, questions=unique))
    report = {"device": str(rt.encoder.device), "checkpoint_sha256": rt.checkpoint_sha256,
              "load_seconds": load_seconds, "cold_short_ms": first["elapsed_ms"], "example": first,
              "permutation_max_abs_error": permutation_error, "question_extension_max_abs_error": mixed_error,
              "overlength_rejected": invalid, "score_expectation_checked": True,
              "warm_repeated_questions": timings,
              "long_state_tokens": len(rt.encoder.tokenizer.encode(long_text)),
              "long_state_8_unique_questions_ms": long_result["elapsed_ms"],
              "note": "5 samples per warm condition; max is not a reliable population p95; synthetic timing input, not quality acceptance"}
    (ROOT/args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

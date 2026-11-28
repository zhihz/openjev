from contextlib import asynccontextmanager
import os
import json
from pathlib import Path
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .modes import DEFAULT_MODE, SUPPORTED_CALIBRATION_MODES, SUPPORTED_MODES
from .schema import DecisionRequest

ROOT = Path(__file__).resolve().parents[1]
runtime = None
startup_error = None
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global runtime, startup_error
    runtime, startup_error = None, None
    backend = os.environ.get("DECISION_BACKEND", "shared")
    if backend == "mlx":
        try:
            from .mlx_instruction import MLXInstruction
            runtime = MLXInstruction(Path(os.environ.get("DECISION_ASSETS", str(ROOT / "data/instruction-4b-mlx8-assets.json"))))
        except Exception as exc:
            startup_error = f"{type(exc).__name__}: {exc}"
        yield
        runtime = None
        return
    if backend == "instruction":
        try:
            import torch
            torch.set_num_threads(4)
            from .instruction import InstructionBaseline
            dtype = os.environ.get("DECISION_DTYPE", "float16")
            if dtype not in {"float16", "float32", "bfloat16"}:
                raise ValueError("Unsupported DECISION_DTYPE")
            runtime = InstructionBaseline(
                Path(os.environ.get("DECISION_ASSETS", str(ROOT / "data/instruction-4b-assets.json"))),
                os.environ.get("DECISION_DEVICE", "auto"), dtype=getattr(torch, dtype))
        except Exception as exc:
            startup_error = f"{type(exc).__name__}: {exc}"
        yield
        runtime = None
        return
    preview = ROOT / "checkpoints/revision-v2.pt"
    default_checkpoint = preview if preview.exists() else ROOT / "checkpoints/pilot.pt"
    checkpoint = Path(os.environ.get("DECISION_CHECKPOINT", str(default_checkpoint)))
    if checkpoint.exists():
        try:
            from .runtime import DecisionRuntime
            runtime = DecisionRuntime(checkpoint, ROOT / "data/assets.json", os.environ.get("DECISION_DEVICE", "auto"))
        except Exception as exc:
            startup_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="Open JEV · Local probability decisions", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web/index.html")


def runtime_precision():
    return getattr(runtime, "runtime_dtype", None) or str(next(runtime.model.parameters()).dtype).removeprefix("torch.")


@app.get("/status")
def status():
    if runtime is not None and hasattr(runtime, "protocol_sha256"):
        return {"ready": True, "error": None, "status": "instruction_baseline",
                "device": str(runtime.device), "scope": "Frozen general instruction baseline, not shared-state",
                "engine": "MLX 8-bit" if hasattr(runtime, "runtime_dtype") else "PyTorch",
                "model_repo": runtime.assets["model_repo"],
                "supported_modes": list(SUPPORTED_MODES),
                "supported_calibration_modes": dict(SUPPORTED_CALIBRATION_MODES),
                "default_mode": DEFAULT_MODE}
    return {"ready": runtime is not None, "error": startup_error,
            "status": runtime.metadata["status"] if runtime else "checkpoint_required",
            "device": str(runtime.encoder.device) if runtime else None,
            "scope": runtime.metadata["scope"] if runtime else "No trained checkpoint loaded; random outputs are disabled."}


@app.get("/quality")
def quality():
    """Only attach behavioral evidence to the exact evaluated checkpoint."""
    from .data import file_hash
    suite = ROOT / "data/behavior-suite.jsonl"
    if runtime is not None and hasattr(runtime, "checkpoint_sha256") and suite.exists():
        for path in sorted((ROOT / "reports").glob("behavior-*.json")):
            evidence = json.loads(path.read_text())
            if (evidence.get("checkpoint_sha256") == runtime.checkpoint_sha256
                    and evidence.get("suite_sha256") == file_hash(suite)):
                return {k: evidence[k] for k in ["correct", "n", "groups", "note", "checkpoint_sha256"]} | {"accepted": False}
    return {"accepted": False, "note": "No matching behavioral evaluation; generalization acceptance pending"}


@app.get("/report")
def report():
    if runtime is None:
        raise HTTPException(503, "No trained checkpoint")
    if hasattr(runtime, "protocol_sha256"):
        return {"status": "instruction_baseline", "scope": "Frozen general instruction baseline; no project training; not a shared-state model",
                "model_repo": runtime.assets["model_repo"], "model_revision": runtime.assets["model_revision"],
                "protocol": runtime.protocol, "protocol_sha256": runtime.protocol_sha256,
                "dtype": runtime_precision(),
                "project_training": False, "artifact_sha256": runtime.assets.get("artifact_sha256"),
                "backend": getattr(runtime, "evaluation_backend", "instruction"),
                "supported_modes": list(SUPPORTED_MODES),
                "supported_calibration_modes": dict(SUPPORTED_CALIBRATION_MODES),
                "default_mode": DEFAULT_MODE}
    return runtime.metadata


@app.get("/generalization")
def generalization():
    return evaluation_evidence("data/generalization-v1/suite.jsonl", "generalization-*.json")


@app.get("/reading")
def reading():
    return evaluation_evidence("data/reading-v1/suite.jsonl", "reading-*.json")


def evaluation_evidence(suite_path, report_pattern):
    from .data import file_hash
    suite = ROOT / suite_path
    if runtime is not None and suite.exists():
        instruction = hasattr(runtime, "protocol_sha256")
        identity = runtime.assets["model_revision"] if instruction else runtime.checkpoint_sha256
        for path in sorted((ROOT / "reports").glob(report_pattern)):
            evidence = json.loads(path.read_text())
            if instruction and (evidence.get("protocol_sha256") != runtime.protocol_sha256
                    or evidence.get("dtype") != runtime_precision()
                    or evidence.get("backend") != getattr(runtime, "evaluation_backend", "instruction")
                    or evidence.get("artifact_sha256") != runtime.assets.get("artifact_sha256")):
                continue
            if (evidence.get("checkpoint_sha256_or_revision") == identity
                    and evidence.get("suite_sha256") == file_hash(suite)):
                return {k: evidence[k] for k in ["correct", "n", "family_count", "groups", "note", "accepted", "screening_passed"]}
    return {"accepted": False, "note": "No matching generalization challenge evaluation"}


@app.post("/decide")
def decide(request: DecisionRequest):
    if runtime is None:
        raise HTTPException(503, "No model loaded. Check the configured model assets or checkpoint.")
    if not hasattr(runtime, "protocol_sha256") and request.mode != "base":
        raise HTTPException(422, "Only 'base' mode is supported by the legacy checkpoint backend.")
    received = time.perf_counter()
    with lock:
        acquired = time.perf_counter()
        try:
            response = runtime.decide(request)
            response["queue_ms"] = (acquired-received)*1000
            response["server_elapsed_ms"] = (time.perf_counter()-received)*1000
            return response
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(500, str(exc)) from exc

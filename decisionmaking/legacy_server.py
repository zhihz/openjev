"""Lightweight retired-preview entrypoint: never load a second model."""
from fastapi import FastAPI
from fastapi.responses import RedirectResponse, JSONResponse

app = FastAPI(title="Retired decision preview")


@app.get("/")
def index():
    return RedirectResponse("http://127.0.0.1:8766/", status_code=307)


@app.get("/status")
def status():
    return {"ready": False, "status": "retired", "error": "旧版模型已释放内存，请打开 http://127.0.0.1:8766/", "device": None}


@app.post("/decide")
def decide():
    return JSONResponse({"detail": "旧版模型已停用；请在 http://127.0.0.1:8766/ 使用通用模型。"}, status_code=410)

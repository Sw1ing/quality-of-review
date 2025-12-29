# fastApi.py
"""
FastAPI wrapper. 在 startup 时加载模型并把模型对象放入 app.state。
POST /analyze 接受 {modifications, shortcomings, checklist?} 并返回检测结果。
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
from typing import Optional

import main as core

app = FastAPI(title="Review Checker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    modifications: str
    shortcomings: str
    checklist: Optional[list] = None

@app.on_event("startup")
def startup_event():
    # load core models once and attach to app.state
    try:
        tokenizer, model, device, sent_model, corrector = core.load_models()
        app.state.nli_tokenizer = tokenizer
        app.state.nli_model = model
        app.state.nli_device = device
        app.state.sent_model = sent_model
        app.state.corrector = corrector
        print("Models loaded. NLI id2label:", getattr(model.config, "id2label", {}))
    except Exception as e:
        print("Failed to load models on startup:", e)
        # leave them None; analyze will handle missing models gracefully
        app.state.nli_tokenizer = None
        app.state.nli_model = None
        app.state.nli_device = "cpu"
        app.state.sent_model = None
        app.state.corrector = None

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if not isinstance(req.modifications, str) or not isinstance(req.shortcomings, str):
        raise HTTPException(status_code=400, detail="Invalid input")
    results = core.analyze_review(
        req.modifications, req.shortcomings,
        nli_tokenizer=app.state.nli_tokenizer,
        nli_model=app.state.nli_model,
        nli_device=app.state.nli_device,
        sent_model=app.state.sent_model,
        corrector=app.state.corrector,
        checklist=req.checklist
    )
    return {"results": results}
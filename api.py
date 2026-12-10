"""API de inferência DrBox para uma GPU CUDA."""
import os
import secrets
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from llmStratup import CUDA_MODEL_ID, generate_text, load_cuda_model, PromptTooLong


@asynccontextmanager
async def lifespan(app):
    key = os.environ.get("DRBOX_API_KEY", "")
    if len(key) < 32 or not key.isascii() or not key.isprintable():
        raise RuntimeError("Define DRBOX_API_KEY com uma chave aleatória ASCII de pelo menos 32 caracteres.")
    tokenizer, model = load_cuda_model(local_files_only=True)
    generate_text(tokenizer, model, "Responde com OK.", 2)
    app.state.key = key.encode()
    app.state.engine = tokenizer, model
    app.state.gpu_lock = Lock()
    try:
        yield
    finally:
        del app.state.engine


app = FastAPI(title="DrBox LLM", lifespan=lifespan)
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def authenticate(request: Request, key: str | None = Depends(key_header)):
    if not secrets.compare_digest((key or "").encode(), request.app.state.key):
        raise HTTPException(401, "Chave de API inválida.")


class GenerateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    pergunta: str = Field(min_length=1, max_length=24000)
    max_tokens: int = Field(default=150, ge=1, le=512)


class GenerateResponse(BaseModel):
    modelo: str
    resposta: str
    tokens_entrada: int
    tokens_saida: int
    duracao_s: float


@app.get("/health")
def health():
    return {"estado": "pronto"}


@app.post("/v1/generate", dependencies=[Depends(authenticate)], response_model=GenerateResponse)
def generate(body: GenerateRequest, request: Request):
    state = request.app.state
    if not state.gpu_lock.acquire(blocking=False):
        raise HTTPException(429, "GPU ocupada.", headers={"Retry-After": "2"})
    try:
        start = perf_counter()
        answer, inputs, outputs = generate_text(
            *state.engine, body.pergunta, body.max_tokens, max_input_tokens=4096
        )
        return GenerateResponse(modelo=CUDA_MODEL_ID, resposta=answer, tokens_entrada=inputs,
                                tokens_saida=outputs, duracao_s=perf_counter() - start)
    except PromptTooLong as error:
        raise HTTPException(422, str(error)) from error
    finally:
        state.gpu_lock.release()

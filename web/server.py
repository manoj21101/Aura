"""
AURA web app: a small FastAPI server for private use on one computer.

    GET  /                the web page
    GET  /health          is the server running? (makes no LLM call)
    POST /api/transcribe  WAV recording -> text
    POST /api/check-in    text -> emotion, risk and reply

It saves nothing: no database, no recordings and no transcripts. The browser
keeps the first message while a follow-up question is being answered.

Run with:
    uvicorn web.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import io
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Callable, TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from graph.workflow import workflow
from services.whisper_service import whisper_service

MAX_AUDIO_BYTES = 2_000_000  # 30 seconds of 16 kHz mono WAV is about 1 MB
MAX_AUDIO_SECONDS = 31
MAX_MESSAGE_CHARS = 4_000
TIMEOUT_SECONDS = 60

STATIC_DIR = Path(__file__).parent / "static"
T = TypeVar("T")

# Log only this file's messages, which hold times and error types. Other
# modules log error details that can include what the person said.
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    filter=lambda record: record["name"] == __name__,
    backtrace=False,
    diagnose=False,
)

app = FastAPI(title="AURA", docs_url=None, redoc_url=None, openapi_url=None)

# Refuse requests addressed to any other name, so other websites can't use
# this server through your browser.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


class CheckIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS, pattern=r"\S")
    follow_up_asked: bool = False


class Reply(BaseModel):
    route: str
    reply: str
    show_helpline: bool
    # Empty after a follow-up question, when AURA isn't sure yet.
    emotion: str | None = None
    stress_score: float | None = None
    risk_level: str | None = None


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default answer repeats the input, so send a plain message.
    return JSONResponse(
        {"detail": f"Please send a message of 1 to {MAX_MESSAGE_CHARS} characters."}, status_code=422
    )


async def run_step(name: str, step: Callable[[], T], failure: str) -> T:
    """Run slow work in a thread, with a time limit and a private log line."""
    start = time.perf_counter()
    outcome = "ok"
    try:
        return await asyncio.wait_for(asyncio.to_thread(step), TIMEOUT_SECONDS)
    except TimeoutError:
        outcome = "timeout"
        raise HTTPException(504, "That took too long. Please try again.") from None
    except Exception as exc:
        outcome = type(exc).__name__  # the type only, never the message
        raise HTTPException(502, failure) from None
    finally:
        logger.info("{} {} in {:.2f}s", name, outcome, time.perf_counter() - start)


async def read_audio(request: Request) -> bytes:
    """Read the upload, stopping as soon as it goes over the limit."""
    audio = bytearray()
    async for chunk in request.stream():
        audio += chunk
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "That recording is too large.")
    return bytes(audio)


def check_wav(audio: bytes) -> None:
    try:
        with wave.open(io.BytesIO(audio)) as wav:
            seconds = wav.getnframes() / wav.getframerate()
            valid = wav.getnchannels() == 1 and wav.getsampwidth() == 2
    except (wave.Error, EOFError, ZeroDivisionError):
        raise HTTPException(415, "Please send a WAV recording.") from None
    if not valid:
        raise HTTPException(415, "Please send a 16-bit mono WAV recording.")
    if seconds > MAX_AUDIO_SECONDS:
        raise HTTPException(413, "That recording is too long.")
    if seconds == 0:
        raise HTTPException(422, "That recording is empty.")


def transcribe(audio: bytes) -> str:
    # The speech services read from a file. It is deleted when this block ends.
    with tempfile.NamedTemporaryFile(suffix=".wav") as file:
        file.write(audio)
        file.flush()
        return whisper_service.transcribe(file.name).text.strip()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/transcribe")
async def transcribe_endpoint(request: Request) -> dict:
    audio = await read_audio(request)
    check_wav(audio)
    text = await run_step(
        "transcribe", lambda: transcribe(audio), "I couldn't turn that recording into text. Please try again."
    )
    if not text:
        raise HTTPException(422, "I couldn't hear any words. Please try again.")
    return {"text": text[:MAX_MESSAGE_CHARS]}


@app.post("/api/check-in")
async def check_in_endpoint(check_in: CheckIn) -> Reply:
    state = {
        "transcript": check_in.message,
        "follow_up_asked": check_in.follow_up_asked,
        "use_memory": False,
    }
    failure = "Something went wrong and I couldn't give you a proper reply. Please try again."
    result = await run_step("check-in", lambda: workflow.invoke(state), failure)

    route = result["route"]
    logger.info("route {}", route)
    if route == "failed":
        raise HTTPException(502, failure)

    reply = Reply(route=route, reply=result["response_text"], show_helpline=route == "safety")
    if route != "follow_up":
        reply.emotion = result["emotion"].label.value
        reply.stress_score = result["emotion"].stress_score
        reply.risk_level = result["risk_level"].value
    return reply


@app.get("/")
async def page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

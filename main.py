import os
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
# ERROR/SETUP NOTE: Raises `ModuleNotFoundError: No module named 'google'` if
# `google-genai` is not installed in the exact Python/virtual environment running uvicorn.
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    # ERROR: Fails fast at startup if GEMINI_API_KEY is missing from env or `.env`.
    raise RuntimeError("Missing GEMINI_API_KEY in environment or .env file.")

client = genai.Client(api_key=api_key)
app = FastAPI(title="Gemini AI Chatbot")
templates = Jinja2Templates(directory="templates")


class HistoryTurn(BaseModel):
    role: Literal["user", "model"]
    text: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryTurn] = []


class ChatResponse(BaseModel):
    reply: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # NOTE: Ensure `templates/index.html` exists; otherwise Jinja2 will raise
    # `jinja2.exceptions.TemplateNotFound` at runtime.
    return templates.TemplateResponse(request, "index.html", {"request": request})


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    clean_message = payload.message.strip()
    if not clean_message:
        # ERROR: Returns HTTP 400 if the user sends an empty or whitespace-only message.
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    contents: list[types.Content] = []
    for item in payload.history:
        contents.append(
            types.Content(
                role=item.role,
                parts=[types.Part.from_text(text=item.text)],
            )
        )

    # ERROR (BUG): Previously had `text="user"`, which sent the literal word "user"
    # instead of the user's actual prompt (`clean_message`).
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=clean_message)],
        )
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
        )
        # NOTE: `response.text` can be None if output is blocked or empty; fallback prevents None validation error.
        return ChatResponse(reply=response.text or "No response returned.")
    except Exception as exc:
        # ERROR: Catches SDK/network/API failures and surfaces them as HTTP 500.
        raise HTTPException(status_code=500, detail=f"Gemini API error: {exc}") from exc

import os #this allows us to use the commands or the system of our machine
from typing import Literal
from dotenv import load_dotenv #Library for importing environment variables
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from google import genai #google generative ai library 
from google.genai import types
from pydantic import BaseModel

load_dotenv()#initialization of the env library

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY in environment or .env file.")

client = genai.Client(api_key=api_key)
app = FastAPI(title="Gemini AI Chatbot")
templates = Jinja2Templates(directory="templates")


class HistoryTurn(BaseModel): #this are the models
    role: Literal["user", "model"] 
    text: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryTurn] = []


class ChatResponse(BaseModel):
    reply: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"request": request})


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    clean_message = payload.message.strip() # this allows us not to submit if empty strip if like a cut every words or characters
    if not clean_message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    contents: list[types.Content] = []
    for item in payload.history: #This means that when the user send a message it will be stored as "user" then the text and if the ai get the message from the user, the AI will give the response and the data will be stored as "Model", text
        contents.append(
            types.Content(
                role=item.role,
                parts=[types.Part.from_text(text=item.text)],
            )
        )

    contents.append( #What ever we type will be stored on the contents that will be send to the AI
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=clean_message)],
        )
    )

    try:
        response = client.models.generate_content( # this will check if the model is useable
            model="gemini-3.5-flash-lite",
            contents=contents,
        )
        return ChatResponse(reply=response.text or "No response returned.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {exc}") from exc

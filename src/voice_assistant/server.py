import json
from typing import Annotated

import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from .llm import LLM
from .stt import STT
from .tts import TTS


class ChatRequest(BaseModel):
    messages: list[dict]
    tools: list[dict] | None = None
    stream: bool = False
    # https://pydantic.dev/docs/validation/latest/api/pydantic/config/
    model_config = ConfigDict(extra="allow")


class SpeechRequest(BaseModel):
    input: str
    response_format: str = "pcm"
    model_config = ConfigDict(extra="allow")


class Server:
    def __init__(
        self,
        tts: TTS,
        stt: STT,
        llm: LLM,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> None:

        self.tts = tts
        self.stt = stt
        self.llm = llm
        self.host = host
        self.port = port
        self.init_app()

    def init_app(self):
        self.app = FastAPI()

        @self.app.get("/v1/models")
        def models():
            return {
                "object": "list",
                "data": [
                    {
                        "id": self.llm.model_name,
                    }
                ],
            }

        @self.app.post("/v1/chat/completions")
        async def chat(req: ChatRequest):

            params = {k: v for k, v in req if k not in ["messages", "tools", "stream"]}
            parts = self.llm.answer(req.messages, params=params)  # asynchronous generator

            if not req.stream:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "".join([part async for part in parts]),
                            }
                        }
                    ]
                }

            async def events():
                async for text in parts:
                    yield f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        @self.app.post("/v1/audio/transcriptions")
        def transcription(file: UploadFile, language: Annotated[str | None, Form()] = None):

            return {"text": self.stt.transcribe(file.file.read(), language=language)}

        @self.app.post("/v1/audio/speech")
        def speak(req: SpeechRequest):

            params = {k: v for k, v in req if k not in ["input", "response_format"]}

            if req.response_format != "pcm":
                msg = "Only pcm is available as a response format"
                raise HTTPException(400, msg)

            try:
                chunks = self.tts.speak(req.input, params=params)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e

            return StreamingResponse(chunks, media_type="audio/pcm")

    def run(self) -> None:
        uvicorn.run(self.app, host=self.host, port=self.port)

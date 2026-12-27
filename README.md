# Voice assistant

The goal of this project is to gather tools for live chat with a LLM.

## Server

The first feature is a FastAPI server with `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/audio/speech` supporting streams.

The server needs three elements:
- LLM
- STT 
- TTS

## Clients

Next goal will be to connect this server to different clients. Ideas:
- Opencode or other coding harness
- OpenwebUI 
- Custom app: chat with a document (ebook or pdf)

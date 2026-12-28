"""A simple STT + LLM app

Record yourself and get an answer from the LLM. The model, the reasoning
and the transcription language can be changed in the app.

"""

from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import httpx2

SERVER_URL = "http://127.0.0.1:8888/v1"


INITIAL_MESSAGES = [{"role": "system", "content": "You are a helpful assistant"}]


def transcribe_and_complete(
    audio_path: str,
    messages: list[dict[str, str]],
    language: str,
    model: str,
    reasoning: bool,
) -> Iterator[list[dict[str, str]]]:

    # 1 Transcribe
    with Path(audio_path).open("rb") as audio_file:
        response = httpx2.post(
            f"{SERVER_URL}/audio/transcriptions",
            files={"file": audio_file},
            data={"language": language},
            timeout=60,
        )
        response.raise_for_status()

    messages.append({"role": "user", "content": response.json()["text"]})
    yield messages[1:]

    # 2 Complete
    body = {"messages": messages, "reasoning": {"enabled": reasoning}}
    if model.strip():  # empty field: keep the server's default model
        body["model"] = model.strip()

    response = httpx2.post(f"{SERVER_URL}/chat/completions", json=body, timeout=180)
    response.raise_for_status()
    messages.append(
        {"role": "assistant", "content": response.json()["choices"][0]["message"]["content"]}
    )

    yield messages[1:]


with gr.Blocks() as app:
    history = gr.State(INITIAL_MESSAGES.copy())

    with gr.Row():
        model = gr.Textbox(value="qwen/qwen4-35b-a3b", label="Model")
        reasoning = gr.Checkbox(value=False, label="Reasoning enabled")
        max_tokens = gr.Checkbox(value=False, label="Reasoning enabled")
        language = gr.Dropdown(choices=["fr", "en"], value="fr", label="Transcription language")

    chatbot = gr.Chatbot()
    audio = gr.Audio(sources=["microphone"], type="filepath")
    audio.stop_recording(
        fn=transcribe_and_complete,
        inputs=[audio, history, language, model, reasoning],
        outputs=chatbot,
        show_progress="hidden",
    ).success(fn=lambda: None, outputs=audio)

    chatbot.clear(fn=lambda: INITIAL_MESSAGES.copy(), outputs=history)


app.launch(server_port=7860)

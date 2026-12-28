"""A simple STT + LLM app

In this app you can record yourself and get answers from the LLM with reasoning off

"""

from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import httpx2

SERVER_URL = "http://127.0.0.1:8888/v1"


INITIAL_MESSAGES = [{"role": "system", "content": "You are a helpful assistant"}]


def transcribe_and_complete(
    audio_path: str, messages: list[dict[str, str]]
) -> Iterator[dict[str, str]]:

    # 1 Transcribe
    with Path(audio_path).open("rb") as audio_file:
        response = httpx2.post(
            f"{SERVER_URL}/audio/transcriptions", files={"file": audio_file}, timeout=60
        )
        response.raise_for_status()

    messages.append({"role": "user", "content": response.json()["text"]})
    yield messages[1:]

    # 2 Complete
    response = httpx2.post(
        f"{SERVER_URL}/chat/completions", json={"messages": messages}, timeout=60
    )
    response.raise_for_status()
    messages.append(
        {"role": "assistant", "content": response.json()["choices"][0]["message"]["content"]}
    )

    yield messages[1:]


with gr.Blocks() as app:
    history = gr.State(INITIAL_MESSAGES.copy())

    chatbot = gr.Chatbot()
    audio = gr.Audio(sources=["microphone"], type="filepath")
    audio.stop_recording(
        fn=transcribe_and_complete,
        inputs=[audio, history],
        outputs=chatbot,
        show_progress="hidden",
    ).success(fn=lambda: None, outputs=audio)

    chatbot.clear(fn=lambda: INITIAL_MESSAGES.copy(), outputs=history)


app.launch(server_port=7860)

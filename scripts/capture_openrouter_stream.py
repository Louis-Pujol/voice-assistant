""" Openrouter stream capture

This script post a completion request to the openrouter openai API
its interest is to generate a test file in tests:
tests/data/openrouter_stream.txt that is used in pytest fixture to
mock the completion server with stream=True

Command to execute from the repo root:

python ./scripts/capture_openrouter_stream.py -f ./tests/data/openrouter_stream.txt
"""

import os
from pathlib import Path
import argparse

import httpx2


def capture_openrouter_stream(filename: str = ""):
    """Capture stream from openrouter completion server

    Raises:
        ValueError: if OPENROUTER_API_KEY is not set as an environment variable
    """

    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key is None:
        msg = "Please set OPENROUTER_API_KEY env variable"
        raise ValueError(msg)

    with httpx2.Client() as client:
        with client.stream(
            "POST",
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={"authorization": f"Bearer {api_key}"},
            json={
                "model": "qwen/qwen4-35b-a3b",
                "max_tokens": 200,
                "stream": True,
                "messages": [
                    {"role": "system", "content": "You are a useful assistant"},
                    {"role": "user", "content": "What is the capital of France ?"}
                ],
                "temperature": 0,
                "top_k": 1,
            }
        ) as r:

            if r.is_error:
                r.read()
                print(r.text)
            r.raise_for_status()
            if filename:
                with Path(filename).open("w", encoding="utf-8") as file:
                    for line in r.iter_lines():
                        file.write(line + "\n")
            else:
                for line in r.iter_lines():
                    print(line)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        prog="CaptureOpenrouterStream",
        description="Capture the openrouter stream from a completions request"
    )

    parser.add_argument("-f", "--filename", default="")
    args = parser.parse_args()

    capture_openrouter_stream(args.filename)

import pytest
from pathlib import Path


from voice_assistant.stt import FasterWhisperSTT


def test_whisper_stt(audio_test_file):
    pytest.importorskip("faster_whisper")

    stt = FasterWhisperSTT(
        model_size_or_path="tiny",
        device="cpu",
        language="fr"
    )
    transcript = stt.transcribe(audio_test_file.read_bytes())
    assert "transcription automatique" in transcript.lower()

import io
from abc import ABC, abstractmethod
from typing import Any


class STT(ABC):
    @abstractmethod
    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        pass


class DummySTT(STT):
    def __init__(self, message: str = "Dummy transcription") -> None:
        super().__init__()
        self.message = message

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        return self.message


class FasterWhisperSTT(STT):
    def __init__(
        self,
        model_size_or_path: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        extra_whisper_model_params: dict[str, Any] | None = None,
    ):

        from faster_whisper import WhisperModel

        super().__init__()
        extra_whisper_model_params = (
            extra_whisper_model_params if extra_whisper_model_params else {}
        )
        params = {
            **extra_whisper_model_params,
            "model_size_or_path": model_size_or_path,
            "device": device,
            "compute_type": compute_type,
        }
        self.whisper_model = WhisperModel(**params)
        self.language = language

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:

        buffer = io.BytesIO(audio)
        language = self.language if language is None else language
        segments, _ = self.whisper_model.transcribe(audio=buffer, language=language)

        return "".join([seg.text for seg in segments]).strip()

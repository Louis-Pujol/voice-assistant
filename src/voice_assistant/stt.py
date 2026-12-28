from abc import ABC, abstractmethod


class STT(ABC):

    def __init__(self) -> None:
        pass

    @abstractmethod
    def transcribe(self, audio: bytes) -> str:
        pass


class DummySTT(STT):

    def __init__(self, message: str = "Dummy transcription") -> None:
        super().__init__()
        self.message = message

    def transcribe(self, audio: bytes) -> str:
        return self.message
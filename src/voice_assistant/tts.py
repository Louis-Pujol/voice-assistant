from abc import ABC, abstractmethod
import math
from array import array
from collections.abc import Iterator


class TTS(ABC):

    def __init__(self) -> None:
        pass

    @abstractmethod
    def speak(self, input: str) -> Iterator[bytes]:
        pass


class DummyTTS(TTS):

    def __init__(self) -> None:
        super().__init__()

    def speak(self, input: str) -> Iterator[bytes]:
        sample_rate = 24000
        # half a second of a 440 Hz beep, as int16 mono PCM
        samples = [
            int(8000 * math.sin(2 * math.pi * 440 * i / sample_rate))
            for i in range(12000)
            ]
        for i in range(0, len(samples), 2400):  # 0.1 s per chunk
            yield array("h", samples[i:i + 2400]).tobytes()

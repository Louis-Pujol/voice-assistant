import math
import threading
from abc import ABC, abstractmethod
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


def to_int16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


class TTS(ABC):
    @abstractmethod
    def speak(self, input: str, *, params: dict[str, Any] | None = None) -> Iterator[bytes]:
        pass


class DummyTTS(TTS):
    def __init__(self) -> None:
        super().__init__()
        self.sample_rate = 24000

    def speak(self, input: str, *, params: dict[str, Any] | None = None) -> Iterator[bytes]:
        sample_rate = 24000
        # half a second of a 440 Hz beep, as int16 mono PCM
        samples = [int(8000 * math.sin(2 * math.pi * 440 * i / sample_rate)) for i in range(12000)]
        for i in range(0, len(samples), 2400):  # 0.1 s per chunk
            yield array("h", samples[i : i + 2400]).tobytes()


accepted_language = ["fr", "en"]
default_voices = {"fr": "estelle", "en": "alba"}


@dataclass(frozen=True)
class PocketTTSConfig:
    language: Literal["fr", "en"] = "en"
    voice: str | None = None

    def __post_init__(self):
        if self.language not in accepted_language:
            msg = (
                f"Language not supported: {self.language}, supported languages: {accepted_language}"
            )
            raise ValueError(msg)

        if self.voice is None:
            object.__setattr__(self, "voice", default_voices[self.language])


class PocketTTS(TTS):
    def __init__(
        self,
        default_language: Literal["fr", "en"] = "en",
        default_voice: str | None = None,
        tts_first: float = 0.24,
        tts_next: float = 0.4,
    ):
        super().__init__()
        from pocket_tts import TTSModel

        self.lock = threading.Lock()
        self.default_config = PocketTTSConfig(language=default_language, voice=default_voice)
        self._TTSModel = TTSModel
        self._voices = {}
        self.tts_first = tts_first
        self.tts_next = tts_next

        self.sample_rate = 24000

    def _load_voice(self, config: PocketTTSConfig):

        if config not in self._voices:
            tts_lang = {"fr": "french", "en": "english"}
            cfg = {"tts": tts_lang[config.language], "voice": config.voice}
            # print(f"Loading Pocket TTS ({cfg['tts']})...")
            model = self._TTSModel.load_model(language=cfg["tts"])

            self._voices[config] = model, model.get_state_for_audio_prompt(cfg["voice"])

        return self._voices[config]

    def speak(
        self,
        input: str,
        *,
        params: dict[str, Any] | None = None,
        cancelled=None,
    ) -> Iterator[bytes]:

        params = {} if params is None else params
        if "language" not in params and "voice" not in params:
            config = self.default_config
        else:
            config = PocketTTSConfig(
                language=params.get("language", self.default_config.language),
                voice=params.get("voice"),
            )

        return self._generate(input, config, cancelled)

    def _generate(self, input: str, config: PocketTTSConfig, cancelled) -> Iterator[bytes]:

        with self.lock:
            model, voice = self._load_voice(config=config)
            rate = model.sample_rate
            if rate != self.sample_rate:
                msg = (
                    f"PocketTTS assumes a sample rate of {self.sample_rate}Hz"
                    f" found {rate}Hz from the model configuration"
                )
                raise ValueError(msg)
            parts, size = [], rate * self.tts_first
            for part in model.generate_audio_stream(voice, input, stop=cancelled):
                parts.append(part.numpy())
                if sum(map(len, parts)) >= size:
                    yield to_int16(np.concatenate(parts))
                    parts, size = [], rate * self.tts_next
            if parts:
                yield to_int16(np.concatenate(parts))

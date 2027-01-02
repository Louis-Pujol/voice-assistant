import wave

from voice_assistant.tts import PocketTTS, PocketTTSConfig

tts = PocketTTS()


output = b"".join(tts.speak(input="The sky is blue", config=PocketTTSConfig(language="en")))
with wave.open("output.wav", "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)  # PCM 16bit = 2 octets per sample
    f.setframerate(tts.sample_rate)
    f.writeframes(output)

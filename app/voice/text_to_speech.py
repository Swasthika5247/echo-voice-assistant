import io
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from piper_tts import PiperVoice

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "data" / "voices" / "en_US-lessac-medium.onnx"

voice = PiperVoice.load(str(MODEL_PATH))


def speak(text):

    if not text or not text.strip():
        return

    print("\nEcho is speaking...")

    audio_buffer = io.BytesIO()

    with wave.open(audio_buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

    audio_buffer.seek(0)

    with wave.open(audio_buffer, "rb") as wav_file:

        audio = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()),
            dtype=np.int16
        )

        sample_rate = wav_file.getframerate()

    sd.play(audio, sample_rate)
    sd.wait()
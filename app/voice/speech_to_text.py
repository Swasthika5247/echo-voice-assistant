
import sounddevice as sd
from faster_whisper import WhisperModel

MODEL_SIZE = "small.en"
SAMPLE_RATE = 16000
RECORD_SECONDS = 5

model = WhisperModel(
    MODEL_SIZE,
    device="cpu",
    compute_type="int8",
    cpu_threads=2,
    num_workers=1
)

def listen():

    print("\nEcho is listening... Speak now!")

    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    print("Processing your speech...")

    segments, info = model.transcribe(
        audio.flatten(),
        language="en",
        beam_size=1,
        vad_filter=True
    )

    recognized_text = " ".join(
        segment.text.strip() for segment in segments
    ).strip()

    if recognized_text:
        print(f"You said: {recognized_text}")
        return recognized_text

    print("No speech detected.")
    return None

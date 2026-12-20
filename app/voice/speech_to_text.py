
# import sounddevice as sd
# from faster_whisper import WhisperModel

# MODEL_SIZE = "small.en"
# SAMPLE_RATE = 16000
# RECORD_SECONDS = 5

# model = WhisperModel(
#     MODEL_SIZE,
#     device="cpu",
#     compute_type="int8",
#     cpu_threads=2,
#     num_workers=1
# )

# def listen():

#     print("\nEcho is listening... Speak now!")

#     audio = sd.rec(
#         int(RECORD_SECONDS * SAMPLE_RATE),
#         samplerate=SAMPLE_RATE,
#         channels=1,
#         dtype="float32"
#     )

#     sd.wait()

#     print("Processing your speech...")

#     segments, info = model.transcribe(
#         audio.flatten(),
#         language="en",
#         beam_size=1,
#         vad_filter=True
#     )

#     recognized_text = " ".join(
#         segment.text.strip() for segment in segments
#     ).strip()

#     if recognized_text:
#         print(f"You said: {recognized_text}")
#         return recognized_text

#     print("No speech detected.")
#     return None


import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

# Configuration
SAMPLE_RATE = 16000
SILENCE_LIMIT = 1.2
INITIAL_TIMEOUT = 10
MAX_DURATION = 90
THRESHOLD = 0.008

# Load Whisper model once
model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8",
    cpu_threads=2,
    num_workers=1
)


def listen():

    print("\nEcho is listening... Speak now.")

    recording = []
    silence_time = 0
    speech_detected = False
    elapsed_time = 0

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        ) as microphone:

            while elapsed_time < MAX_DURATION:

                audio, overflowed = microphone.read(1024)

                chunk_duration = 1024 / SAMPLE_RATE
                elapsed_time += chunk_duration

                # Calculate audio volume
                volume = np.linalg.norm(audio) / np.sqrt(len(audio))

                if volume > THRESHOLD:

                    speech_detected = True
                    silence_time = 0

                elif speech_detected:

                    silence_time += chunk_duration

                # Save audio after speech begins
                if speech_detected:
                    recording.append(audio.copy())

                # Stop after silence
                if silence_time >= SILENCE_LIMIT:
                    print("Speech finished.")
                    break

                # Stop waiting if nobody speaks
                if not speech_detected and elapsed_time >= INITIAL_TIMEOUT:
                    print("No speech detected.")
                    return None

    except Exception as error:
        print(f"Microphone error: {error}")
        return None

    if not recording:
        return None

    # Combine recorded audio
    audio_data = np.concatenate(recording).flatten()

    print("Transcribing...")

    try:
        segments, info = model.transcribe(
            audio_data,
            language="en",
            beam_size=1,
            vad_filter=False
        )

        text = " ".join(
            segment.text.strip() for segment in segments
        ).strip()

        if text:
            print(f"You said: {text}")
            return text

        print("Could not recognize speech.")
        return None

    except Exception as error:
        print(f"Transcription error: {error}")
        return None

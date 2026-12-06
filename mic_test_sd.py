import streamlit as st
import sounddevice as sd
import soundfile as sf
import uuid
from pathlib import Path

AUDIO_DIR = Path("assets/mic_input")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_RATE = 16000

st.title("🎙️ Mic Test (sounddevice, no WebRTC)")

duration = st.slider("Recording duration (seconds)", 2, 10, 5)

if st.button("🔴 Record"):
    with st.spinner(f"Recording for {duration}s... speak now"):
        audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
        sd.wait()

    wav_path = AUDIO_DIR / f"{uuid.uuid4().hex}.wav"
    sf.write(wav_path, audio, SAMPLE_RATE, subtype="PCM_16")

    st.success(f"Saved: {wav_path}")
    st.audio(str(wav_path), format="audio/wav")
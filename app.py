"""
AURA — Voice-first mental wellness companion.

Streamlit UI wired to the existing LangGraph workflow (graph/workflow.py),
SpeechAgent (agents/speech_agent.py), and Whisper/TTS services.

Microphone capture uses `sounddevice` directly (server-side recording),
NOT streamlit-webrtc. This was switched after extensive debugging showed
aiortc/ICE connectivity could not be established reliably on this machine
(stuck at "checking" in every browser, with no VPN/firewall/permission
issue found), while sounddevice worked cleanly and consistently in every
test. Recording happens for a fixed duration (set via a slider) rather
than true press-to-start/press-to-stop streaming.

Recordings: each microphone recording is deleted as soon as transcription
finishes, whether it succeeds, fails or returns nothing.

Routing: graph/workflow.py decides which path a message takes and returns it
as "route". After a follow-up question, the next recording is added to the
first one and analysed together, so AURA asks at most once per check-in.

Escalation: when risk_level comes back "high", the national Tele MANAS
helpline is shown immediately and stays visible. Local resources are NOT
shown automatically. Per config.constants.CONSENT_REQUIRED_BEFORE_ESCALATION,
the user is asked explicit consent first; only after they agree does the
app look up (sample) local hospitals/psychologists by pincode via
agents/escalation_agent.py.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import streamlit as st

from agents.escalation_agent import escalation_agent, EscalationAgentError
from agents.speech_agent import speech_agent
from config.messages import CHECK_IN_FAILED_MESSAGE
from graph.workflow import workflow

# --------------------------------------------------------------------------
# Constants / paths
# --------------------------------------------------------------------------

AUDIO_INPUT_DIR = Path("assets/mic_input")
AUDIO_INPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
CHANNELS = 1

RISK_COLORS = {
    "low": "#2ecc71",
    "moderate": "#f1c40f",
    "medium": "#f1c40f",
    "elevated": "#e67e22",
    "high": "#e74c3c",
    "critical": "#c0392b",
    "severe": "#c0392b",
}
DEFAULT_RISK_COLOR = "#7f8c8d"


# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="AURA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .wellmind-title {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #6a5af9, #d16bf0, #6a5af9);
        background-size: 200% 200%;
        animation: gradientShift 6s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .wellmind-subtitle {
        text-align: center;
        color: #9a9a9a;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
        font-size: 1.05rem;
    }
    .wm-card {
        background: rgba(127, 127, 127, 0.08);
        border: 1px solid rgba(127, 127, 127, 0.18);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .wm-card h4 {
        margin-top: 0;
        margin-bottom: 0.6rem;
    }
    .wm-badge {
        display: inline-block;
        padding: 0.25rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        color: white;
        font-size: 0.95rem;
    }
    .wm-transcript {
        font-style: italic;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    </style>
    <div class="wellmind-title">🧠 AURA</div>
    <div class="wellmind-subtitle">Your voice-first check-in companion</div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "employee_id": "EMP-0001",
        "history": [],
        "emotion_history": [],
        "audio_history": [],
        "last_transcript": "",
        "last_result": None,
        "last_response_audio": None,
        "processing_error": None,
        # Shown with the error when a message could not be analysed.
        "show_helpline": False,
        # {"employee_id", "transcript"} while waiting for a follow-up answer.
        "pending_follow_up": None,
        "turn_count": 0,
        "recording_seconds": 5,
        # Escalation consent state — tracked per turn_count, reset whenever
        # a new turn is processed. One of:
        #   "not_applicable" — risk isn't high, nothing to gate
        #   "pending"        — high risk, waiting on yes/no
        #   "declined"       — user said no
        #   "awaiting_pincode" — user said yes, need a pincode to look up
        #   "shown"          — recommendations fetched and displayed
        "escalation_status": "not_applicable",
        "escalation_pincode": "",
        "escalation_recommendations": None,
        "escalation_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


def _emotion_label(emotion) -> str:
    if emotion is None:
        return "—"
    label = getattr(emotion, "label", None)
    if label is None:
        return "—"
    return str(getattr(label, "value", label)).replace("_", " ").title()


def _emotion_stress(emotion):
    if emotion is None or getattr(emotion, "stress_score", None) is None:
        return "—"
    return f"{emotion.stress_score:.2f}"


def _emotion_confidence(emotion):
    if emotion is None or getattr(emotion, "confidence", None) is None:
        return "—"
    return f"{emotion.confidence:.2f}"


def _risk_label(risk_level) -> str:
    if risk_level is None:
        return "Unknown"
    return str(getattr(risk_level, "value", risk_level)).replace("_", " ").title()


def _risk_color(risk_level) -> str:
    label = str(getattr(risk_level, "value", risk_level)).lower()
    return RISK_COLORS.get(label, DEFAULT_RISK_COLOR)


def _is_high_risk(risk_level) -> bool:
    return str(getattr(risk_level, "value", risk_level)).lower() == "high"


def _reset_conversation() -> None:
    st.session_state.history = []
    st.session_state.emotion_history = []
    st.session_state.audio_history = []
    st.session_state.last_transcript = ""
    st.session_state.last_result = None
    st.session_state.last_response_audio = None
    st.session_state.processing_error = None
    st.session_state.show_helpline = False
    st.session_state.pending_follow_up = None
    st.session_state.turn_count = 0
    st.session_state.escalation_status = "not_applicable"
    st.session_state.escalation_pincode = ""
    st.session_state.escalation_recommendations = None
    st.session_state.escalation_error = None


def _list_input_devices() -> list[tuple[int, str]]:
    """Returns [(device_index, display_name), ...] for devices with at
    least one input channel."""
    devices = sd.query_devices()
    input_devices = []
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            name = dev.get("name", f"Device {idx}")
            input_devices.append((idx, f"{idx}: {name}"))
    return input_devices


def _record_audio(duration_seconds: float, device_index: int | None) -> Path:
    """Records from the selected input device using sounddevice and saves
    a WAV file. Blocks for the duration of the recording."""
    audio = sd.rec(
        int(duration_seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        device=device_index,
    )
    sd.wait()

    wav_path = AUDIO_INPUT_DIR / f"{uuid.uuid4().hex}.wav"
    sf.write(wav_path, audio, SAMPLE_RATE, subtype="PCM_16")
    return wav_path


def _transcribe_and_delete(wav_path: Path) -> str:
    """Transcribes a recording, then deletes it even if transcription fails."""
    try:
        return speech_agent.speech_to_text(str(wav_path))
    finally:
        wav_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 👤 Employee")
    st.session_state.employee_id = st.text_input(
        "Employee ID",
        value=st.session_state.employee_id,
        help="Used to load and save conversation memory for this person.",
    )

    st.divider()
    st.markdown("### 💬 Conversation History")
    if not st.session_state.history:
        st.caption("No turns yet — start talking to begin.")
    else:
        for turn in reversed(st.session_state.history[-15:]):
            with st.expander(f"{turn['timestamp']} · turn {turn['index']}"):
                st.markdown(f"**You:** {turn['transcript']}")
                st.markdown(f"**AURA:** {turn['response']}")

    st.divider()
    st.markdown("### 📈 Emotion History")
    if not st.session_state.emotion_history:
        st.caption("No emotion data yet.")
    else:
        for snap in reversed(st.session_state.emotion_history[-15:]):
            st.markdown(
                f"**{snap['timestamp']}** — {snap['label']} "
                f"(stress: {snap['stress']}, confidence: {snap['confidence']})"
            )

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        _reset_conversation()
        st.rerun()


# --------------------------------------------------------------------------
# Microphone capture — sounddevice (server-side recording)
# --------------------------------------------------------------------------

st.markdown("#### 🎙️ Record your check-in")

input_devices = _list_input_devices()
if not input_devices:
    st.error("No input (microphone) devices were found by sounddevice.")
    device_index = None
else:
    device_labels = [label for _, label in input_devices]
    default_idx = 0
    selected_label = st.selectbox(
        "Microphone",
        options=device_labels,
        index=default_idx,
        help="Choose which input device sounddevice should record from.",
    )
    device_index = input_devices[device_labels.index(selected_label)][0]

st.session_state.recording_seconds = st.slider(
    "Recording duration (seconds)",
    min_value=2,
    max_value=15,
    value=st.session_state.recording_seconds,
    help="How long to record before automatically stopping.",
)

if st.session_state.pending_follow_up:
    st.info("AURA asked you a question below. Press Start Recording to answer it.")

record_clicked = st.button("🔴 Start Recording", use_container_width=True)

if record_clicked:
    st.session_state.show_helpline = False
    with st.spinner(f"🎙️ Recording for {st.session_state.recording_seconds}s — speak now..."):
        try:
            wav_path = _record_audio(st.session_state.recording_seconds, device_index)
            st.session_state.processing_error = None
        except Exception as e:
            st.session_state.processing_error = f"Recording failed: {e}"
            wav_path = None

    if wav_path is not None:
        with st.spinner("🎧 Transcribing your voice..."):
            try:
                transcript = _transcribe_and_delete(wav_path)
                st.session_state.processing_error = None
            except Exception as e:
                st.session_state.processing_error = f"Speech-to-text failed: {e}"
                transcript = ""

        if not transcript.strip():
            # Keep the specific error if transcription itself failed.
            if not st.session_state.processing_error:
                st.session_state.processing_error = (
                    "Transcription came back empty — either no speech was "
                    "detected or the recording was silent."
                )
        else:
            with st.spinner("🧭 Running AURA workflow..."):
                # If this answers a follow-up, analyse both messages together.
                # Never mix messages from two different people.
                pending = st.session_state.pending_follow_up
                st.session_state.pending_follow_up = None
                is_answer = (
                    pending is not None
                    and pending["employee_id"] == st.session_state.employee_id
                )
                if is_answer:
                    transcript = f"{pending['transcript']}\n{transcript}"

                initial_state = {
                    "employee_id": st.session_state.employee_id,
                    "transcript": transcript,
                    "follow_up_asked": is_answer,
                }
                try:
                    result = workflow.invoke(initial_state)
                    st.session_state.processing_error = None
                except Exception as e:
                    st.session_state.processing_error = str(e)
                    result = None

                if result is not None and result.get("route") == "failed":
                    st.session_state.processing_error = "Emotion analysis failed."
                    result = None

                if result is None:
                    # The risk is unknown, so offer the helpline and remove the
                    # previous result, which could wrongly look like this one.
                    st.session_state.show_helpline = True
                    st.session_state.last_result = None
                    st.session_state.last_response_audio = None
                    st.session_state.escalation_status = "not_applicable"
                elif result.get("route") == "follow_up":
                    st.session_state.pending_follow_up = {
                        "employee_id": st.session_state.employee_id,
                        "transcript": transcript,
                    }

            if result is not None:
                response_text = result.get("response_text", "")

                try:
                    response_audio = speech_agent.text_to_speech(response_text)
                except Exception:
                    response_audio = None

                st.session_state.turn_count += 1
                st.session_state.last_transcript = transcript
                st.session_state.last_result = result
                st.session_state.last_response_audio = response_audio

                # New turn -> reset escalation state. Only re-arm the
                # consent flow if THIS turn's risk is high; otherwise
                # there's nothing to gate.
                risk_level = result.get("risk_level")
                if _is_high_risk(risk_level):
                    st.session_state.escalation_status = "pending"
                else:
                    st.session_state.escalation_status = "not_applicable"
                st.session_state.escalation_pincode = ""
                st.session_state.escalation_recommendations = None
                st.session_state.escalation_error = None

                timestamp = datetime.now().strftime("%H:%M:%S")

                st.session_state.history.append(
                    {
                        "index": st.session_state.turn_count,
                        "timestamp": timestamp,
                        "transcript": transcript,
                        "response": response_text,
                    }
                )

                # AURA wasn't sure yet, so don't record an emotion for a follow-up.
                if result.get("route") != "follow_up":
                    emotion = result.get("emotion")
                    st.session_state.emotion_history.append(
                        {
                            "timestamp": timestamp,
                            "label": _emotion_label(emotion),
                            "stress": _emotion_stress(emotion),
                            "confidence": _emotion_confidence(emotion),
                        }
                    )

    st.rerun()


# --------------------------------------------------------------------------
# Escalation — helpline always, local resources only with consent
#
# If risk_level came back "high", the national helpline is shown straight
# away. Local resources need explicit consent first
# (CONSENT_REQUIRED_BEFORE_ESCALATION in config/constants.py); only after
# the user agrees does the app ask for a pincode and call
# escalation_agent.get_recommendations().
# --------------------------------------------------------------------------

def _render_helpline() -> None:
    helpline = escalation_agent.get_helpline()
    st.markdown(
        f"""
        <div class="wm-card" style="border: 1px solid #e74c3c; background: rgba(231, 76, 60, 0.08);">
            <h4>🆘 Support is available now</h4>
            <p style="margin:0;">
                <b>{helpline['name']}</b> — call <b>{helpline['phone']}</b><br/>
                <span style="font-size:0.9rem; color:#9a9a9a;">{helpline['description']}</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_escalation_block() -> None:
    status = st.session_state.escalation_status

    if status == "pending":
        st.markdown(
            """
            <div class="wm-card" style="border: 1px solid #e74c3c; background: rgba(231, 76, 60, 0.08);">
                <h4>Checking in</h4>
                <p style="margin:0;">
                    It sounds like things might be heavy right now. Would you like me
                    to look for hospitals and psychologists near you as well?
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_yes, col_no = st.columns(2)
        with col_yes:
            if st.button("Yes, please", key=f"consent_yes_{st.session_state.turn_count}", use_container_width=True):
                st.session_state.escalation_status = "awaiting_pincode"
                st.rerun()
        with col_no:
            if st.button("No thanks", key=f"consent_no_{st.session_state.turn_count}", use_container_width=True):
                st.session_state.escalation_status = "declined"
                st.rerun()

    elif status == "declined":
        st.markdown(
            """
            <div class="wm-card">
                <p style="margin:0;">
                    That's okay — I'm here whenever you want to talk. You can always
                    call the helpline shown above.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif status == "awaiting_pincode":
        st.markdown("Sure — what's your pincode, so I can find options near you?")
        pincode_input = st.text_input(
            "Pincode",
            value=st.session_state.escalation_pincode,
            key=f"pincode_input_{st.session_state.turn_count}",
            max_chars=10,
        )
        if st.button("Find support", key=f"find_support_{st.session_state.turn_count}"):
            st.session_state.escalation_pincode = pincode_input.strip()
            try:
                recommendations = escalation_agent.get_recommendations(
                    pincode=st.session_state.escalation_pincode or None,
                    consent_given=True,
                )
                st.session_state.escalation_recommendations = recommendations
                st.session_state.escalation_status = "shown"
                st.session_state.escalation_error = None
            except EscalationAgentError as exc:
                st.session_state.escalation_error = str(exc)
            st.rerun()

    elif status == "shown":
        recommendations = st.session_state.escalation_recommendations
        if st.session_state.escalation_error:
            st.error(st.session_state.escalation_error)
        elif recommendations:
            if not recommendations["exact_match"]:
                st.caption(
                    f"No exact match for pincode '{st.session_state.escalation_pincode}' — "
                    "showing all available sample listings instead."
                )

            if recommendations["hospitals"]:
                st.markdown("**Hospitals**")
                for h in recommendations["hospitals"]:
                    st.markdown(f"- {h['name']} — {h['phone']} ({h['address']})")

            if recommendations["psychologists"]:
                st.markdown("**Psychologists**")
                for p in recommendations["psychologists"]:
                    st.markdown(f"- {p['name']} — {p['phone']} ({p['address']})")

            st.caption(
                "⚠️ Hospital and psychologist listings above are sample/demo data "
                "for this project, not verified real providers."
            )


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

if st.session_state.processing_error:
    if st.session_state.show_helpline:
        st.error(CHECK_IN_FAILED_MESSAGE)
        _render_helpline()
    else:
        st.error("Something went wrong while processing your last turn.")
    with st.expander("Details"):
        st.code(st.session_state.processing_error)


# --------------------------------------------------------------------------
# Latest turn display
# --------------------------------------------------------------------------

result = st.session_state.last_result

if result:
    emotion = result.get("emotion")
    risk_level = result.get("risk_level")
    summary = result.get("conversation_summary", "")
    response_text = result.get("response_text", "")

    if _is_high_risk(risk_level):
        _render_helpline()

    st.markdown("### 🗣️ What you said")
    st.markdown(
        f"<div class='wm-card wm-transcript'>{st.session_state.last_transcript}</div>",
        unsafe_allow_html=True,
    )

    # After a follow-up question there is no settled emotion, risk or summary yet.
    if result.get("route") != "follow_up":
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                f"""
                <div class="wm-card">
                    <h4>💛 Emotion</h4>
                    <p style="font-size:1.3rem; margin:0;">
                        {_emotion_label(emotion)}
                    </p>
                    <p style="margin:0.4rem 0 0 0;">
                        Stress score:
                        <b>{_emotion_stress(emotion)}</b>
                        &nbsp;·&nbsp;
                        Confidence:
                        <b>{_emotion_confidence(emotion)}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(
                f"""
                <div class="wm-card">
                    <h4>⚠️ Risk Level</h4>
                    <span class="wm-badge" style="background-color:{_risk_color(risk_level)};">
                        {_risk_label(risk_level)}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if _is_high_risk(risk_level):
            _render_escalation_block()

        st.markdown(
            f"""
            <div class="wm-card">
                <h4>📝 Conversation Summary</h4>
                <p style="margin:0;">{summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="wm-card">
            <h4>🤖 AURA's Response</h4>
            <p style="margin:0;">{response_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.last_response_audio:
        st.markdown("#### 🔊 Listen")
        st.audio(str(st.session_state.last_response_audio), format="audio/wav")
else:
    if st.session_state.turn_count == 0:
        st.info("Set your recording duration and press Start Recording to begin your first check-in.")
    else:
        st.info("🎙️ Ready when you are — press Start Recording to continue the conversation.")
# AURA

[![Checks](https://github.com/manoj21101/Aura/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/manoj21101/Aura/actions/workflows/checks.yml)

AURA is a voice-first wellness check-in assistant, built for a hackathon. You speak, and AURA transcribes what you said, estimates your emotion and stress level, assigns a risk level using fixed rules, and replies in text and speech.

> **AURA is a demo, not a medical device or crisis service.** If you need support in India, call Tele MANAS on **14416** or **1800-891-4416** (free, 24/7). In an emergency, call your local emergency number.

## How it works

AURA is a LangGraph workflow that takes a different path depending on the result of each step.

```mermaid
flowchart TD
    mic[Microphone recording] --> stt[Speech to text, then delete the recording]
    stt --> emotion["Detect emotion (LLM)"]
    emotion -- Failed --> failed[Show an error and the helpline]
    emotion -- OK --> risk["Score risk (fixed rules)"]

    risk -- High --> safety["Fixed safety message and helpline (no LLM)"]
    safety --> savehigh[Save a fixed summary]
    safety --> consent{User agrees to a local search?}
    consent -- Yes --> local[Ask for pincode, show sample listings]

    risk -- "Not high, low confidence" --> follow[Ask one follow-up question]
    follow -. "answer is added to the first message" .-> mic

    risk -- "Not high, confident" --> memory["Load recent summaries (SQLite)"]
    memory --> reflection["Summarise this check-in (LLM)"]
    reflection --> response["Write a reply (LLM)"]
    response --> save["Save the summary (SQLite)"]
```

- **Risk is decided by rules, not by the LLM.** The LLM returns an emotion label and a stress score from 0 to 1. A score of 0.7 or more, or a label of `anxious` or `burnt_out`, is high risk. A score of 0.4 or more is moderate.
- **High-risk replies are written in advance.** AURA makes no more LLM calls once a message is high risk, so the wording is predictable and an LLM or database failure can't block the helpline.
- **AURA asks when it isn't sure.** If the risk isn't high and the model's confidence is below 0.7, AURA asks one follow-up question, at most once per check-in.
- **A failure is never treated as low risk.** If a message can't be analysed, AURA shows an error and the helpline.
- **LLM output is validated.** If the JSON is invalid, AURA asks the model again and includes the error.
- **Models can fall back.** If a model has no credit, doesn't exist or is rate limited, AURA moves straight to the next one in `LLM_MODEL`. Temporary errors are retried first.

## Setup

You need **Python 3.11**, a microphone, and an API key for any OpenAI-compatible provider. Spoken replies need macOS; elsewhere, replies appear as text only.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Open `.env`, add your API key and check the model name. Then start the app:

```bash
.venv/bin/python -m streamlit run app.py
```

## Tests

These use fakes, so they need no API key, microphone or internet access:

```bash
.venv/bin/python tests/test_safety_privacy.py -v
.venv/bin/python tests/test_llm_fallback.py -v
.venv/bin/python tests/test_routing.py -v
```

To run the lint check:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m ruff check .
```

GitHub Actions runs these checks, plus a database test, on every push and pull request. See [`checks.yml`](.github/workflows/checks.yml).

## Evaluation

The early and current emotion prompts were compared on 50 synthetic messages that were not used to tune the prompt. Both ran on `openai/gpt-oss-20b`.

| Measure | Early prompt | Current prompt |
|---|---|---|
| Moderate messages wrongly marked high | 9/18 (50%) | **4/18 (22%)** |
| High-risk messages caught | 14/14 | **14/14** |
| Risk accuracy | 39/50 (78%) | **42/50 (84%)** |
| Emotion accuracy | 46/50 (92%) | **47/50 (94%)** |

To repeat the comparison (this makes real LLM calls):

```bash
.venv/bin/python tests/compare_prompts.py --pause 20          # 50 test messages
.venv/bin/python tests/compare_prompts.py --dev --pause 20    # 32 tuning messages
```

Finished answers are saved and reused. Add `--fresh` to run everything again.

## Privacy

- The app deletes each microphone recording once transcription finishes, even if it fails.
- The database stores a short summary, emotion, stress score, risk level and time for each check-in. It does not store transcripts. High-risk check-ins get a fixed summary with no personal details.
- Transcripts stay in memory for the current browser session, so they can be shown on screen.
- Text is sent to your LLM provider. Audio is sent to the speech service unless you use `WHISPER_PROVIDER=local`.
- Spoken replies are saved in `assets/tts_output` and are not deleted automatically.
- The manual scripts `mic_test_sd.py` and `tests/live_voice_chat.py` keep their recordings.

## Known limits

- **The test set is small, synthetic and AI-drafted.** It is not fully blind for distress, because the same AI assistant wrote the messages and the distress rule. It does not show that AURA is safe for real people in crisis.
- **Every `anxious` message is marked high risk**, even when stress is low. This caused all 4 remaining false alarms among the moderate messages. These people now get the fixed safety message instead of a personal reply.
- **3 moderate messages were rated low** by the current prompt.
- **The follow-up rule has not been evaluated.** The 0.7 limit is a cautious starting point. LLMs report their own confidence, which is often unreliable, and it never fell below 0.7 in an earlier run on the 32 tuning messages.
- **There is no login.** Anyone using the app can type any employee ID, and AURA will use that person's saved summaries in its replies.
- **Text-to-speech works only on macOS**, and recording uses the microphone of the computer running the app, so AURA can't be hosted for remote users as it is.
- **Hospital and psychologist listings are sample data**, not real providers.

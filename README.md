# AURA

[![Checks](https://github.com/manoj21101/Aura/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/manoj21101/Aura/actions/workflows/checks.yml)

AURA is a voice-first wellness check-in assistant, built for a hackathon. You speak, and AURA transcribes what you said, estimates your emotion and stress level, assigns a risk level using fixed rules, and replies in text and speech.

> **AURA is a demo, not a medical device or crisis service.** If you need support in India, call Tele MANAS on **14416** or **1800-891-4416** (free, 24/7). In an emergency, call your local emergency number.

There are two ways to use it:

| | Web app | Streamlit app |
|---|---|---|
| Runs with | FastAPI and Docker | Streamlit |
| Microphone and voice | In your browser | On your Mac |
| Memory of past check-ins | None, it saves nothing | SQLite database |
| Local support search | No | Yes, with sample listings |

Both are for private use on your own computer.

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

The diagram shows the Streamlit app. The web app uses the same workflow without the memory, summary, saving and local search steps.

- **Risk is decided by rules, not by the LLM.** The LLM returns an emotion label and a stress score from 0 to 1. A score of 0.7 or more, or a label of `anxious` or `burnt_out`, is high risk. A score of 0.4 or more is moderate.
- **High-risk replies are written in advance.** AURA makes no more LLM calls once a message is high risk, so the wording is predictable and an LLM or database failure can't block the helpline.
- **AURA asks when it isn't sure.** If the risk isn't high and the model's confidence is below 0.7, AURA asks one follow-up question, at most once per check-in.
- **A failure is never treated as low risk.** If a message can't be analysed, AURA shows an error and the helpline.
- **LLM output is validated.** If the JSON is invalid, AURA asks the model again and includes the error.
- **Models can fall back.** If a model has no credit, doesn't exist or is rate limited, AURA moves straight to the next one in `LLM_MODEL`. Temporary errors are retried first.

## Setup

You need an API key for any OpenAI-compatible provider. Copy the example settings, then add your key and check the model name:

```bash
cp .env.example .env
```

### Web app with Docker

```bash
docker build -t aura-web .
docker run --rm --name aura -p 127.0.0.1:8000:8000 --env-file .env --read-only --tmpfs /tmp aura-web
```

Open <http://localhost:8000> and press Ctrl+C in the terminal to stop it.

- `127.0.0.1` means only your own computer can open it. Don't remove it: the app has no login.
- `--read-only --tmpfs /tmp` means the container can't write to disk. Recordings stay in memory until they are transcribed.
- The key is passed in when the container starts, so it is never part of the image.
- Docker reads `.env` literally, so don't put quotes or comments on the same line as a value.

### Web app without Docker

You need **Python 3.11**.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

With `WHISPER_PROVIDER=google_free`, Linux also needs the `flac` package. The Docker image includes it.

### Streamlit app

You need **Python 3.11** and a microphone. Spoken replies need macOS; elsewhere, replies appear as text only.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address localhost
```

### Web app endpoints

| Endpoint | What it does | Limits |
|---|---|---|
| `GET /health` | Says whether the server is running, without calling the LLM | |
| `POST /api/transcribe` | Turns a 16-bit mono WAV recording into text | 2 MB, 31 seconds |
| `POST /api/check-in` | Returns the route, reply, emotion and risk | 4,000 characters |

Both `POST` endpoints stop waiting after 60 seconds.

## Tests

These use fakes, so they need no API key, microphone or internet access:

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-web.txt
.venv/bin/python tests/test_safety_privacy.py -v
.venv/bin/python tests/test_llm_fallback.py -v
.venv/bin/python tests/test_routing.py -v
.venv/bin/python tests/test_web.py -v
```

To run the lint check:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m ruff check .
```

GitHub Actions runs these checks, plus a database test and a Docker build, on every push and pull request. See [`checks.yml`](.github/workflows/checks.yml).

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

**Web app**

- It saves nothing: no database, transcripts, recordings or employee IDs.
- Its logs hold only response times, routes and error types, never what someone said.

**Streamlit app**

- The app deletes each microphone recording once transcription finishes, even if it fails.
- The database stores a short summary, emotion, stress score, risk level and time for each check-in. It does not store transcripts. High-risk check-ins get a fixed summary with no personal details.
- Transcripts stay in memory for the current browser session, so they can be shown on screen.
- Spoken replies are saved in `assets/tts_output` and are not deleted automatically.
- The manual scripts `mic_test_sd.py` and `tests/live_voice_chat.py` keep their recordings.

**Both**

- Text is sent to your LLM provider. Audio is sent to the speech service unless you use `WHISPER_PROVIDER=local`.
- Some browsers use an online voice to read replies aloud, which can send the reply text to the browser maker.

## Known limits

- **The test set is small, synthetic and AI-drafted.** It is not fully blind for distress, because the same AI assistant wrote the messages and the distress rule. It does not show that AURA is safe for real people in crisis.
- **Every `anxious` message is marked high risk**, even when stress is low. This caused all 4 remaining false alarms among the moderate messages. These people now get the fixed safety message instead of a personal reply.
- **3 moderate messages were rated low** by the current prompt.
- **The follow-up rule has not been evaluated.** The 0.7 limit is a cautious starting point. LLMs report their own confidence, which is often unreliable, and it never fell below 0.7 in an earlier run on the 32 tuning messages.
- **There is no login**, so neither app is safe to put online as it is. In the Streamlit app, anyone can type any employee ID, and AURA will use that person's saved summaries in its replies.
- **The web app's time limit stops waiting, not the work.** A slow LLM call can finish in the background after the user has seen an error.
- **The Streamlit app's voice works only on macOS.**
- **Hospital and psychologist listings are sample data**, not real providers.

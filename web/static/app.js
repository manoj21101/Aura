// Records in the browser, sends the audio to the server and shows the reply.
// Nothing is stored: messages are kept only in the variables below.

const MAX_SECONDS = 30;
const SAMPLE_RATE = 16000;

const $ = (id) => document.getElementById(id);
let recorder = null;
let timer = null;
let pendingMessage = null; // the first message, while AURA waits for an answer

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

// --- Recording ---

async function startRecording() {
  stopSpeaking();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    setStatus("I can't use the microphone. Please allow it in your browser and try again.", true);
    return;
  }

  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => {
    clearInterval(timer);
    stream.getTracks().forEach((track) => track.stop()); // turns the microphone off
    const recording = new Blob(chunks, { type: recorder.mimeType });
    recorder = null;
    $("record").textContent = "Start recording";
    $("record").classList.remove("recording");
    checkIn(recording);
  };
  recorder.start();

  let secondsLeft = MAX_SECONDS;
  $("record").textContent = "Stop and send";
  $("record").classList.add("recording");
  setStatus(`Listening. ${secondsLeft} seconds left.`);
  timer = setInterval(() => {
    secondsLeft -= 1;
    setStatus(`Listening. ${secondsLeft} seconds left.`);
    if (secondsLeft <= 0) stopRecording();
  }, 1000);
}

function stopRecording() {
  if (recorder && recorder.state === "recording") recorder.stop();
}

// Browsers record in different formats, so convert to 16 kHz mono WAV, which
// every speech service accepts.
async function toWav(recording) {
  const context = new AudioContext();
  const decoded = await context.decodeAudioData(await recording.arrayBuffer());
  await context.close();

  const length = Math.min(Math.ceil(decoded.duration * SAMPLE_RATE), MAX_SECONDS * SAMPLE_RATE);
  const offline = new OfflineAudioContext(1, length, SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const samples = (await offline.startRendering()).getChannelData(0);

  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (offset, value) => [...value].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); // size of the format block
  view.setUint16(20, 1, true); // uncompressed
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true); // bytes per second
  view.setUint16(32, 2, true); // bytes per sample
  view.setUint16(34, 16, true); // bits per sample
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, i) => {
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true);
  });
  return new Blob([view], { type: "audio/wav" });
}

// --- Talking to the server ---

async function post(path, body, type) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": type }, body });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "Something went wrong. Please try again.");
  return data;
}

async function checkIn(recording) {
  $("record").disabled = true;
  $("result").hidden = true; // never leave an old result beside a new error
  $("helpline").hidden = true;
  let heard = false;
  try {
    setStatus("Turning your voice into text...");
    const wav = await toWav(recording);
    const { text } = await post("/api/transcribe", wav, "audio/wav");
    heard = true;

    setStatus("Thinking...");
    const followUpAsked = pendingMessage !== null;
    const message = followUpAsked ? `${pendingMessage}\n${text}` : text;
    pendingMessage = null;
    const result = await post(
      "/api/check-in",
      JSON.stringify({ message, follow_up_asked: followUpAsked }),
      "application/json",
    );
    show(message, result);
  } catch (error) {
    // fetch() reports a lost connection as a TypeError with a technical message.
    const lost = error instanceof TypeError || error instanceof DOMException;
    setStatus(lost ? "Something went wrong. Please try again." : error.message, true);
    // Once AURA has heard a message, a failure means the risk is unknown.
    $("helpline").hidden = !heard;
  } finally {
    $("record").disabled = false;
  }
}

// --- Showing and reading the reply ---

function show(message, result) {
  // textContent, not innerHTML, so spoken or generated text can't run as code.
  $("said").textContent = message;
  $("reply").textContent = result.reply;
  $("details").textContent = result.emotion
    ? `Emotion: ${result.emotion.replace("_", " ")}. Stress: ${result.stress_score.toFixed(2)}. Risk: ${result.risk_level}.`
    : "";
  $("helpline").hidden = !result.show_helpline;
  $("result").hidden = false;

  if (result.route === "follow_up") {
    pendingMessage = message;
    $("record").textContent = "Record your answer";
    setStatus("AURA asked you a question.");
  } else {
    setStatus("Up to 30 seconds.");
  }
  if ($("aloud").checked) speak(result.reply);
}

function speak(text) {
  if (!("speechSynthesis" in window)) return;
  const speech = new SpeechSynthesisUtterance(text);
  speech.lang = "en-IN";
  speechSynthesis.speak(speech);
}

function stopSpeaking() {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

// --- Buttons ---

$("record").addEventListener("click", () => (recorder ? stopRecording() : startRecording()));
$("stop").addEventListener("click", stopSpeaking);
$("restart").addEventListener("click", () => {
  stopSpeaking();
  pendingMessage = null;
  $("result").hidden = true;
  $("helpline").hidden = true;
  $("record").textContent = "Start recording";
  setStatus("Up to 30 seconds.");
});

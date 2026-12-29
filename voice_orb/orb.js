// Hands-free voice loop: listen, detect the end of speech, send it to Python, play the
// spoken reply sentence by sentence, then listen again.
//
// Python writes each reply into a hidden container: a ".va-turn" marker, one ".va-clip" per
// sentence, then ".va-done" with the number of clips. All carry a turn number, because
// Streamlit leaves the previous reply's elements in place until new ones replace them.

const LABELS = {
  idle: ["Tap to talk", "Tap once, then just speak. I'll listen again after each answer."],
  listening: ["Listening…", "Pause when you've finished. Tap to send sooner."],
  thinking: ["Thinking…", "Finding the answer in your sources. Tap to ask something else."],
  speaking: ["Speaking…", "Tap to interrupt."],
};
const RATE = 16000;
const SILENCE_MS = 1100; // a pause this long ends the question
const MAX_SPEECH_MS = 30000;
const GIVE_UP_MS = 30000; // turn the microphone off if nobody speaks
const REPLY_TIMEOUT_MS = 180000;

function toWav(frames, inputRate) {
  const input = new Float32Array(frames.reduce((n, f) => n + f.length, 0));
  let at = 0;
  for (const f of frames) { input.set(f, at); at += f.length; }
  const step = inputRate / RATE;
  const count = Math.floor(input.length / step);
  const view = new DataView(new ArrayBuffer(44 + count * 2));
  const text = (pos, s) => [...s].forEach((c, i) => view.setUint8(pos + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + count * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, count * 2, true);
  for (let i = 0; i < count; i++) {
    // Average the samples being merged, which avoids harsh aliasing.
    const from = Math.floor(i * step), to = Math.max(from + 1, Math.floor((i + 1) * step));
    let sum = 0;
    for (let j = from; j < to; j++) sum += input[j];
    const s = Math.max(-1, Math.min(1, sum / (to - from)));
    view.setInt16(44 + i * 2, s * 32767, true);
  }
  const bytes = new Uint8Array(view.buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(binary);
}

function latestTurn() {
  const turns = [...document.querySelectorAll(".va-turn")].map((el) => Number(el.dataset.turn));
  return Math.max(0, ...turns);
}

function parts(kind, turn) {
  return [...document.querySelectorAll(`.${kind}[data-turn="${turn}"]`)];
}

class VoiceLoop {
  constructor(root) {
    this.root = root;
    this.orb = root.querySelector(".orb");
    this.endButton = root.querySelector(".end");
    this.active = false; // true during a hands-free conversation
    this.turn = latestTurn(); // never replay an old answer
    this.closed = true;
    this.queue = [];
    this.seen = 0;
    this.orb.onclick = () => this.tap();
    this.endButton.onclick = () => this.stop();
    // Browsers only allow sound after a click or key press, so unlock it on the first one.
    this.unlock = () => this.audio();
    document.addEventListener("pointerdown", this.unlock);
    document.addEventListener("keydown", this.unlock);
    this.timer = setInterval(() => this.watch(), 120);
    this.setState("idle");
  }

  audio() {
    this.ctx ??= new AudioContext();
    if (this.ctx.state === "suspended") this.ctx.resume();
    return this.ctx;
  }

  setState(state, hint) {
    this.state = state;
    this.since = performance.now();
    this.root.dataset.state = state;
    this.root.querySelector(".status").textContent = LABELS[state][0];
    this.root.querySelector(".hint").textContent = hint || LABELS[state][1];
    this.orb.setAttribute("aria-label", LABELS[state][0]);
    this.endButton.hidden = !this.active;
    this.level(0);
  }

  level(value) {
    this.root.style.setProperty("--level", Math.min(1, value).toFixed(3));
  }

  async tap() {
    if (this.state === "idle") return this.start();
    if (this.state === "listening") return this.heard ? this.send() : this.stop();
    this.silence(); // thinking or speaking: drop this reply and listen
    return this.start();
  }

  async start() {
    this.audio();
    try {
      this.stream ??= await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch {
      this.active = false;
      this.setState("idle", "I can't use the microphone. Allow it in your browser, or type below.");
      return;
    }
    if (!this.processor) {
      // ScriptProcessor is old, but works everywhere without loading a separate file.
      this.processor = this.ctx.createScriptProcessor(2048, 1, 1);
      this.processor.onaudioprocess = (e) => this.capture(e.inputBuffer.getChannelData(0));
      const mute = this.ctx.createGain();
      mute.gain.value = 0;
      this.ctx.createMediaStreamSource(this.stream).connect(this.processor);
      this.processor.connect(mute).connect(this.ctx.destination);
    }
    this.active = true;
    this.listen();
  }

  listen(hint) {
    this.frames = [];
    this.heard = false;
    this.loud = 0;
    this.lastLoud = 0;
    this.noise = 0.004;
    this.setState("listening", hint);
  }

  capture(samples) {
    if (this.state !== "listening") return;
    const now = performance.now();
    const rms = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
    this.level(rms * 6);
    this.frames.push(new Float32Array(samples));
    const threshold = Math.max(0.01, this.noise * 3);
    if (rms > (this.heard ? threshold * 0.7 : threshold)) {
      this.loud += 1;
      this.lastLoud = now;
      if (!this.heard && this.loud >= 4) { this.heard = true; this.speechStart = now; }
    } else if (!this.heard) {
      this.loud = 0;
      this.noise = this.noise * 0.95 + rms * 0.05; // learn the room's background noise
    }
    if (!this.heard) {
      if (this.frames.length > 16) this.frames.shift(); // keep the start of the first word
      if (now - this.since > GIVE_UP_MS) this.stop("I stopped listening. Tap to talk again.");
    } else if (now - this.lastLoud > SILENCE_MS || now - this.speechStart > MAX_SPEECH_MS) {
      this.send();
    }
  }

  send() {
    const wav = toWav(this.frames, this.ctx.sampleRate);
    this.frames = [];
    this.setState("thinking");
    this.sendSpeech(wav);
  }

  watch() {
    const turn = latestTurn();
    if (turn > this.turn) {
      Object.assign(this, { turn, seen: 0, closed: false, queue: [] });
      this.setState("thinking");
    }
    if (this.closed) {
      if (this.state === "thinking" && performance.now() - this.since > REPLY_TIMEOUT_MS) {
        this.stop("That took too long. Tap to try again.");
      }
      return;
    }
    for (const clip of parts("va-clip", this.turn).slice(this.seen)) {
      this.queue.push(this.decode(clip.dataset.wav));
      this.seen += 1;
    }
    if (this.playing) return;
    if (this.queue.length) return void this.play(this.queue.shift());
    const [done] = parts("va-done", this.turn);
    const removed = turn !== this.turn; // the page moved on, so nothing more is coming
    if (!removed && !(done && this.seen >= Number(done.dataset.count))) return;
    this.closed = true;
    if (this.active && !done?.dataset.end) this.listen(done?.dataset.note);
    else this.stop(done?.dataset.note);
  }

  decode(base64) {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    return this.audio().decodeAudioData(bytes.buffer);
  }

  async play(loading) {
    const token = (this.playing = {});
    try {
      const buffer = await loading;
      if (this.playing !== token) return; // interrupted while loading
      const source = this.ctx.createBufferSource();
      const meter = this.ctx.createAnalyser();
      meter.fftSize = 512;
      source.buffer = buffer;
      source.connect(meter).connect(this.ctx.destination);
      this.source = source;
      if (this.state !== "speaking") this.setState("speaking");
      const wave = new Float32Array(meter.fftSize);
      const draw = () => {
        if (this.playing !== token) return;
        meter.getFloatTimeDomainData(wave);
        this.level(Math.sqrt(wave.reduce((s, v) => s + v * v, 0) / wave.length) * 5);
        requestAnimationFrame(draw);
      };
      draw();
      await new Promise((resolve) => { source.onended = resolve; source.start(); });
    } catch (error) {
      console.warn("Couldn't play part of the reply", error);
    }
    if (this.playing === token) this.playing = null;
  }

  silence() {
    this.closed = true; // ignore the rest of this reply
    this.queue = [];
    this.playing = null;
    try { this.source?.stop(); } catch { /* already stopped */ }
  }

  stop(hint) {
    this.silence();
    this.active = false;
    this.stream?.getTracks().forEach((track) => track.stop()); // turns off the mic light
    this.processor?.disconnect();
    this.stream = this.processor = null;
    this.setState("idle", hint);
  }

  destroy() {
    this.stop();
    clearInterval(this.timer);
    document.removeEventListener("pointerdown", this.unlock);
    document.removeEventListener("keydown", this.unlock);
    this.ctx?.close();
  }
}

export default function ({ parentElement, setTriggerValue }) {
  const root = parentElement.querySelector(".va");
  root.loop ??= new VoiceLoop(root); // reruns must not restart the conversation
  root.loop.sendSpeech = (wav) => setTriggerValue("speech", wav);
  return () => setTimeout(() => {
    if (!root.isConnected) root.loop?.destroy();
  }, 500);
}

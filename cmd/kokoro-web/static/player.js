// Fetching speech, and playing it while the rest is still being made.

// speak asks the server to speak, and calls onPassage with each passage
// {text, phonemes, samples} as it arrives.  samples is an Int16Array.
export async function speak(request, signal, onPassage) {
  const response = await fetch('api/speak', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok) throw new Error((await response.text()).trim());
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  // A passage is a long line, so keep its parts apart until it's all there.
  let parts = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = value.split('\n');
    for (const line of lines.slice(0, -1)) {
      const passage = JSON.parse(parts.join('') + line);
      parts = [];
      if (passage.error) throw new Error(passage.error);
      onPassage({ text: passage.text, phonemes: passage.phonemes, samples: decode(passage.audio) });
    }
    parts.push(lines.at(-1));
  }
}

function decode(base64) {
  const binary = atob(base64);
  const view = new DataView(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i++) view.setUint8(i, binary.charCodeAt(i));
  const samples = new Int16Array(binary.length / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(2 * i, true);
  return samples;
}

// Player plays passages one after another.  Make it while handling a click, or
// the browser may not let it play.
export class Player {
  constructor(sampleRate) {
    this.sampleRate = sampleRate;
    this.context = new AudioContext();
    this.starts = [];
    this.end = 0;
  }

  add(samples) {
    const buffer = this.context.createBuffer(1, samples.length, this.sampleRate);
    buffer.copyToChannel(Float32Array.from(samples, (s) => s / 32768), 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const start = Math.max(this.end, this.context.currentTime + 0.05);
    source.start(start);
    this.starts.push(start);
    this.end = start + buffer.duration;
  }

  // The index of the passage that's playing, or -1.
  get current() {
    const now = this.context.currentTime;
    return now < this.end ? this.starts.findLastIndex((start) => start <= now) : -1;
  }

  // Whether everything so far has been played.
  get finished() {
    return this.context.currentTime >= this.end;
  }

  close() {
    this.context.close();
  }
}

// wav returns a WAV file of passages.
export function wav(passages, sampleRate) {
  const size = passages.reduce((n, p) => n + 2 * p.samples.length, 0);
  const view = new DataView(new ArrayBuffer(44 + size));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + size, true);
  text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // channels
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, 2 * sampleRate, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, size, true);
  let at = 44;
  for (const { samples } of passages) {
    for (const s of samples) {
      view.setInt16(at, s, true);
      at += 2;
    }
  }
  return new Blob([view], { type: 'audio/wav' });
}

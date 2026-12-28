import { Player, speak, wav } from './player.js';

const e = React.createElement;
const { useEffect, useRef, useState } = React;

const SAMPLE = `Hello! This is a small text-to-speech model, running in Go.

It knows the record you play from the songs you record, and it can read $3.50, or January 3rd, 1984.`;

// af_heart is Heart, a female voice.
function voiceLabel(name) {
  const [kind, rest] = name.split('_');
  return `${rest[0].toUpperCase()}${rest.slice(1)} (${kind[1] === 'f' ? 'female' : 'male'})`;
}

const seconds = (n) => `${n.toFixed(1)} s`;

function App({ config }) {
  const [text, setText] = useState(SAMPLE);
  const [voice, setVoice] = useState(config.voices.includes('af_heart') ? 'af_heart' : config.voices[0]);
  const [speed, setSpeed] = useState(1);
  const [state, setState] = useState('idle'); // or 'waiting' or 'playing'
  const [passages, setPassages] = useState([]);
  const [complete, setComplete] = useState(false);
  const [current, setCurrent] = useState(-1);
  const [error, setError] = useState('');
  const session = useRef(null); // {abort, player} while speaking

  function stop() {
    if (!session.current) return;
    session.current.abort.abort();
    session.current.player.close();
    session.current = null;
    setState('idle');
    setCurrent(-1);
  }
  useEffect(() => stop, []);

  async function start() {
    stop();
    const abort = new AbortController();
    const player = new Player(config.sampleRate);
    const mine = { abort, player, received: false };
    session.current = mine;
    setState('waiting');
    setPassages([]);
    setComplete(false);
    setError('');
    try {
      await speak({ text, voice, speed }, abort.signal, (passage) => {
        if (session.current !== mine) return;
        player.add(passage.samples);
        setPassages((all) => [...all, passage]);
        setState('playing');
      });
      if (session.current === mine) setComplete(true);
    } catch (err) {
      if (session.current !== mine) return; // it was stopped
      setError(err instanceof TypeError ? "Can't reach the server." : err.message);
    }
    mine.received = true;
  }

  // Follow the playback.
  useEffect(() => {
    if (state === 'idle') return undefined;
    const timer = setInterval(() => {
      const s = session.current;
      if (!s) return;
      setCurrent(s.player.current);
      if (s.received && s.player.finished) stop();
    }, 100);
    return () => clearInterval(timer);
  }, [state]);

  function save() {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(wav(passages, config.sampleRate));
    link.download = 'kokoro.wav';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }

  const tooLong = [...text].length > config.maxText;
  const canSpeak = text.trim() !== '' && !tooLong;
  const total = passages.reduce((n, p) => n + p.samples.length, 0) / config.sampleRate;
  let status = '';
  if (tooLong) status = `The text is too long. The most is ${config.maxText} characters.`;
  else if (state === 'waiting') status = 'Getting ready…';
  else if (complete) status = `${seconds(total)} of speech`;
  else if (passages.length > 0 && state !== 'idle') status = `${seconds(total)} of speech so far`;

  return e('main', null,
    e('h1', null, 'Kokoro'),
    e('label', { htmlFor: 'text' }, 'Text to speak'),
    e('textarea', {
      id: 'text', value: text, rows: 7, autoFocus: true,
      onChange: (ev) => setText(ev.target.value),
      onKeyDown: (ev) => {
        if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey) && canSpeak) {
          ev.preventDefault();
          start();
        }
      },
    }),
    e('div', { className: 'controls' },
      e('label', null, 'Voice',
        e('select', { value: voice, onChange: (ev) => setVoice(ev.target.value) },
          config.voices.map((v) => e('option', { key: v, value: v }, voiceLabel(v))))),
      e('label', null, `Speed: ${speed.toFixed(1)}×`,
        e('input', {
          type: 'range', min: config.minSpeed, max: config.maxSpeed, step: 0.1, value: speed,
          onChange: (ev) => setSpeed(Number(ev.target.value)),
        })),
      state === 'idle'
        ? e('button', { className: 'primary', disabled: !canSpeak, onClick: start, title: 'Ctrl+Enter' }, 'Speak')
        : e('button', { className: 'primary', onClick: stop }, 'Stop')),
    error && e('p', { className: 'error', role: 'alert' }, error),
    e('div', { className: 'status' },
      e('p', { role: 'status' }, status),
      complete && e('button', { onClick: save }, 'Save as WAV')),
    e('ol', null, passages.map((p, i) =>
      e('li', { key: i, className: i === current ? 'current' : undefined },
        e('p', null, p.text),
        e('p', { className: 'phonemes', lang: 'en-fonipa' }, p.phonemes)))));
}

const root = document.getElementById('root');
try {
  const response = await fetch('api/config');
  if (!response.ok) throw new Error(response.statusText);
  ReactDOM.createRoot(root).render(e(App, { config: await response.json() }));
} catch {
  root.textContent = "Can't reach the server. Is kokoro-web running?";
}

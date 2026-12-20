const $ = (id) => document.getElementById(id);
const MAX_BYTES = 15 * 1024 * 1024;
const MAX_RECORD_SECONDS = 60;
const RESULTS = {
  fake: ['This sounds AI-generated', 'The clip has patterns typical of synthetic speech.'],
  real: ['This sounds like a real person', 'We didn’t find the usual traces of synthetic speech. That isn’t proof the clip is genuine.'],
  unsure: ['We can’t tell', 'This clip falls between the real and AI voices the detector has been tested on. A longer or cleaner recording may help.'],
};
let recorder = null;
let playerUrl = null;

const track = (name) => fetch(`/api/event/${name}`, { method: 'POST' }).catch(() => {});

function show(id) {
  for (const s of ['input', 'status', 'result']) $(s).hidden = s !== id;
}

function fail(message) {
  show('input');
  $('error').textContent = message;
  $('error').hidden = false;
}

async function check(blob, source) {
  $('error').hidden = true;
  if (blob.size > MAX_BYTES) return fail('That file is over 15 MB. Trim it to the part you want checked.');
  $('status').textContent = 'Listening to the clip. This usually takes under 30 seconds.';
  show('status');
  let res;
  let body;
  try {
    res = await fetch(`/api/check?source=${source}`, { method: 'POST', body: blob, headers: { 'Content-Type': 'application/octet-stream' } });
    body = await res.json();
  } catch {
    return fail('Couldn’t reach the server. Check your connection and try again.');
  }
  if (!res.ok) return fail(typeof body.detail === 'string' ? body.detail : 'Something went wrong. Try again.');
  render(body, blob);
}

// Each verdict owns a third of the bar, so the marker always sits under its own label.
function position(verdict, pct) {
  if (verdict === 'real') return (pct / 10) * 33;
  if (verdict === 'fake') return 67 + ((pct - 90) / 10) * 33;
  return 33.5 + ((pct - 10) / 80) * 33;
}

function render({ verdict, fake_pct: pct, seconds }, blob) {
  const [title, meaning] = RESULTS[verdict];
  $('verdict').textContent = title;
  $('meaning').textContent = meaning;
  $('marker').style.left = `${Math.min(98, Math.max(2, position(verdict, pct)))}%`;
  const n = Math.round(pct);
  const count = n < 1 ? 'fewer than 1' : n > 99 ? 'more than 99' : `about ${n}`;
  $('odds').textContent = `In public tests with equal numbers of real and AI voices, ${count} in 100 clips that scored like this were AI.`;
  $('short').hidden = seconds >= 4;
  if (playerUrl) URL.revokeObjectURL(playerUrl);
  playerUrl = URL.createObjectURL(blob);
  $('player').src = playerUrl;
  $('feedback').hidden = false;
  $('thanks').hidden = true;
  show('result');
  $('result').focus();
}

$('file').addEventListener('change', (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) check(file, 'upload');
});

const drop = $('drop');
for (const type of ['dragover', 'dragleave', 'drop']) {
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.toggle('over', type === 'dragover');
    if (type === 'drop' && e.dataTransfer.files[0]) check(e.dataTransfer.files[0], 'upload');
  });
}

$('record').addEventListener('click', async () => {
  if (recorder) return recorder.stop();
  $('error').hidden = true;
  let stream;
  try {
    // Browser voice clean-up alters the signal the detector listens to, so ask for it to be off.
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch {
    return fail('Couldn’t use the microphone. Allow access in your browser, or choose a file instead.');
  }
  const chunks = [];
  const started = Date.now();
  recorder = new MediaRecorder(stream);
  const tick = setInterval(() => {
    const s = Math.floor((Date.now() - started) / 1000);
    $('record').textContent = `Stop and check (${s}s)`;
    if (s >= MAX_RECORD_SECONDS && recorder) recorder.stop();
  }, 250);
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = () => {
    clearInterval(tick);
    stream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(chunks, { type: recorder.mimeType });
    recorder = null;
    $('record').textContent = 'Record a clip';
    $('record').classList.remove('on');
    check(blob, 'mic');
  };
  recorder.start();
  $('record').textContent = 'Stop and check (0s)';
  $('record').classList.add('on');
});

document.querySelectorAll('[data-sample]').forEach((b) => b.addEventListener('click', async () => {
  try {
    const res = await fetch(`/sample-${b.dataset.sample}.mp3`);
    if (!res.ok) throw new Error(res.status);
    check(await res.blob(), 'sample');
  } catch {
    fail('Couldn’t load the example. Try again.');
  }
}));

document.querySelectorAll('[data-event]').forEach((b) => b.addEventListener('click', () => {
  track(b.dataset.event);
  const own = b.closest('#feedback');
  (own || b).hidden = true;
  $(own ? 'thanks' : 'more-thanks').hidden = false;
}));

$('again').addEventListener('click', () => { $('player').pause(); show('input'); });

$('share').addEventListener('click', async () => {
  const url = location.origin;
  try {
    if (navigator.share) await navigator.share({ title: 'Voice Check', text: 'Check whether a voice note is real or AI-generated.', url });
    else {
      await navigator.clipboard.writeText(url);
      $('share').textContent = 'Link copied';
    }
    track('share');
  } catch { /* the visitor closed the share sheet */ }
});

track('view');

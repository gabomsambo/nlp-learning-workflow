const core = window.LinguisticsSoundCore;
let context = null;
let live = null;
let lastSource = null;
function audioContext() {
  const Audio = window.AudioContext || window.webkitAudioContext;
  if (!Audio) throw new Error('This browser does not support live audio.');
  if (!context) context = new Audio();
  return context;
}
async function ready() {
  const ctx = audioContext();
  if (ctx.state === 'suspended') await ctx.resume();
  return ctx;
}
function stop() {
  if (live) {
    const active = live;
    live = null;
    try { active.gain.gain.setTargetAtTime(0, context.currentTime, 0.025); active.osc.stop(context.currentTime + 0.08); } catch (e) {}
  }
  if (lastSource) { try { lastSource.stop(); } catch (e) {} lastSource = null; }
}
async function startVowel(f1, f2) {
  const ctx = await ready();
  stop();
  const oscillator = ctx.createOscillator();
  const master = ctx.createGain();
  const output = ctx.createGain();
  oscillator.type = 'sawtooth';
  oscillator.frequency.value = 120;
  master.gain.value = 0.3;
  const filters = [f1, f2, Math.max(2500, f2 + 420), 3500].map((frequency, index) => {
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();
    filter.type = 'bandpass';
    filter.frequency.value = frequency;
    filter.Q.value = frequency / [80, 100, 140, 220][index];
    gain.gain.value = [1, 0.75, 0.4, 0.15][index];
    oscillator.connect(filter); filter.connect(gain); gain.connect(master);
    return filter;
  });
  master.connect(output); output.gain.value = 0; output.gain.setTargetAtTime(0.55, ctx.currentTime, 0.03); output.connect(ctx.destination);
  oscillator.start(); live = { oscillator, gain: output, filters };
}
function tuneVowel(f1, f2) {
  if (!live || !context || context.state !== 'running') return;
  [f1, f2, Math.max(2500, f2 + 420), 3500].forEach((frequency, index) => {
    live.filters[index].frequency.setTargetAtTime(frequency, context.currentTime, 0.02);
  });
}
async function play(item) {
  const ctx = await ready();
  stop();
  const duration = Number(item && item.duration) || 0.62;
  const f1 = Number(item && item.f1) || 500;
  const f2 = Number(item && item.f2) || 1400;
  const buffer = ctx.createBuffer(1, Math.floor(duration * ctx.sampleRate), ctx.sampleRate);
  const data = buffer.getChannelData(0);
  let phase = 0, peak = 0;
  const voiceDelay = item && item.kind === 'bp' ? Math.max(0, Number(item.delay) || 0) : 0;
  for (let i = 0; i < data.length; i++) {
    const t = i / ctx.sampleRate;
    phase += (128 - 18 * t / duration) / ctx.sampleRate;
    if (phase >= 1) phase -= 1;
    const open = phase < 0.6 ? phase / 0.6 : 0;
    const voiced = t >= voiceDelay ? (open * open * (1 - open) * 4) * Math.sin(2 * Math.PI * 120 * (t - voiceDelay)) : 0;
    const noise = item && item.kind === 'bp' && t < Math.max(0.018, voiceDelay) ? (Math.random() - 0.5) * 0.7 : 0;
    const formant = Math.sin(2 * Math.PI * f1 * t) * 0.5 + Math.sin(2 * Math.PI * f2 * t) * 0.25 + Math.sin(2 * Math.PI * Math.max(2500, f2 + 420) * t) * 0.12;
    data[i] = (voiced + noise) * formant * Math.min(1, t / 0.01) * Math.min(1, (duration - t) / 0.08);
    peak = Math.max(peak, Math.abs(data[i]));
  }
  for (let i = 0; i < data.length; i++) data[i] *= 0.65 / (peak || 1);
  const source = ctx.createBufferSource(); source.buffer = buffer; source.connect(ctx.destination); source.start(); lastSource = source;
  source.onended = () => { if (lastSource === source) lastSource = null; };
}
export const sound = { play, startVowel, stop, tuneVowel };

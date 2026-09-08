"""Local workflow surfaces and the persistent training moon companion."""

from .pixel_art import PIXEL_STAR, feature_scene

PREFLIGHT_INTRO = """
<h1>Preflight</h1>
<p class="lede">What was proved, and what could not be. A check that had no way to
run says so rather than passing, so what is here is evidence and the gaps are named.</p>
<div class="flight-options">
  <section class="flight-option">
    <span class="flight-symbol" aria-hidden="true">⌕</span>
    <span class="flight-tag">READ &amp; CHECK</span>
    <h2>Check the plan</h2>
    <p>A quick look at your data, configuration, and machine.</p>
    <ul><li>Dataset and config checks</li><li>Machine readiness</li><li>No trainer launched</li></ul>
    <button class="ghost" data-fn="gate" data-arg="">Run quick pass <span aria-hidden="true">→</span></button>
  </section>
  <section class="flight-option flight-full">
    <span class="flight-symbol" aria-hidden="true">✦</span>
    <span class="flight-tag">RUN &amp; PROVE</span>
    <h2>Prove it can run</h2>
    <p>A small rehearsal on the hardware you will actually use.</p>
    <ul><li>Real training steps and telemetry</li><li>Checkpoint restore in a fresh process</li><li>Cost projection and a gate receipt</li></ul>
    <button data-fn="gate" data-arg="full">Run full gate <span aria-hidden="true">→</span></button>
  </section>
</div>
<div class="workflow-status"><span class="setup-dot" aria-hidden="true"></span>
  <span id="hint" role="status">Uses your saved setup. The full gate launches your trainer.</span>
  <a href="/plan">Edit setup</a></div>
<div id="out"></div>
"""

PREFLIGHT_INTRO = (PREFLIGHT_INTRO
    .replace('<span class="flight-symbol" aria-hidden="true">⌕</span>', feature_scene("check"))
    .replace('<span class="flight-symbol" aria-hidden="true">✦</span>', feature_scene("prove")))

# This decoration stays mounted while status HTML updates, so polling cannot
# restart its animation. Actual progress continues to use the shared phase moon.
MOON_COMPANION = """
<div class="moon-scene" id="moon-scene" data-state="idle">
  <div class="orbit-art" aria-hidden="true">
    <span class="pixel-star star-one">✦</span><span class="pixel-star star-two">+</span>
    <span class="pixel-star star-three">✧</span><span class="pixel-star star-four">+</span>
    <svg class="moon-pal" viewBox="0 0 32 32" focusable="false" shape-rendering="crispEdges">
      <path class="pal-body" d="M11 2h10v2h4v3h3v4h2v10h-2v4h-3v3h-4v2H11v-2H7v-3H4v-4H2V11h2V7h3V4h4Z"/>
      <path class="pal-shade" d="M7 7v14h3v4h5v3h6v2H11v-2H7v-3H4v-4H2V11h2V7Z"/>
      <path class="pal-crater" d="M12 5h4v3h-4ZM23 10h3v4h-3ZM18 24h5v2h-5Z"/>
      <g class="pal-eyes"><path d="M11 14h2v3h-2ZM21 14h2v3h-2Z"/></g>
      <path class="pal-smile" d="M15 19h2v1h2v-1h2v2h-2v1h-2v-1h-2Z"/>
      <path class="pal-cheeks" d="M9 18h3v1H9ZM23 18h3v1h-3Z"/>
    </svg>
    <span class="moon-shadow"></span>
  </div>
  <div class="scene-caption"><span class="flight-tag" id="scene-label">STANDING BY</span>
    <p id="scene-note">One small run. Every step on the record.</p>
    <p class="moon-why" id="moon-why" role="status" aria-live="polite"></p></div>
</div>
"""

MOON_COMPANION = (MOON_COMPANION.replace('>✦</span>', '>' + PIXEL_STAR + '</span>')
                  .replace('>✧</span>', '>' + PIXEL_STAR + '</span>')
                  .replace('>+</span>', '>' + PIXEL_STAR + '</span>'))

TRAINING_INTRO = """
<h1>Run</h1>
<p class="lede">What happened, as it happens: the steps, the loss, the checkpoints as they
land, and every decision the supervisor made along the way.</p>
<div class="training-stage">
""" + MOON_COMPANION + """
  <div class="training-progress" id="hero"><div class="training-idle">
    <span class="flight-tag">YOUR NEXT RUN</span><h2>All set to begin?</h2>
    <p>Start when you are ready. The gate checks the job before training begins.</p>
    <a href="/plan">Review your setup →</a></div></div>
</div>
<div class="training-controls">
  <button id="go" data-fn="start">Start the run <span aria-hidden="true">→</span></button>
  <a id="review" class="workflow-link" href="/result" hidden>Review the run
    <span aria-hidden="true">→</span></a>
  <button id="stop" class="ghost" data-fn="halt" disabled>Stop run</button>
  <span class="note" id="hint" role="status">The gate runs again first.</span>
</div>
<div id="run-next"></div>
<h2>Steps</h2>
<div class="term-wrap"><pre class="term" id="stream" aria-live="off"
  >Waiting for the first step…</pre></div>
<div id="charts"></div><div id="ckpts"></div>
<h2>Timeline</h2>
<div id="events"><div class="panel note">Nothing yet. Every decision the supervisor
makes lands here as it happens.</div></div>
<details class="activity-panel"><summary>Run activity <span class="note">Logs from the gate and trainer</span></summary>
<pre id="log">Not started.</pre></details>
"""

AFTER_EMPTY = """
<h1>Result</h1>
<p class="lede">Whether it actually worked. Receipts, checkpoints, and the numbers behind them.</p>
<section class="after-empty"><span class="flight-symbol" aria-hidden="true">☾</span>
<span class="flight-tag">NOTHING IN FLIGHT YET</span><h2>Your next run lands here.</h2>
<p>When a run ends, this is where you inspect what happened, verify its receipt,
and find the checkpoints it left behind.</p>
<a class="workflow-link" href="/run">Go to Run <span aria-hidden="true">→</span></a>
<a href="/models">Browse saved runs</a></section>
"""

AFTER_EMPTY = AFTER_EMPTY.replace(
    '<span class="flight-symbol" aria-hidden="true">☾</span>', feature_scene("after")
)

TRAINING_SCRIPT = r"""
(() => {
  const POLL_MS = 1500;
  const el = id => document.getElementById(id);
  let timer = null;
  let checking = false;
  let stopping = false;
  const schedule = () => { clearTimeout(timer); timer = setTimeout(poll, POLL_MS); };
  function scene(state, label, note) {
    el('moon-scene').dataset.state = state;
    el('scene-label').textContent = label;
    el('scene-note').textContent = note;
  }
  async function action(path) {
    const response = await fetch(path, {method:'POST'});
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || 'Request failed.');
  }
  window.start = async () => {
    el('go').disabled = true;
    el('review').hidden = true;
    el('hint').textContent = 'Starting the gate…';
    el('run-next').innerHTML = '';
    stopping = false;
    try { await action('/api/train'); await poll(); }
    catch (error) {
      el('go').disabled = false;
      el('hint').textContent = 'Could not start: ' + error.message;
    }
  };
  window.halt = async () => {
    stopping = true;
    el('stop').disabled = true;
    el('hint').textContent = 'Stop requested. Waiting for the run to stop…';
    try { await action('/api/train/stop'); }
    catch (error) {
      stopping = false;
      el('stop').disabled = false;
      el('hint').textContent = 'Could not stop: ' + error.message;
    }
  };
  async function poll() {
    if (checking) { schedule(); return; }
    checking = true;
    clearTimeout(timer);
    try {
      const response = await fetch('/api/train/status');
      if (!response.ok) throw new Error('Status unavailable');
      const j = await response.json();
      el('log').textContent = j.lines.join('\n') || (j.running ? 'Waiting for the first update…' : 'Not started.');
      if (j.hero) el('hero').innerHTML = j.hero;
      el('charts').innerHTML = j.charts || '';
      el('ckpts').innerHTML = j.checkpoints || '';
      if (j.stream) {
        const term = el('stream');
        // Only follow the tail when the reader is already at it, so scrolling
        // back to look at something does not get yanked forward every poll.
        const glued = term.scrollHeight - term.scrollTop - term.clientHeight < 24;
        term.innerHTML = j.stream;
        if (glued) term.scrollTop = term.scrollHeight;
      }
      if (j.events) el('events').innerHTML = j.events;
      const health = j.health || {};
      // The moon is what you can read across the room, so it carries the one
      // fact that should interrupt you. It is measured, and it says what it
      // measured: see run_health.
      el('moon-scene').dataset.health = health.state || 'unknown';
      el('moon-why').textContent = health.why || '';
      el('moon-why').title = health.detail || '';
      el('go').disabled = j.running;
      el('stop').disabled = !j.running || stopping;
      // A finished run's next action is reading it, not starting another one
      // on top of it, so the two swap rather than sitting side by side.
      const ended = !j.running && !!j.done;
      el('go').hidden = ended;
      el('review').hidden = !ended;
      if (j.running) {
        scene('running', 'IN ORBIT', 'Working on the next small step.');
        el('hint').textContent = stopping ? 'Stop requested. Waiting for the run to stop…' : 'Run active. Following the gate and trainer.';
        schedule();
      } else if (j.done) {
        scene('done', 'RUN ENDED', 'The record is ready to inspect.');
        el('hint').textContent = j.error ? 'Failed: ' + j.error : 'Run ended. Check the receipt for the outcome.';
        el('run-next').innerHTML = '';
      } else {
        scene('idle', 'STANDING BY', 'One small run. Every step on the record.');
        el('hint').textContent = 'The gate runs again first.';
      }
    } catch (error) {
      scene('unknown', 'RECONNECTING', 'Waiting for a fresh status update.');
      el('hint').textContent = 'Connection interrupted. Retrying…';
      el('go').disabled = true;
      schedule();
    } finally { checking = false; }
  }
  poll();
})();
"""

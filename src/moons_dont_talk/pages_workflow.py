"""The run page: a ticker, two graphs, a terminal, and one button.

This is the only page a browser is for while something is training, so it holds
only what you would actually watch: the clock, the money, the step, the loss,
the gradient, and the stream going by. Checks, receipts and verification are
about a run that is over, and they live with the run in Models.

There is one control. The agent starts the run in a terminal; the only thing
left to decide from here is whether to stop it.
"""

from .pixel_art import PIXEL_STAR

#: The moon, which is the progress bar, the logo and the instability warning at
#: once. It stays mounted while everything around it is replaced, so polling
#: cannot restart its animation.
MOON = """
<div class="moon-scene" id="moon-scene" data-state="idle" data-health="unknown">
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
  <div class="scene-caption"><span class="flight-tag" id="scene-label">NOTHING RUNNING</span>
    <p class="moon-why" id="moon-why" role="status" aria-live="polite"></p></div>
</div>
"""

MOON = (MOON.replace(">✦</span>", ">" + PIXEL_STAR + "</span>")
        .replace(">✧</span>", ">" + PIXEL_STAR + "</span>")
        .replace(">+</span>", ">" + PIXEL_STAR + "</span>"))

TRAINING_INTRO = """
<div class="ticker" id="ticker"></div>

<div class="run-stage">
  """ + MOON + """
  <div class="run-charts" id="charts"></div>
</div>

<div class="term-wrap"><pre class="term" id="stream" aria-live="off"
  >Nothing running.

Start one in a terminal and this follows it:

    mdt run -c mdt.yaml

Or see what this workspace has already done, under Models.</pre></div>

<div class="run-controls">
  <button id="stop" class="danger" data-fn="halt" disabled>Stop the run</button>
  <span class="note" id="hint">Waiting for a run to watch.</span>
</div>
"""

TRAINING_SCRIPT = r"""
(() => {
  const el = (id) => document.getElementById(id);
  const POLL_MS = 1500;
  let timer = null, checking = false, stopping = false;

  function schedule() {
    if (timer) clearTimeout(timer);
    timer = setTimeout(poll, POLL_MS);
  }

  window.halt = async () => {
    el('stop').disabled = true;
    stopping = true;
    el('hint').textContent = 'Stop requested. It stops after the current step.';
    try {
      await fetch('/api/train/stop', {method: 'POST'});
    } catch (error) {
      el('hint').textContent = 'Could not ask it to stop: ' + error.message;
      stopping = false;
    }
    schedule();
  };

  async function poll() {
    if (checking) return;
    checking = true;
    try {
      const response = await fetch('/api/train/status');
      const j = await response.json();

      el('ticker').innerHTML = j.ticker || '';
      el('charts').innerHTML = j.charts || '';
      if (j.stream) {
        const term = el('stream');
        // Follow the tail only when the reader is already at it: scrolling
        // back to look at something should not get yanked forward every poll.
        const glued = term.scrollHeight - term.scrollTop - term.clientHeight < 24;
        term.textContent = j.stream;
        if (glued) term.scrollTop = term.scrollHeight;
      }

      const health = j.health || {};
      // The moon is what you can read across the room, so it carries the one
      // fact that should interrupt you. It is measured: see run_health.
      el('moon-scene').dataset.health = health.state || 'unknown';
      el('moon-scene').dataset.state = j.running ? 'running' : (j.done ? 'done' : 'idle');
      el('moon-why').textContent = health.why || '';
      el('moon-why').title = health.detail || '';
      el('scene-label').textContent = j.label || 'NOTHING RUNNING';

      el('stop').disabled = !j.running || stopping;
      if (!j.running) stopping = false;
      el('hint').textContent = j.hint || '';
      if (j.running || !j.done) schedule();
    } catch (error) {
      el('scene-label').textContent = 'RECONNECTING';
      el('hint').textContent = 'Connection interrupted. Retrying…';
      schedule();
    } finally { checking = false; }
  }
  poll();
})();
"""

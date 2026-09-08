"""The Guide, and the three notices in the footer.

Everything here is a statement about what this tool does, so every claim in it
has to be checkable against the code. The privacy notice in particular is not
marketing: a test asserts no page references an outbound URL, and another
asserts nothing in the served app can reach the network at all.
"""

from __future__ import annotations

import html

from . import __version__

#: The three notices the footer opens. Kept as data so the same words appear in
#: the dialog and nowhere else, and so a claim can be found and checked.
NOTICES: dict[str, tuple[str, str]] = {
    "privacy": ("Privacy", """
<p><b>This app runs on your machine and stays there.</b> <code>mdt ui</code> binds
to 127.0.0.1, so nothing outside this computer can reach it, and nothing is
served to anyone else.</p>

<h4>What leaves this machine</h4>
<p><b>Nothing.</b> Not "nothing important": the app has no code that can reach
the network. There is no telemetry, no analytics, no crash reporting, no update
check and no account, and the pages carry no external stylesheet, script, font
or image. The typeface is embedded in the page itself, so opening it makes no
request at all.</p>
<p>Two tests hold that: one asserts no page contains an outbound reference, and
one asserts nothing the server imports can open a connection. A promise nobody
checks is a wish.</p>
<p>The one thing in this project that <i>can</i> talk to the internet is
<code>mdt data --hf</code>, which fetches a dataset from Hugging Face. It is a
command you type, in a terminal, naming what you want. It is not in this app.</p>

<h4>What is written to disk</h4>
<p>Nothing, from here. This app reads: your config, the telemetry a run is
writing, and the receipts of runs that finished. The only thing it writes is a
one-line file asking a run to stop, when you press Stop, which the run deletes
on its way out.</p>
<p>Everything else in the working directory was put there by <code>mdt run</code>
in your terminal: checkpoints, telemetry, receipts and dashboards.</p>

<h4>Your appearance setting</h4>
<p>Light, Dark or System is kept in this browser's local storage. It never
leaves the browser and it does not change the job.</p>
"""),
    "license": ("License", """
<p><b>moons-dont-talk is Apache-2.0.</b> You may use, modify and distribute it,
including commercially, provided you keep the notices. The full text is in the
<code>LICENSE</code> file in the repository.</p>

<h4>What you make with it is yours</h4>
<p>Your configs, datasets, checkpoints, receipts and trained models are yours.
This tool claims no rights over anything it helps you produce.</p>

<h4>Third party</h4>
<p>The pages embed the <b>Fredoka</b> typeface, subsetted and inlined, under the
SIL Open Font License 1.1. That is the only bundled third-party asset;
<code>THIRD_PARTY.md</code> in the repository carries the details.</p>
<p>Anything you train with is governed by its own licence: the base model, the
dataset and the framework are not covered by this one, and checking them is
yours to do.</p>
"""),
    "terms": ("Terms", """
<p><b>No warranty.</b> Apache-2.0 provides this software as-is, without
warranties or conditions of any kind, and limits liability. The licence text
governs; this is a plain-language summary of it and not a replacement.</p>

<h4>What a green gate means, and what it does not</h4>
<p>A passing preflight means the checks that ran found nothing wrong. It is not
a promise that your run will succeed, that it will fit in your budget, or that
the model will be any good. A check that could not run reports UNAVAILABLE
rather than passing, and reading those is part of reading the result.</p>
<p><b>Nothing here is evidence of quality.</b> Falling loss means the optimizer
worked, not that the model learned what you wanted. Metrics a trainer reports
about itself are claims, not measurements.</p>

<h4>Costs</h4>
<p>Cost figures come from the hourly rate <i>you</i> supply, multiplied by
elapsed time and your declared device count. mdt does not look up prices and
never sees a bill. Your provider's invoice is the real number, and it may
include storage, egress and idle time that this does not.</p>

<h4>It runs your code</h4>
<p>Preflight and training launch the trainer you point at. Run configs you
trust, and read one somebody else wrote before approving it, which is what the
approval step is for.</p>
"""),
}


def footer() -> str:
    """The three notices, as buttons that open one dialog."""
    links = "".join(
        f'<button type="button" class="linky" data-notice="{key}">{html.escape(title)}</button>'
        for key, (title, _) in NOTICES.items())
    panels = "".join(
        f'<div class="notice-body" id="notice-{key}" hidden><h3>{html.escape(title)}</h3>{body}</div>'
        for key, (title, body) in NOTICES.items())
    return (
        '<footer class="site-foot">'
        f'<span class="note">moons-dont-talk v{html.escape(__version__)} '
        '&middot; Apache-2.0 &middot; runs on this machine only</span>'
        f'<nav class="foot-links" aria-label="Notices">{links}</nav>'
        "</footer>"
        '<dialog id="notice" class="notice" aria-labelledby="notice-title">'
        f'<div class="notice-in">{panels}'
        '<form method="dialog"><button class="ghost" value="close">Close</button></form>'
        "</div></dialog>"
    )


#: Opening a notice. No inline handlers: the buttons carry data-notice and one
#: delegated listener shows the matching panel.
FOOTER_SCRIPT = r"""
(() => {
  const dialog = document.getElementById('notice');
  if (!dialog) return;
  document.addEventListener('click', (ev) => {
    const el = ev.target.closest('[data-notice]');
    if (!el) return;
    ev.preventDefault();
    const want = 'notice-' + el.dataset.notice;
    for (const panel of dialog.querySelectorAll('.notice-body'))
      panel.hidden = (panel.id !== want);
    if (typeof dialog.showModal === 'function') dialog.showModal();
    else dialog.setAttribute('open', 'open');
    const heading = dialog.querySelector('.notice-body:not([hidden]) h3');
    if (heading) { heading.id = 'notice-title'; heading.tabIndex = -1; heading.focus(); }
  });
})();
"""


def page() -> str:
    """What this thing is, in the order somebody meets it."""
    return """<h1>Guide</h1>
<p class="lede">A training run is a launch. Almost nobody runs the preflight, and almost
nobody keeps the flight recorder either. This does both, and writes down what it could not
check as carefully as what it could.</p>

<div class="guide-grid">
  <section class="panel">
    <h2>Who does what</h2>
    <p>The split is the whole design. Setting a job up happens in a terminal, in a coding
    agent\'s session, before anybody opens a browser.</p>
    <dl class="guide-list">
      <dt>Your agent</dt><dd>Talks to you, finds and converts the data, writes
        <span class="mono">mdt.yaml</span>, runs the checks, explains what came back. See
        <span class="mono">AGENTS.md</span> in the repository.</dd>
      <dt>mdt</dt><dd>Decides whether the job is viable, proves it, runs it, and returns
        evidence. In your terminal: <span class="mono">mdt data</span>,
        <span class="mono">mdt gate</span>, <span class="mono">mdt run</span>.</dd>
      <dt>This page\'s app</dt><dd>Two things. The run happening now, and every run that
        happened. It does not set jobs up and has no form to fill in.</dd>
    </dl>
  </section>

  <section class="panel">
    <h2>The two surfaces</h2>
    <dl class="guide-list">
      <dt>Run</dt><dd>Elapsed, cost, step, loss, gradient and checkpoints across the top;
        the moon; the graphs; and a terminal carrying the steps as they go by with the
        supervisor\'s decisions cut into them. It follows a run you started with
        <span class="mono">mdt run</span>, and the only control is <b>Stop</b>.</dd>
      <dt>Models</dt><dd>Every run this workspace has done, read back off its receipts.
        Families, ancestry, a diff between any two runs, and for each one the checks, the
        fingerprints and a button that re-derives the receipt.</dd>
    </dl>
    <p class="note">Everything about a run that is <i>over</i> lives in Models. The run
    page is for the run that is happening.</p>
  </section>

  <section class="panel">
    <h2>The moon</h2>
    <p>It is the progress bar, the logo, and the one warning worth interrupting you for.
    It turns red when the run leaves the envelope your config declared, and says which
    threshold it crossed and by how much:</p>
    <dl class="guide-list">
      <dt>The loss stopped being a number</dt><dd>NaN or infinity.</dd>
      <dt>The loss left its envelope</dt><dd>Above its own lowest value by more than
        <span class="mono">requirements.max_loss_blowup_factor</span>.</dd>
      <dt>The gradient spiked</dt><dd>Well past its own recent median, if your trainer
        reports <span class="mono">grad_norm</span>.</dd>
    </dl>
    <p class="note">A moon that changed colour on a feeling would be a mood ring. All three
    of those are numbers that were already in the config.</p>
  </section>

  <section class="panel">
    <h2>Three rules this follows</h2>
    <dl class="guide-list">
      <dt>A check that could not run says so</dt>
      <dd>It reports UNAVAILABLE and never passes. "No GPU probe available" and "the GPU is
        fine" are different answers, and only one of them is true.</dd>
      <dt>A measurement and a guess are not set in the same type</dt>
      <dd>The diff between two runs says the data grew by 2,184 rows and the learning rate
        halved. It will not tell you which one caused the result.</dd>
      <dt>The receipt is the record</dt>
      <dd>There is no second database. Every finished run writes a receipt fingerprinting
        the data, config, code and environment, and every page here reads those back, so
        what you see cannot drift from what happened.</dd>
    </dl>
  </section>

  <section class="panel">
    <h2>Writing a trainer</h2>
    <p>Five methods, no launcher script, no argument parser, no step loop:</p>
    <pre>class Mine(Trainer):
    def setup(self, ctx): ...
    def batches(self, ctx): ...
    def train_step(self, ctx, batch): ...
    def save(self, ctx, path): ...
    def load(self, ctx, path): ...</pre>
    <p class="note">Point <span class="mono">train.trainer</span> at
    <span class="mono">module:Class</span> and mdt owns the rest: the step count, checkpoint
    cadence, resume after a crash, the budget, the telemetry and the receipt.</p>
    <p>Anything after those five is a <b>capability</b>. Return
    <span class="mono">grad_norm</span> from a step and the moon can watch it. Add
    <span class="mono">evaluate</span> and your metrics land on the record. Add
    <span class="mono">probe_step</span> and preflight measures whether your batch size
    actually fits instead of assuming it. Leave one out and the check says what it could
    not do, which is not the same as a pass.</p>
  </section>

  <section class="panel">
    <h2>When a machine writes the job</h2>
    <p>A config an agent imported does not run until a person approves it. The run page
    becomes a review screen marked <span class="mono">NEEDS REVIEW</span>, standing in
    front of the button it is protecting, and showing who wrote it, what they said, and the
    numbers worth a second pair of eyes.</p>
    <p>Approval binds to the exact bytes of the config. Change one number afterwards and it
    voids itself and names the field that moved. It is a record of what you read, not a
    security control.</p>
  </section>

  <section class="panel">
    <h2>Where it runs</h2>
    <p>mdt runs where you start it. To train on a provider, install it in the image and run
    it there; there is no launch button and it holds no credentials.</p>
    <p>Declaring the target is what lets the gate be honest: when the run is going somewhere
    else, the disk and GPU readings describe <i>this</i> machine, so they report UNAVAILABLE
    instead of a pass. Run the gate on the target to actually check it.</p>
  </section>

  <section class="panel">
    <h2>Families, diffs and what a run was for</h2>
    <p>Declare <span class="mono">lineage.family</span>,
    <span class="mono">version</span> and <span class="mono">parent</span> and runs become a
    tree you can walk. Add <span class="mono">purpose</span> and
    <span class="mono">note</span> and each one says whether it was a probe, a smoke test or
    the run that mattered.</p>
    <p>Any two runs can be compared: what changed in the data, the settings, the effective
    batch, the metrics and the outcome. Lineage is declared and never guessed, because
    "this run continues that one" is a statement about intent.</p>
  </section>
</div>

<div class="panel note">
  <p><b>Nothing here leaves your machine.</b> This app has no code that can reach the
  network at all. The notices at the bottom of the page say exactly what that means.</p>
</div>"""

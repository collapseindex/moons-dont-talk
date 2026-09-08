"""Exercise the training page's real polling script across run transitions."""

import shutil
import subprocess

import pytest

from moons_dont_talk.pages_workflow import TRAINING_SCRIPT

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_training_reconnects_and_animation_tracks_known_running_state():
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = process.argv[1];
const tick = () => new Promise(resolve => setImmediate(resolve));
const status = extra => ({lines:[],hero:'<div>progress</div>',charts:'',checkpoints:'',
                          running:false,done:false,error:null,...extra});
const nodes = {};
const timers = new Map();
let sequence = 0;
let responses = [];
const requests = [];
const context = vm.createContext({
  document:{getElementById:id => nodes[id] ||= {dataset:{},textContent:'',innerHTML:'',disabled:false}},
  setTimeout:fn => { const id=++sequence; timers.set(id,fn); return id; },
  clearTimeout:id => timers.delete(id),
  fetch:async path => {
    requests.push(path);
    const value = responses.shift();
    assert.notEqual(value, undefined, 'unexpected network request');
    if (value instanceof Error) throw value;
    return {ok:true,json:async () => value};
  }
});
context.window = context;
async function next(value) {
  assert.equal(timers.size,1, 'exactly one polling timer');
  responses.push(value);
  const [id,fn] = timers.entries().next().value;
  timers.delete(id);
  await fn();
}
(async () => {
  // Opening the page during an existing run must keep polling without Start.
  responses.push(status({running:true}));
  vm.runInContext(script, context);
  await tick();
  assert.equal(nodes['moon-scene'].dataset.state,'running');
  assert.equal(nodes.go.disabled,true);
  assert.equal(timers.size,1);
  // A status failure must stop claiming that the run is active, then recover.
  await next(new Error('offline'));
  assert.equal(nodes['moon-scene'].dataset.state,'unknown');
  await next(status({running:true}));
  assert.equal(nodes['moon-scene'].dataset.state,'running');
  responses.push({ok:true});
  await context.halt();
  assert.equal(nodes.stop.disabled,true);
  await next(status({running:true}));
  assert.equal(nodes.stop.disabled,true,'stop remains pending across polls');
  await next(status({done:true}));
  assert.equal(nodes['moon-scene'].dataset.state,'done');
  assert.equal(timers.size,0);
  assert.equal(nodes.go.disabled,false);
  // The button that starts a run becomes the link that reads it: the next
  // action after a finished run is not starting another one on top of it.
  assert.equal(nodes.go.hidden, true);
  assert.equal(nodes.review.hidden, false);
  // Refused launches remain actionable and never animate as successful starts.
  responses.push({ok:false,error:'No config'});
  await context.start();
  assert.equal(nodes.go.disabled,false);
  assert.ok(nodes.hint.textContent.includes('No config'));
  assert.notEqual(nodes['moon-scene'].dataset.state,'running');
  responses.push({ok:true}, status({running:true}));
  await context.start();
  assert.equal(nodes['moon-scene'].dataset.state,'running');
  assert.equal(nodes.go.hidden, false, 'starting again brings the start button back');
  assert.equal(nodes.review.hidden, true);
  assert.equal(timers.size,1);
  await next(status({done:true,error:'trainer crashed'}));
  assert.equal(nodes['moon-scene'].dataset.state,'done');
  assert.ok(nodes.hint.textContent.includes('trainer crashed'));
  assert.equal(timers.size,0);
})().catch(error => { console.error(error);process.exitCode=1; });
"""
    result = subprocess.run([NODE, "-e", program, TRAINING_SCRIPT],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

"""The run page's real polling script, driven the way a browser drives it.

One control. The agent starts the run in a terminal, so the only thing left to
decide from here is whether to stop it, and the page has to follow a run it
never launched without claiming things it cannot know.
"""

import shutil
import subprocess

import pytest

from moons_dont_talk.pages_workflow import TRAINING_SCRIPT

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_run_page_follows_a_run_it_did_not_start():
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = process.argv[1];
const tick = () => new Promise(resolve => setImmediate(resolve));
const status = extra => ({ticker:'<div class="kpi"></div>', charts:'', stream:'',
                          running:false, done:false, error:null, label:'NOTHING RUNNING',
                          hint:'', health:{state:'unknown'}, ...extra});
const nodes = {};
const timers = new Map();
let sequence = 0;
let responses = [];
const context = vm.createContext({
  document:{getElementById:id => nodes[id] ||= {dataset:{}, textContent:'', innerHTML:'',
                                               disabled:false, scrollHeight:0, scrollTop:0,
                                               clientHeight:0}},
  setTimeout:fn => { const id=++sequence; timers.set(id,fn); return id; },
  clearTimeout:id => timers.delete(id),
  fetch:async (path) => {
    const value = responses.shift();
    assert.notEqual(value, undefined, 'unexpected network request: ' + path);
    if (value instanceof Error) throw value;
    return {ok:true, json:async () => value};
  }
});
context.window = context;
async function next(value) {
  assert.equal(timers.size, 1, 'exactly one polling timer');
  responses.push(value);
  const [id, fn] = timers.entries().next().value;
  timers.delete(id);
  await fn();
}
(async () => {
  // Opening the page while something is already running: no Start was pressed
  // and there is nothing to press.
  responses.push(status({running:true, label:'IN ORBIT', hint:'Following a run.'}));
  vm.runInContext(script, context);
  await tick();
  assert.equal(nodes['moon-scene'].dataset.state, 'running');
  assert.equal(nodes.stop.disabled, false, 'a running run can be stopped');
  assert.equal(nodes['scene-label'].textContent, 'IN ORBIT');
  assert.equal(timers.size, 1);

  // An unstable run turns the moon and says which threshold it crossed.
  await next(status({running:true, health:{state:'unstable', why:'the loss left its envelope',
                                           detail:'loss 6.1 is 12.2x its lowest'}}));
  assert.equal(nodes['moon-scene'].dataset.health, 'unstable');
  assert.equal(nodes['moon-why'].textContent, 'the loss left its envelope');
  assert.ok(nodes['moon-why'].title.includes('12.2x'));

  // Stopping asks once and stays asked until the run actually stops.
  responses.push({ok:true});
  await context.halt();
  assert.equal(nodes.stop.disabled, true);
  await next(status({running:true}));
  assert.equal(nodes.stop.disabled, true, 'stop stays pending across polls');

  await next(status({done:true, label:'RUN ENDED', hint:'Ended. The record is in Models.'}));
  assert.equal(nodes['moon-scene'].dataset.state, 'done');
  assert.equal(nodes.stop.disabled, true);
  assert.equal(nodes.hint.textContent, 'Ended. The record is in Models.');
  assert.equal(timers.size, 0, 'a finished run stops polling');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([NODE, "-e", program, TRAINING_SCRIPT],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_dropped_connection_says_so_and_keeps_trying():
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const nodes = {};
const timers = new Map();
let sequence = 0;
const context = vm.createContext({
  document:{getElementById:id => nodes[id] ||= {dataset:{}, textContent:'', innerHTML:'',
                                               disabled:false, scrollHeight:0, scrollTop:0,
                                               clientHeight:0}},
  setTimeout:fn => { const id=++sequence; timers.set(id,fn); return id; },
  clearTimeout:id => timers.delete(id),
  fetch:async () => { throw new Error('offline'); }
});
context.window = context;
(async () => {
  vm.runInContext(process.argv[1], context);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(nodes['scene-label'].textContent, 'RECONNECTING');
  assert.ok(nodes.hint.textContent.includes('Retrying'));
  assert.equal(timers.size, 1, 'and it keeps trying');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([NODE, "-e", program, TRAINING_SCRIPT],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

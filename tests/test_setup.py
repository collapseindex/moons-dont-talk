"""Exercise Setup's help controls and the values sent by its real save script."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from moons_dont_talk import ui
from moons_dont_talk.pages_setup import HELP_SCRIPT

NODE = shutil.which("node")


#: Tags with no closing tag, so they must not open a nesting level.
VOID = {"input", "br", "img", "hr", "meta", "link", "source", "col"}


class Elements(HTMLParser):
    """Every element with an id, plus which of them are Plan's own settings.

    Plan carries the dataset intake now, which has controls of its own: a
    Hugging Face id, a row count, a hidden file picker. Those are a way in, not
    settings, so the "every setting explains itself" contract is scoped to the
    controls inside a `setup-field`, which is what `_field` renders.
    """

    def __init__(self, markup):
        super().__init__()
        self.nodes = {}
        self.help_buttons = []
        self.settings = set()
        self._depth = 0
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self._depth:
            if tag not in VOID:
                self._depth += 1
        elif "setup-field" in (attrs.get("class") or "").split():
            self._depth = 1
        if "id" in attrs:
            assert attrs["id"] not in self.nodes, "duplicate DOM id"
            self.nodes[attrs["id"]] = dict(attrs, tagName=tag.upper())
            if self._depth and tag in ("input", "select"):
                self.settings.add(attrs["id"])
        if attrs.get("class") == "field-help":
            self.help_buttons.append(attrs)

    def handle_endtag(self, tag):
        if self._depth and tag not in VOID:
            self._depth -= 1


def test_each_setting_has_named_help(tmp_path):
    elements = Elements(ui.page_plan(ui.Session(work_dir=tmp_path)))
    fields = elements.settings
    assert fields, "the plan should have settings in it"
    assert len(elements.help_buttons) == len(fields)
    for key in fields:
        assert elements.nodes[key]["aria-describedby"] == f"help-{key}"
        assert elements.nodes[f"help-{key}"]["role"] == "tooltip"
    for button in elements.help_buttons:
        assert button["aria-label"].startswith("About ")
        assert button["aria-controls"] in elements.nodes
        assert button["type"] == "button"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_setup_saves_existing_custom_trainer_and_parameters(tmp_path):
    (tmp_path / "local.py").write_text(
        "from moons_dont_talk import Trainer\nclass Local(Trainer): pass\n",
        encoding="utf-8",
    )
    session = ui.Session(work_dir=tmp_path, config={
        "train": {"trainer": "external:Mine", "max_steps": 731,
                  "per_device_batch_size": 3, "learning_rate": 0.0007,
                  "grad_accum": 4, "checkpoint_every": 23, "output_dir": "data/models/run"},
        "run": {"seed": 42}, "params": {},
        "requirements": {"max_hours": 1.5, "max_cost_usd": 9},
        "economics": {"gpu_hourly_usd": 0.7},
        "model": {"name": "org/model", "revision": "abc123"},
    })
    page = ui.page_plan(session)
    assert '<option value="__other__" selected>' in page
    nodes = Elements(page).nodes
    script = next(js for js in re.findall(r"<script>(.*?)</script>", page, re.S)
                  if "window.save =" in js)
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const [script, nodes] = JSON.parse(process.argv[1]);
nodes.trainer.value = '__other__';
nodes.msource.value = 'hf';
nodes.target.value = 'local';
for (const node of Object.values(nodes)) node.style = {};
let payload;
const context = vm.createContext({
  document:{getElementById:id => nodes[id]},
  fetch:async (url, options) => {
    assert.equal(url, '/api/config');
    payload = JSON.parse(options.body);
    return {json:async () => ({ok:true,path:'mdt.yaml',yaml:'<example>'})};
  }
});
context.window = context;
vm.runInContext(script, context);
(async () => {
  await context.save();
  assert.deepEqual(payload, {
    trainer:'external:Mine', model:'org/model', revision:'abc123',
    max_steps:731,batch:3,grad_accum:4,learning_rate:'0.0007',checkpoint_every:23,
    seed:42,max_hours:'1.5',max_cost_usd:'9',gpu_hourly_usd:'0.7',
    devices:1,target:'local',device_name:'',
    output_dir:'data/models/run',params:'{}',dataset:''
  });
  assert.ok(nodes.preview.innerHTML.includes('&lt;example&gt;'));
})().catch(error => {console.error(error);process.exitCode=1;});
"""
    result = subprocess.run([NODE, "-e", program, json.dumps([script, nodes])],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_help_hover_keyboard_tap_and_dismissal():
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
function target() {
  return {events:{}, addEventListener(name, fn) { this.events[name] = fn; }};
}
const buttons = [0,1].map(() => Object.assign(target(), {
  parentElement:target(), expanded:'false', setAttribute(key,value) { this.expanded=value; }
}));
const document = Object.assign(target(), {querySelectorAll:() => buttons, activeElement:null});
vm.runInNewContext(process.argv[1], {document});
const [a,b] = buttons;
a.parentElement.events.mouseenter();
assert.equal(a.expanded,'true');
a.parentElement.events.mouseleave();
assert.equal(a.expanded,'false');
document.activeElement = a;
a.events.focus();
assert.equal(a.expanded,'true');
document.events.keydown({key:'Escape'});
assert.equal(a.expanded,'false');
a.events.click();
a.parentElement.events.mouseleave();
assert.equal(a.expanded,'true');
a.events.click();
assert.equal(a.expanded,'false');
a.events.click();
b.parentElement.events.mouseenter();
assert.equal(a.expanded,'false');
assert.equal(b.expanded,'true');
document.events.keydown({key:'Escape'});
assert.equal(b.expanded,'false');
b.parentElement.events.mouseenter();
document.events.pointerdown({target:{closest:() => null}});
assert.equal(b.expanded,'false');
a.events.blur();
assert.equal(a.expanded,'false');
"""
    result = subprocess.run([NODE, "-e", program, HELP_SCRIPT],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

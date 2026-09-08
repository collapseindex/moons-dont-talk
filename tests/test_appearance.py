"""Exercise saved appearance across page loads and unavailable browser storage."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from moons_dont_talk import ui
from moons_dont_talk.ui_style import THEME_INIT, THEME_SCRIPT

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_appearance_survives_navigation_and_storage_failure():
    """Run the shipped scripts with a minimal DOM and real JS storage errors."""
    program = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const [init, script] = JSON.parse(process.argv[1]);
const store = new Map();
function load(blocked = false) {
  let change;
  const root = {dataset:{}};
  const control = {value:'system', addEventListener:(event, fn) => {
    assert.equal(event, 'change'); change = fn;
  }};
  const context = vm.createContext({
    document: {documentElement:root, getElementById:id => {
      assert.equal(id, 'appearance'); return control;
    }},
    localStorage: {
      getItem:key => { if (blocked) throw new Error('disabled'); return store.get(key); },
      setItem:(key, value) => { if (blocked) throw new Error('disabled'); store.set(key,value); }
    }
  });
  vm.runInContext(init, context);
  vm.runInContext(script, context);
  return {root, control, choose:value => {control.value=value;change();}};
}
let page = load();
assert.equal(page.control.value, 'system');
assert.equal(page.root.dataset.theme, undefined);
for (const theme of ['dark','light']) {
  page.choose(theme);
  page = load();
  assert.equal(page.root.dataset.theme, theme);
  assert.equal(page.control.value, theme);
}
page.choose('system');
assert.equal(load().root.dataset.theme, undefined);
store.set('mdt.appearance','corrupt-value');
assert.equal(load().control.value, 'system');
page = load(true);
page.choose('dark');
assert.equal(page.root.dataset.theme, 'dark');
page.choose('system');
assert.equal(page.root.dataset.theme, undefined);
"""
    result = subprocess.run(
        [NODE, "-e", program, json.dumps([THEME_INIT, THEME_SCRIPT])],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_workspace_marks_only_current_stage_and_escapes_directory(tmp_path: Path):
    """Navigation must remain identifiable, including on an empty workspace."""
    session = ui.Session(work_dir=tmp_path / 'a&b')
    for slug, _, _ in [*ui.STAGES, *ui.SIDE_PAGES]:
        page = ui.layout(slug, "<h1>Example</h1>", session)
        assert page.count('aria-current="page"') == 1
        assert f'aria-current="page" href="/{slug}"' in page
        assert 'href="#workspace-main"' in page
        assert 'id="workspace-main"' in page
        assert 'a&amp;b' in page
        assert page.index(THEME_INIT) < page.index('href="/assets/base.css"')

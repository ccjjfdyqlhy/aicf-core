# tests/test_agent_preset.py
# Agent presets: loading, validation, and what the SDK factories build from them.

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from aicf.harness.agent.engine_config import EngineConfig
from aicf.harness.agent.preset import (
    AgentPreset, PresetError, builtin_preset, builtin_presets,
    load_preset_file, resolve_preset,
)
from aicf.harness.sdk import create_agent, create_engine
from aicf.infra.models.stub import StubChatClient

STUB = lambda: StubChatClient(responses=[])    # noqa: E731 - short test factory


def _names(engine):
    return sorted(engine.assembled.loop.tools.names())


# -- built-in presets --

def test_the_default_preset_is_shipped():
    assert 'default' in builtin_presets()
    assert builtin_preset('default').name == 'default'


def test_default_preset_is_the_agent_the_factories_always_built():
    preset = builtin_preset('default')
    assert preset.system_prompt == 'You are a helpful assistant.'
    assert preset.tools == []
    assert preset.max_steps == 8
    assert preset.engine_config() == EngineConfig()


def test_create_engine_without_a_preset_keeps_its_defaults():
    engine = create_engine(client=STUB())
    assert engine.system_prompt() == 'You are a helpful assistant.'
    assert engine.config == EngineConfig()
    assert _names(engine) == []
    assert engine.preset.name == 'default'


def test_create_agent_without_a_preset_keeps_its_defaults():
    agent = create_agent(client=STUB())
    assert agent.spec.system_prompt == 'You are a helpful assistant.'
    assert agent.spec.max_steps == 8
    assert agent.spec.tools is None


def test_a_session_reference_is_engine_bound():
    preset = AgentPreset.from_dict({'tools': ['session']})
    assert preset.requires_engine() is True
    assert preset.agent_tools() == []


def test_a_namespace_named_in_a_tool_list_is_installed():
    # The assembler understood "standard:<ns>" in a list; the SDK wrapper
    # used to drop it without a word.
    names = sorted(create_agent(client=STUB(), tools=['standard:text'])
                   ._assembled.loop.tools.names())
    assert names == ['text.chunk', 'text.diff', 'text.extract_json']
    engine = create_engine(client=STUB(), preset={'tools': ['standard:text']})
    assert _names(engine) == names


# -- external presets --

def test_yaml_preset_file_drives_the_engine(tmp_path):
    path = tmp_path / 'mine.yaml'
    path.write_text(textwrap.dedent('''
        name: mine
        description: file tools only, stricter compaction
        system_prompt: You edit files.
        tools:
          - builtin: standard
            include: [file]
        context:
          compact_threshold: 50
        engine:
          max_output_tokens: 2048
    '''), encoding='utf-8')
    engine = create_engine(client=STUB(), preset=str(path), cwd=str(tmp_path))
    assert engine.system_prompt() == 'You edit files.'
    assert _names(engine) == ['file.edit', 'file.list', 'file.read',
                              'file.tree', 'file.write']
    assert engine.config.context.compact_threshold == 50
    assert engine.config.max_output_tokens == 2048
    assert engine.preset.description == 'file tools only, stricter compaction'


def test_json_preset_file_is_loaded(tmp_path):
    path = tmp_path / 'mine.json'
    path.write_text(json.dumps({'name': 'mine', 'system_prompt': 'hi',
                                'tools': ['standard:text']}), encoding='utf-8')
    preset = load_preset_file(path)
    assert preset.name == 'mine'
    assert preset.agent_tools() == ['standard:text']
    assert resolve_preset(path) == preset


def test_mapping_and_instance_are_presets_too():
    assert resolve_preset({'name': 'x'}).name == 'x'
    preset = AgentPreset(name='y', system_prompt='p')
    assert resolve_preset(preset) is preset


def test_import_entry_loads_external_tools(tmp_path, monkeypatch):
    module = tmp_path / 'preset_ext_tools.py'
    module.write_text(textwrap.dedent('''
        from aicf.harness.tools.function_tool import tool_from_function

        def make_tools(prefix='p'):
            def echo(text: str) -> str:
                """Echo the text."""
                return f'{prefix}: {text}'
            return [tool_from_function(echo)]
    '''), encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop('preset_ext_tools', None)
    engine = create_engine(client=STUB(), preset={
        'name': 'ext',
        'tools': [{'import': 'preset_ext_tools:make_tools',
                   'args': {'prefix': 'x'}}],
    })
    assert _names(engine) == ['echo']
    assert engine.assembled.loop.tools.get('echo').run(text='hi').output == 'x: hi'


# -- validation --

@pytest.mark.parametrize('data, message', [
    ({'nmae': 'typo'}, 'unknown preset key'),
    ({'context': {'auto_compactx': True}}, 'unknown setting context'),
    ({'context': {'auto_compact': 'yes'}}, 'must be bool'),
    ({'context': {'compact_threshold': True}}, 'must be an integer'),
    ({'engine': {'context': {'auto_compact': False}}}, 'top-level'),
    ({'engine': {'nope': 1}}, 'unknown engine setting'),
    ({'engine': {'reasoning': {'effort': 3}}}, 'must be str'),
    ({'tools': ['nope']}, 'unknown built-in tool set'),
    ({'tools': ['bash:file']}, 'takes no namespace'),
    ({'tools': [{'builtin': 'bash', 'include': ['file']}]}, 'only applies'),
    ({'tools': [{'path': 'x'}]}, "needs 'builtin' or 'import'"),
    ({'tools': [{'import': 'no_colon'}]}, 'package.module:callable'),
    ({'tools': [42]}, 'a tool entry must be'),
    ({'max_steps': -1}, 'non-negative'),
    ({'system_prompt': 3}, 'must be a string'),
])
def test_bad_presets_are_rejected(data, message):
    with pytest.raises(PresetError, match=message):
        AgentPreset.from_dict(data)


def test_missing_import_target_is_reported_when_tools_are_built():
    preset = AgentPreset.from_dict({'tools': [{'import': 'json:nope'}]})
    with pytest.raises(PresetError, match='has no attribute'):
        preset.agent_tools()


def test_unknown_preset_names_are_rejected():
    with pytest.raises(PresetError, match='built-in preset'):
        resolve_preset('nope')
    with pytest.raises(PresetError, match='built-in presets'):
        builtin_preset('../../etc/passwd')
    with pytest.raises(PresetError, match='name, a path'):
        resolve_preset(42)


def test_unreadable_and_malformed_files_are_rejected(tmp_path):
    with pytest.raises(PresetError, match='cannot read preset'):
        load_preset_file(tmp_path / 'missing.yaml')
    broken = tmp_path / 'broken.yaml'
    broken.write_text('name: [unclosed\n', encoding='utf-8')
    with pytest.raises(PresetError, match='not valid YAML'):
        load_preset_file(broken)
    empty = tmp_path / 'empty.yaml'
    empty.write_text('', encoding='utf-8')
    with pytest.raises(PresetError, match='must hold a mapping'):
        load_preset_file(empty)

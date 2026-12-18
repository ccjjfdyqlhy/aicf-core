# tests/test_agent_session_tools.py
# The session tools: an agent inspects its own context and compacts chosen
# parts of it while a turn is running.

from __future__ import annotations

import asyncio
import json

import pytest

from aicf.harness.agent.engine import ConversationEngine
from aicf.harness.agent.engine_config import EngineConfig, ModelInfo
from aicf.harness.agent.preset import PresetError, builtin_presets
from aicf.harness.agent.session_tools import session_tools
from aicf.harness.conversation import messages_need_repair
from aicf.harness.sdk import create_agent, create_engine
from aicf.harness.tools.base import Tool
from aicf.harness.tools.context import ToolContext, pop_context, push_context
from aicf.harness.tools.registry import AnnotatedTool, ManagedToolRegistry
from aicf.harness.transcript import SessionStore
from aicf.infra.models.stub import StubChatClient


class ScriptedClient:
    """Replays per-call rounds of raw stream events."""

    model = 'stub'

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.calls = 0

    async def stream(self, messages, tools=None, **kwargs):
        index = min(self.calls, len(self.rounds) - 1)
        self.calls += 1
        for event in self.rounds[index]:
            yield event

    def invoke(self, messages, tools=None, **kwargs):
        raise NotImplementedError('engine uses stream')


def _model():
    return ModelInfo(id='m1', provider='p', endpoint='https://api.example.com/v1',
                     wire='chat', context_window=128_000, max_output_tokens=2_048,
                     reasoning_style='effort',
                     reasoning_efforts=('low', 'medium', 'high'),
                     reasoning=True)


def _note_tool():
    return AnnotatedTool(
        name='note', description='note something', read_only=True,
        parameters={'type': 'object',
                    'properties': {'text': {'type': 'string'}},
                    'required': ['text']},
        handler=lambda text: f'noted: {text}')


def _engine(client, tmp_path, *, config=None):
    registry = ManagedToolRegistry()
    registry.register(_note_tool())
    engine = ConversationEngine(
        client=client, registry=registry, store=SessionStore(tmp_path),
        system_provider=lambda: 'sys', cwd=str(tmp_path), model=_model(),
        config=config or EngineConfig(max_output_tokens=1_024))
    for tool in session_tools(engine):
        registry.register(tool, replace=True)
    engine.refresh_tools()
    return engine


def _call(call_id, name, args):
    return [{'tool_calls': [{'index': 0, 'id': call_id, 'name': name,
                             'arguments': json.dumps(args)}]},
            {'finish': 'tool_calls'}]


def _answer(text):
    return [text, {'finish': 'stop'}]


def _run_turns(engine, *texts):
    """Run every turn on one event loop; the engine's queue binds to it."""
    async def main():
        engine.start()
        for text in texts:
            engine.submit(text)
            while engine.busy() or not engine._work.empty():
                await asyncio.sleep(0.01)
        await engine.shutdown()
    asyncio.run(main())


def _roles(engine):
    return [message['role'] for message in engine.conversation.committed]


# -- the bash preset --

def _stub():
    return StubChatClient(responses=[])


def test_bash_preset_installs_bash_and_the_session_tools():
    assert 'bash' in builtin_presets()
    engine = create_engine(client=_stub(), preset='bash')
    names = sorted(engine.assembled.loop.tools.names())
    assert names == ['bash', 'session_compact', 'session_history',
                     'session_status']
    assert engine.config.context.auto_compact is False
    prompt = engine.system_prompt()
    assert prompt.startswith('You are a coding agent with a bash tool.')
    assert len(prompt.split()) < 40          # the prompt is meant to be tiny
    registry = engine.assembled.loop.tools
    assert registry.get('bash').spec.effect == 'effectful'
    assert registry.get('bash').spec.sandbox == 'workspace'
    assert registry.get('session_compact').spec.effect == 'pure'
    # the model sees the same tools the registry holds
    schema = {tool['name'] for tool in engine.conversation.stable_prefix.tools}
    assert schema == set(names)


def test_explicit_arguments_win_over_the_preset():
    tool = Tool(name='note', description='note', handler=lambda: 'ok')
    engine = create_engine(client=_stub(), preset='bash', system_prompt='mine',
                           tools=[tool], engine_config=EngineConfig())
    assert engine.system_prompt() == 'mine'
    assert sorted(engine.assembled.loop.tools.names()) == ['note']
    assert engine.config.context.auto_compact is True


def test_session_tools_need_an_engine():
    with pytest.raises(PresetError, match='create_engine'):
        create_agent(client=_stub(), preset='bash')


# -- looking at the context --

def test_history_and_status_describe_the_context(tmp_path):
    client = ScriptedClient([
        _call('c1', 'note', {'text': 'first'}),
        _answer('done one'),
        _answer('done two'),
    ])
    engine = _engine(client, tmp_path)
    _run_turns(engine, 'turn one', 'turn two')

    segments = engine.context_segments()
    assert [segment['index'] for segment in segments] == [1, 2]
    assert all(segment['where'] == 'history' for segment in segments)
    assert segments[0]['tools'] == ['note']
    assert segments[0]['preview'] == 'turn one'
    assert segments[1]['tools'] == []

    registry = engine._registry
    history = registry.get('session_history').run().output
    assert '1. [history]' in history and '2. [history]' in history
    assert 'tools: note' in history

    status = registry.get('session_status').run().output
    assert status['segments'] == 2
    assert status['history_segments'] == 2
    assert status['auto_compact'] is True
    assert status['tokens'] == engine.conversation.estimated_tokens()
    assert status['usable_tokens'] < status['context_window']


def test_segments_start_at_user_messages(tmp_path):
    client = ScriptedClient([
        _call('c1', 'note', {'text': 'x'}),
        _answer('ok'),
    ])
    engine = _engine(client, tmp_path)
    _run_turns(engine, 'do it')
    segments = engine.context_segments()
    assert len(segments) == 1
    assert segments[0]['messages'] == 4      # user, call, result, answer


# -- compacting chosen parts --

def test_compact_replaces_the_chosen_segments(tmp_path):
    client = ScriptedClient([
        _answer('one'), _answer('two'), _answer('three'),
    ])
    engine = _engine(client, tmp_path)
    _run_turns(engine, 'first turn', 'second turn', 'third turn')
    before = engine.conversation.estimated_tokens()

    result = engine.compact_segments(1, 2, 'the first two turns are settled')

    assert result['segments'] == [1, 2]
    assert result['removed_messages'] == 4
    assert result['kept_active_request'] is False
    assert result['tokens_before'] == before
    assert result['tokens_after'] < before
    assert result['tokens_after'] == engine.conversation.estimated_tokens()
    committed = engine.conversation.committed
    assert committed[0]['role'] == 'user'
    assert committed[0]['content'].startswith('<conversation_summary>')
    assert 'the first two turns are settled' in committed[0]['content']
    assert committed[1]['content'] == 'third turn'
    assert len(engine.conversation.archived) == 4
    assert engine.context_segments()[0]['preview'].startswith(
        '<conversation_summary>')
    assert messages_need_repair(engine.conversation.request_messages()) is False


def test_compact_keeps_the_request_of_the_running_turn(tmp_path):
    client = ScriptedClient([
        _call('c1', 'note', {'text': 'early work'}),
        _call('c2', 'session_compact',
              {'first': 1, 'last': 1, 'summary': 'keep: the user asked for X'}),
        _answer('finished'),
    ])
    engine = _engine(client, tmp_path)
    _run_turns(engine, 'do the long thing')

    committed = engine.conversation.committed
    assert [message['role'] for message in committed] == [
        'user', 'user', 'assistant', 'tool', 'assistant']
    assert 'keep: the user asked for X' in committed[0]['content']
    assert committed[1]['content'] == 'do the long thing'
    # the first round of the turn is gone, the second one is intact
    assert committed[2]['tool_calls'][0]['id'] == 'c2'
    assert 'removed_messages' in committed[3]['content']
    assert 'noted: early work' not in json.dumps(committed)
    assert messages_need_repair(committed) is False

    kinds = [kind for kind, _ in engine.drain()]
    assert 'compaction_end' in kinds
    assert any(item.kind == 'notice' and 'Compacted segments 1-1'
               in (item.text or '') for item in engine.items_snapshot())


def test_compact_across_the_history_boundary(tmp_path):
    # The range covers the last committed turn and the first round of the
    # turn in flight: the summary lands in the history, the running request
    # stays in the draft.
    client = ScriptedClient([
        _answer('one'),
        _call('c1', 'note', {'text': 'round one'}),
        _call('c2', 'session_compact',
              {'first': 1, 'last': 2,
               'summary': 'turn one and the first round of turn two'}),
        _answer('done'),
    ])
    engine = _engine(client, tmp_path)
    _run_turns(engine, 'turn one', 'turn two')

    committed = engine.conversation.committed
    assert [message['role'] for message in committed] == [
        'user', 'user', 'assistant', 'tool', 'assistant']
    assert committed[0]['content'].startswith('<conversation_summary>')
    assert 'first round of turn two' in committed[0]['content']
    assert committed[1]['content'] == 'turn two'
    assert committed[2]['tool_calls'][0]['id'] == 'c2'
    assert [message['content'] for message in committed
            if message['role'] == 'user'] == [committed[0]['content'],
                                               'turn two']
    assert 'noted: round one' not in json.dumps(committed)
    assert '"kept_active_request": true' in committed[3]['content']
    assert messages_need_repair(committed) is False


@pytest.mark.parametrize('first, last, summary, message', [
    (0, 1, 'x', '1 <= first <= last <= 1'),
    (2, 1, 'x', '1 <= first <= last <= 1'),
    (1, 2, 'x', '1 <= first <= last <= 1'),
    (1, 1, '   ', 'summary must not be empty'),
    (1, 1, 'x', 'only the request of the running turn'),
])
def test_compact_rejects_what_it_cannot_compact(tmp_path, first, last,
                                                summary, message):
    client = ScriptedClient([_answer('never')])
    engine = _engine(client, tmp_path)
    engine.conversation.stage({'role': 'user', 'content': 'running request'})
    with pytest.raises(ValueError, match=message):
        engine.compact_segments(first, last, summary)
    refused = engine._registry.get('session_compact').run(
        first=first, last=last, summary=summary)
    assert refused.success is False
    assert message in refused.error


# -- who may call the tools --

def test_session_tools_refuse_another_agent(tmp_path):
    engine = _engine(ScriptedClient([_answer('x')]), tmp_path)
    registry = engine._registry
    token = push_context(ToolContext(agent='worker'))
    try:
        results = [registry.get('session_status').run(),
                   registry.get('session_history').run(),
                   registry.get('session_compact').run(first=1, last=1,
                                                       summary='s')]
        for result in results:
            assert result.success is False
            assert "'worker'" in result.error and "'root'" in result.error
    finally:
        pop_context(token)

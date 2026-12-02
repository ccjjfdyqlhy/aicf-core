# tests/test_agent_collab.py
# Mailbox collaboration: spawn, delegated turns, parent mailbox delivery,
# messaging and waiting.

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from aicf.harness.agent.collab import AgentManager
from aicf.harness.agent.engine import ConversationEngine
from aicf.harness.agent.engine_config import AgentSettings, EngineConfig, ModelInfo
from aicf.harness.tools.registry import AnnotatedTool, ManagedToolRegistry


class ScriptedClient:
    """Replays per-call rounds of raw stream events, shared by all agents."""

    model = 'stub'

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.calls = 0
        self.prompts: list[list[str]] = []

    async def stream(self, messages, tools=None, **kwargs):
        self.prompts.append([str(m.get('content') if isinstance(m, dict)
                                 else m.content)[:60] for m in messages])
        index = min(self.calls, len(self.rounds) - 1)
        self.calls += 1
        for event in self.rounds[index]:
            yield event

    def invoke(self, messages, tools=None, **kwargs):
        raise NotImplementedError('engine uses stream')


def _model():
    return ModelInfo(id='m1', provider='p', endpoint='https://x/v1',
                     wire='chat', context_window=32_000, max_output_tokens=1_024,
                     reasoning_style='effort',
                     reasoning_efforts=('low', 'medium', 'high'),
                     reasoning=False)


def _registry():
    registry = ManagedToolRegistry()
    registry.register(AnnotatedTool(
        name='echo', description='echo text', read_only=True,
        parameters={'type': 'object',
                    'properties': {'text': {'type': 'string'}},
                    'required': ['text']},
        handler=lambda text: f'echo: {text}'))
    return registry


def _rounds():
    # round 0 (root, turn 1): delegates; round 1 (child): answers its task;
    # round 2 (root, turn 2): sees the subagent update and answers
    return [
        [{'tool_calls': [{'index': 0, 'id': 'c1', 'name': 'spawn_agent',
                          'arguments': '{"task_name": "scout", "message": "look '
                                        'around"}'}]},
         {'finish': 'tool_calls'}],
        ['scout report: all clear', {'finish': 'stop'}],
        ['root acknowledges: all clear', {'finish': 'stop'}],
    ]


async def _wait_idle(engine, timeout=5.0):
    async def poll():
        # spawn returns before the child task runs; wait for it to start first.
        while engine._task is None or engine.busy() or not engine._work.empty():
            await asyncio.sleep(0.01)
    await asyncio.wait_for(poll(), timeout)


async def _wait_completed(record, timeout=5.0):
    async def poll():
        # completion itself touches the manager, so wait for it before a timeout test.
        while record.status != 'completed':
            await asyncio.sleep(0.01)
    await asyncio.wait_for(poll(), timeout)


async def _wait_activity_settled(manager, quiet=0.05, timeout=2.0):
    """等在途的活动通知全部落地，再去断言「空闲时会超时」。

    子 Agent 的完成通知分两步送达：先改状态（``_wait_completed`` 等的就是
    这个），再 ``_touch()`` 把活动版本 +1。后一步没有等到，于是机器一忙，
    它就可能在 wait_agent 取完快照之后才落地 —— 那一次等待会把「已经发生过
    的事」当成「新活动」，测试随机变红（CI 上表现为 3.12 红、其它版本绿）。

    这里等到活动版本连续 quiet 秒不再变化，才认为 manager 真的闲下来。
    这不是把断言放松：断言仍然是「空闲时必须超时」，只是先把「空闲」这件事
    变成可判定的。
    """
    deadline = time.monotonic() + timeout
    last = manager._activity_version
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        await asyncio.sleep(0.005)
        current = manager._activity_version
        if current != last:
            last = current
            stable_since = time.monotonic()
        elif time.monotonic() - stable_since >= quiet:
            return


def test_spawn_delivers_update_to_parent_mailbox():
    client = ScriptedClient(_rounds())
    registry = _registry()

    async def main():
        root = ConversationEngine(
            client=client, registry=registry, cwd='.',
            model=_model(),
            config=EngineConfig(agents=AgentSettings(max_concurrent=3)),
            system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry,
                               model=_model(),
                               config=AgentSettings(max_concurrent=3))
        manager.attach(root)
        root.start()
        root.submit('scout the area')
        await _wait_idle(root)
        # the child keeps running after the parent's turn ends; wait for it
        async def child_done():
            while manager._agents.get('scout') is None or \
                    manager._agents['scout'].status not in ('completed', 'errored',
                                                            'interrupted'):
                await asyncio.sleep(0.02)
        await asyncio.wait_for(child_done(), timeout=5)
        # a second root turn consumes the mailbox before its model round
        root.submit('what did you find?')
        await _wait_idle(root)
        await manager.shutdown()
        await root.shutdown()
        return root, manager

    root, manager = asyncio.run(main())
    # the child ran and completed
    rows = manager.list_agents()
    child = [row for row in rows if row['name'] == 'scout'][0]
    assert child['status'] == 'completed'
    assert 'all clear' in child['completed']
    # the parent consumed the update in its second turn
    user_messages = [m for m in root.conversation.committed
                     if m['role'] == 'user']
    updates = [m for m in user_messages
               if str(m.get('content', '')).startswith('<subagent_updates>')]
    assert updates, 'the parent turn must stage the mailbox'
    assert 'scout report: all clear' in updates[0]['content']
    assert '<subagent_update agent="scout" status="completed">' in updates[0]['content']


class ReportingClient:
    """A content-driven client for the proactive-report test.

    It is intentionally not a positional script: the root and the child share
    one client, and the auto-report feature adds a turn that a fixed script
    would mis-count.
    """

    model = 'stub'

    def __init__(self):
        self.calls = 0
        self.spawned = False

    async def stream(self, messages, tools=None, **kwargs):
        self.calls += 1
        text = ''
        for message in reversed(messages or []):
            content = (message.get('content') if isinstance(message, dict)
                       else getattr(message, 'content', ''))
            if content:
                text = str(content)
                break
        if '<subagent_updates>' in text or 'sub-agent has finished' in text:
            yield 'root acknowledges: all clear'
            yield {'finish': 'stop'}
        elif 'look around' in text:
            yield 'scout report: all clear'
            yield {'finish': 'stop'}
        elif 'scout the area' in text and not self.spawned:
            self.spawned = True
            yield {'tool_calls': [{
                'index': 0, 'id': 'c1', 'name': 'spawn_agent',
                'arguments': '{"task_name": "scout", "message": "look around"}',
            }]}
            yield {'finish': 'tool_calls'}
        else:
            yield 'waiting for scout'
            yield {'finish': 'stop'}

    def invoke(self, messages, tools=None, **kwargs):
        raise NotImplementedError('engine uses stream')


def test_auto_report_wakes_the_root_after_a_direct_child_finishes():
    """auto_report=True turns a child completion into one proactive root turn.

    The mailbox is still the transport; the new part is that the root model
    does not have to wait for the user's next message before reporting.
    """
    client = ReportingClient()
    registry = _registry()

    async def main():
        root = ConversationEngine(
            client=client, registry=registry, cwd='.', model=_model(),
            config=EngineConfig(agents=AgentSettings(max_concurrent=3,
                                                     auto_report=True)),
            system_provider=lambda: 'sys')
        manager = AgentManager(
            client=client, registry=registry, model=_model(),
            config=AgentSettings(max_concurrent=3, auto_report=True))
        manager.attach(root)
        root.start()
        root.submit('scout the area')

        async def wait_for_report():
            # root delegates -> child answers -> the manager enqueues one
            # report turn -> the root acknowledges it.
            while client.calls < 4 or root.busy() or not root._work.empty():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_report(), timeout=5)
        state = manager.export_state()
        await manager.shutdown()
        await root.shutdown()
        return root, state

    root, state = asyncio.run(main())
    assert client.calls == 4
    prompts = [str(m.get('content', '')) for m in root.conversation.committed]
    assert any('sub-agent has finished' in text for text in prompts)
    assert any(a['name'] == 'scout' and a['status'] == 'completed'
               for a in state['agents'])


def test_auto_report_can_be_disabled():
    """The old mailbox-only behavior stays the default."""
    client = ReportingClient()
    registry = _registry()

    async def main():
        root = ConversationEngine(
            client=client, registry=registry, cwd='.', model=_model(),
            config=EngineConfig(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model(),
                               config=AgentSettings(max_concurrent=3))
        manager.attach(root)
        root.start()
        root.submit('scout the area')
        await _wait_idle(root)

        async def wait_for_child():
            while manager._agents['scout'].status not in ('completed', 'errored'):
                await asyncio.sleep(0.01)
        await asyncio.wait_for(wait_for_child(), timeout=5)
        # give a wrongly-enqueued report turn time to start
        await asyncio.sleep(0.05)
        assert client.calls == 3
        assert not root.busy()
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_state_path_persists_completed_children(tmp_path):
    """The optional state file keeps history across a process restart.

    It is deliberately a history/visibility feature, not an implicit replay:
    an agent that was still running is restored as ``interrupted``.
    """
    import json

    client = ReportingClient()
    registry = _registry()
    state_path = tmp_path / "agents.json"

    async def first_run():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model(),
                               config=AgentSettings(max_concurrent=3),
                               state_path=str(state_path))
        manager.attach(root)
        root.start()
        root.submit('scout the area')
        await _wait_idle(root)

        async def wait_child():
            while manager._agents['scout'].status not in ('completed', 'errored'):
                await asyncio.sleep(0.01)
        await asyncio.wait_for(wait_child(), timeout=5)
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(first_run())
    saved = json.loads(state_path.read_text())
    assert any(a['name'] == 'scout' and a['status'] == 'completed'
               for a in saved['agents'])

    async def second_run():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model(),
                               config=AgentSettings(max_concurrent=3),
                               state_path=str(state_path))
        manager.attach(root)
        rows = manager.list_agents()
        snapshot = manager.agents_snapshot()
        mailbox = manager.consume_mailbox(root)
        await manager.shutdown()
        await root.shutdown()
        return rows, snapshot, mailbox

    rows, snapshot, mailbox = asyncio.run(second_run())
    assert any(row['name'] == 'scout' and row['status'] == 'completed'
               for row in rows)
    assert any(row['name'] == 'scout' for row in snapshot)
    assert any('scout' in message for message in mailbox)


def test_send_message_and_list():
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        # simulate a child record without running a turn
        from aicf.harness.agent.collab import AgentRecord, PENDING_INIT
        child_engine = ConversationEngine(
            client=client, registry=registry, cwd='.', model=_model(),
            agent_name='helper')
        manager._agents['helper'] = AgentRecord(name='helper', parent='root',
                                                depth=1, engine=child_engine,
                                                status=PENDING_INIT)
        result = manager.send_message('helper', 'hello there')
        assert result == {'delivered': True, 'turn_triggered': False}
        assert manager.consume_mailbox(child_engine) == ['From root: hello there']
        assert manager.send_message('ghost', 'x')['delivered'] is False
        rows = manager.list_agents()
        assert {row['name'] for row in rows} == {'root', 'helper'}
        await root.shutdown()

    asyncio.run(main())


def test_spawn_validates_input():
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        with pytest.raises(ValueError):
            await manager.spawn('Bad Name!', 'task')
        with pytest.raises(ValueError):
            await manager.spawn('worker', '   ')
        await root.shutdown()

    asyncio.run(main())


def test_fork_turns_none_starts_blank():
    client = ScriptedClient(_rounds())

    async def main():
        registry = _registry()
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        root.conversation.committed.extend([
            {'role': 'user', 'content': 'earlier context'},
            {'role': 'assistant', 'content': 'earlier answer'},
        ])
        record = await manager.spawn('fresh', 'go', fork_turns='none')
        assert record.engine.conversation.committed == []
        record_all = await manager.spawn('full', 'go', fork_turns='all')
        contents = [m['content'] for m in record_all.engine.conversation.committed]
        assert 'earlier context' in contents
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_wait_agent_reports_activity():
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        from aicf.harness.agent.collab import AgentRecord, RUNNING
        child_engine = ConversationEngine(
            client=client, registry=registry, cwd='.', model=_model(),
            agent_name='busy')
        record = AgentRecord(name='busy', parent='root', depth=1,
                             engine=child_engine, status=RUNNING)
        manager._agents['busy'] = record
        waiter = asyncio.create_task(manager.wait_for_activity(1_000))
        await asyncio.sleep(0.05)
        manager._touch(record)
        result = await waiter
        assert result['timed_out'] is False
        assert 'busy' in result['updated_agents']
        stale = await manager.wait_for_activity(50)
        assert stale['timed_out'] is True
        await root.shutdown()

    asyncio.run(main())


def test_tool_calls_reach_the_manager_loop():
    """send_message / followup_task must work as *tool calls*, not just calls.

    Two regressions this pins down:
    * both handlers bridged a plain sync method through
      ``run_coroutine_threadsafe``, so every model call failed with
      "A coroutine object is required";
    * a spawned child never had ``engine.collab`` set, so the messages
      delivered to its inbox were never staged into its context -- the
      mailbox filled up and nothing read it.

    The engine executes tools through ``registry.execute`` in a worker
    thread, which is the path exercised here.
    """
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        record = await manager.spawn('helper', 'first task')
        await _wait_idle(record.engine)

        # the tool path: a worker thread blocked on the manager's loop
        text, _, error = await asyncio.to_thread(
            registry.execute, 'send_message',
            {'target': 'helper', 'message': 'hello there'})
        assert not error, text
        assert json.loads(text) == {'delivered': True, 'turn_triggered': False}

        text, _, error = await asyncio.to_thread(
            registry.execute, 'followup_task',
            {'target': 'helper', 'message': 'and again'})
        assert not error, text
        assert json.loads(text)['turn_triggered'] is True

        # the triggered turn ran, and it staged both inbox messages
        await _wait_idle(record.engine)
        staged = [str(m.get('content')) for m in record.engine.conversation.committed
                  if m.get('role') == 'user']
        assert any('From root: hello there' in m for m in staged), staged
        assert any('From root: and again' in m for m in staged), staged

        text, _, error = await asyncio.to_thread(registry.execute,
                                                'list_agents', {})
        assert not error, text
        assert {row['name'] for row in json.loads(text)} == {'root', 'helper'}

        await _wait_completed(record)
        text, _, error = await asyncio.to_thread(registry.execute,
                                                 'wait_agent',
                                                 {'timeout_ms': 10})
        assert not error, text
        assert json.loads(text)['timed_out'] is True

        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_spawn_tool_returns_a_receipt_not_the_live_record():
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        text, _, error = await asyncio.to_thread(
            registry.execute, 'spawn_agent',
            {'task_name': 'kid', 'message': 'do the thing'})
        assert not error, text
        receipt = json.loads(text)
        assert receipt['agent'] == 'kid' and receipt['parent'] == 'root'
        assert receipt['depth'] == 1
        assert 'object at 0x' not in text, 'no live engine in the transcript'
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_long_report_keeps_its_head():
    """A long child report must not lose its summary to a tail-only slice."""
    long_text = 'HEAD: the conclusion. ' + ('filler ' * 900) + 'TAIL: done.'
    client = ScriptedClient([[long_text, {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        record = await manager.spawn('reporter', 'write it up')
        while record.status not in ('completed', 'errored', 'interrupted'):
            await asyncio.sleep(0.02)
        await manager.shutdown()
        await root.shutdown()
        return record

    record = asyncio.run(main())
    assert record.status == 'completed'
    assert record.final_message.startswith('HEAD: the conclusion.')
    assert record.final_message.rstrip().endswith('TAIL: done.')
    assert 'elided from the middle' in record.final_message
    assert len(record.final_message) < 4_200


class DelegatingClient:
    """Delegates when the task says 'delegate', answers otherwise.

    Lets a test build a three-level tree (root -> kid -> grandkid) without a
    per-agent script: the depth comes from the task text, not from call order.
    """

    model = 'stub'

    def __init__(self):
        self.calls = 0
        self.children = iter(['grandkid'])

    async def stream(self, messages, tools=None, **kwargs):
        self.calls += 1
        msgs = [m.to_dict() if hasattr(m, 'to_dict') else dict(m)
                for m in messages]
        if any(m.get('role') == 'tool' for m in msgs):
            yield 'kid final: done with my delegation'
            yield {'finish': 'stop'}
            return
        last_user = next((str(m.get('content') or '') for m in reversed(msgs)
                          if m.get('role') == 'user'), '')
        if 'delegate' in last_user:
            name = next(self.children)
            yield {'tool_calls': [{'index': 0, 'id': 'c1', 'name': 'spawn_agent',
                                   'arguments': json.dumps({'task_name': name,
                                                            'message': 'dig'})}]}
            yield {'finish': 'tool_calls'}
            return
        yield 'grand report: found the thing'
        yield {'finish': 'stop'}

    def invoke(self, messages, tools=None, **kwargs):
        raise NotImplementedError


def test_a_child_waits_for_the_children_it_started():
    """A kid that finishes before its grandkid must not swallow the report.

    Regression: the update landed in the kid's inbox after the kid's only turn
    had ended, and nothing ever drives another turn on a finished agent, so the
    grandkid's findings never reached anyone.
    """
    client = DelegatingClient()
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        kid = await manager.spawn('kid', 'delegate this')

        async def settled():
            while kid.status not in ('completed', 'errored', 'interrupted'):
                await asyncio.sleep(0.02)
        await asyncio.wait_for(settled(), timeout=10)

        assert kid.status == 'completed', kid.status
        grandkid = manager._agents['grandkid']
        assert grandkid.status == 'completed'
        assert 'found the thing' in kid.final_message, kid.final_message
        assert '<reports received after this agent finished>' in kid.final_message

        # and the parent sees one update for the kid that carries it all
        updates = manager.consume_mailbox(root)
        assert len(updates) == 1, updates
        assert 'found the thing' in updates[0]
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_wait_agent_wakes_up_when_activity_happens():
    """wait_agent has to be released by activity, and only by activity."""
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        record = await manager.spawn('helper', 'work')

        def touch_later():
            time.sleep(0.05)
            manager._touch(record)      # a worker thread, as the tools do

        threading.Thread(target=touch_later, name='touch', daemon=True).start()
        text, _, error = await asyncio.to_thread(
            registry.execute, 'wait_agent', {'timeout_ms': 5_000})
        assert not error, text
        result = json.loads(text)
        assert result['timed_out'] is False, result
        assert 'helper' in result['updated_agents'], result

        # let the child finish first: its completion is activity too
        await _wait_idle(record.engine)
        await _wait_completed(record)
        await _wait_activity_settled(manager)

        # an idle manager times out instead of hanging
        text, _, error = await asyncio.to_thread(
            registry.execute, 'wait_agent', {'timeout_ms': 10})
        assert not error, text
        assert json.loads(text)['timed_out'] is True
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())


def test_shutdown_stops_the_child_engines_too():
    """A child's run loop must not outlive the manager.

    Regression: only the record was settled, the child engine kept awaiting
    work until the loop closed, and the process printed "Task was destroyed
    but it is pending" plus an "Event loop is closed" traceback per child.
    """
    client = ScriptedClient([['ok', {'finish': 'stop'}]])
    registry = _registry()

    async def main():
        root = ConversationEngine(client=client, registry=registry, cwd='.',
                                  model=_model(), system_provider=lambda: 'sys')
        manager = AgentManager(client=client, registry=registry, model=_model())
        manager.attach(root)
        record = await manager.spawn('helper', 'work')
        await _wait_idle(record.engine)
        assert record.engine._task is not None

        await manager.shutdown()
        await root.shutdown()
        assert record.engine._task is None, 'the child engine is still running'

    asyncio.run(main())

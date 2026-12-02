# tests/test_agent_durable.py
# Durable agent records, explicit resume, and TaskScheduler recovery.

from __future__ import annotations

import asyncio
import time

from aicf.harness.agent import (
    AgentManager,
    AgentSettings,
    ConversationEngine,
    DurableAgentStore,
    EngineConfig,
    ModelInfo,
)
from aicf.harness.tools.registry import ManagedToolRegistry
from aicf.harness.transcript import SessionStore
from aicf.infra.tasks import TaskScheduler


class EchoClient:
    model = 'stub'

    async def stream(self, messages, tools=None, **kwargs):
        text = ''
        for message in reversed(messages or []):
            content = (message.get('content') if isinstance(message, dict)
                       else getattr(message, 'content', ''))
            if content:
                text = str(content)
                break
        if 'look around' in text:
            yield 'scout report: all clear'
        else:
            yield 'ok'
        yield {'finish': 'stop'}

    def invoke(self, messages, tools=None, **kwargs):
        raise NotImplementedError('engine uses stream')


def _model():
    return ModelInfo(id='m1', provider='p', endpoint='https://x/v1',
                     wire='chat', context_window=32_000,
                     max_output_tokens=1_024)


def _root(client, store=None):
    return ConversationEngine(
        client=client, registry=ManagedToolRegistry(), cwd='.',
        model=_model(), config=EngineConfig(), store=store,
        system_provider=lambda: 'sys')


def _running_row(name='scout', prompt='look around'):
    now = time.time()
    return {
        'name': name, 'parent': 'root', 'depth': 1, 'status': 'running',
        'prompt': prompt, 'agent_type': '', 'fork_turns': None, 'system': '',
        'final_message': '', 'error': '', 'attempts': 0, 'task_id': '',
        'created_at': now, 'updated_at': now, 'meta': {},
    }


def test_durable_store_roundtrip_and_mailbox(tmp_path):
    store = DurableAgentStore(str(tmp_path / 'agents.db'))
    try:
        store.save(_running_row())
        loaded = store.load('scout')
        assert loaded['status'] == 'running'
        assert loaded['prompt'] == 'look around'
        assert loaded['fork_turns'] is None

        store.enqueue('root', 'first update')
        store.enqueue('root', 'second update')
        assert store.pending('root') == ['first update', 'second update']
        assert store.consume('root') == ['first update', 'second update']
        assert store.consume('root') == []

        assert store.mark_interrupted() == 1
        assert store.load('scout')['status'] == 'interrupted'
    finally:
        store.close()


def test_restore_marks_running_as_interrupted_and_resume_rebuilds(tmp_path):
    store = DurableAgentStore(str(tmp_path / 'agents.db'))
    store.save(_running_row())
    client = EchoClient()

    async def main():
        root = _root(client)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            durable_store=store, resume_policy='manual')
        manager.attach(root)
        restored = manager._agents['scout']
        assert restored.engine is None
        assert restored.status == 'interrupted'
        assert restored.prompt == 'look around'

        resumed = await manager.resume_agent('scout')
        assert resumed is not None
        assert resumed.attempts == 1
        await asyncio.wait_for(resumed.task, timeout=5)
        assert resumed.status == 'completed'
        assert 'all clear' in table_final(manager, 'scout')
        assert store.load('scout')['status'] == 'completed'
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())
    store.close()


def table_final(manager, name):
    record = manager._agents[name]
    return record.final_message


def test_resume_policy_auto_resumes_direct_children(tmp_path):
    store = DurableAgentStore(str(tmp_path / 'agents.db'))
    store.save(_running_row())
    client = EchoClient()

    async def main():
        root = _root(client)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            durable_store=store, resume_policy='auto')
        manager.attach(root)

        async def wait_done():
            # resume_pending replaces the restored record with a live one.
            while manager._agents['scout'].status not in ('completed', 'errored'):
                await asyncio.sleep(0.01)
        await asyncio.wait_for(wait_done(), timeout=5)
        record = manager._agents['scout']
        assert record.status == 'completed'
        assert 'all clear' in record.final_message
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())
    store.close()


def test_resume_reloads_the_saved_child_session(tmp_path):
    """When a child session was saved, resume continues it instead of replaying.

    The durable row stores the child session name.  A crash after a completed
    turn therefore keeps the steps/tool transcript; resume loads it and sends
    a continuation message, not the original prompt again.
    """
    durable = DurableAgentStore(str(tmp_path / 'agents.db'))
    sessions = SessionStore(tmp_path / 'sessions')
    client = EchoClient()

    async def first_run():
        root = _root(client, store=sessions)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            store=sessions, durable_store=durable,
            resume_policy='manual')
        manager.attach(root)
        record = await manager.spawn('scout', 'look around', parent='root')
        await asyncio.wait_for(record.task, timeout=5)
        assert record.session_name
        assert record.status == 'completed'
        await manager.shutdown()
        await root.shutdown()
        return record.session_name

    session_name = asyncio.run(first_run())
    # Simulate a crash after the child's turn had been saved.
    row = durable.load('scout')
    row['status'] = 'running'
    durable.save(row)

    async def second_run():
        root = _root(client, store=sessions)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            store=sessions, durable_store=durable,
            resume_policy='manual')
        manager.attach(root)
        assert manager._agents['scout'].session_name == session_name
        resumed = await manager.resume_agent('scout')
        await asyncio.wait_for(resumed.task, timeout=5)
        assert resumed.meta['loaded_session'] is True
        assert resumed.session_name == session_name
        assert resumed.status == 'completed'
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(second_run())
    durable.close()


def test_resume_does_not_replay_completed_unless_forced(tmp_path):
    store = DurableAgentStore(str(tmp_path / 'agents.db'))
    row = _running_row()
    row['status'] = 'completed'
    row['final_message'] = 'already done'
    store.save(row)
    client = EchoClient()

    async def main():
        root = _root(client)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            durable_store=store, resume_policy='manual')
        manager.attach(root)
        assert manager._agents['scout'].status == 'completed'
        assert await manager.resume_agent('scout') is None
        assert manager.schedule_pending() == []

        forced = await manager.resume_agent('scout', force=True)
        assert forced is not None
        assert forced.attempts == 1
        await asyncio.wait_for(forced.task, timeout=5)
        assert forced.status == 'completed'
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())
    store.close()


def test_task_scheduler_resumes_a_pending_agent(tmp_path):
    store = DurableAgentStore(str(tmp_path / 'agents.db'))
    store.save(_running_row())
    scheduler = TaskScheduler(str(tmp_path / 'tasks.db'), tick=0.05)
    client = EchoClient()

    async def main():
        root = _root(client)
        manager = AgentManager(
            client=client, registry=root._registry, model=_model(),
            config=AgentSettings(max_concurrent=3),
            durable_store=store, scheduler=scheduler,
            resume_policy='manual')
        manager.attach(root)
        assert manager._agents['scout'].status == 'interrupted'
        task_ids = manager.schedule_pending()
        assert task_ids
        scheduler.start()

        async def wait_done():
            # The scheduler resumes by replacing the restored record.
            while manager._agents['scout'].status not in ('completed', 'errored'):
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait_done(), timeout=8)
        scheduler.stop()
        record = manager._agents['scout']
        assert record.status == 'completed'
        assert 'all clear' in record.final_message
        await manager.shutdown()
        await root.shutdown()

    asyncio.run(main())
    store.close()

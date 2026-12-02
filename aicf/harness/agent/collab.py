# harness/agent/collab.py
# Multi-agent collaboration primitives: mailboxes, delegation and waiting.
#
# An AgentManager turns one ConversationEngine into the root of a team.  It
# registers a handful of collaboration tools (spawn / message / wait /
# interrupt / list), spawns child engines for delegated work, and delivers
# each child's outcome back to its parent's mailbox as a
# <subagent_update agent=... status=...> block.  The parent's turn loop
# consumes its mailbox before every model round, so updates reach the model
# as ordinary conversation content - no side channel, no magic.

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from aicf.infra.models.base import IChatClient

from .durable import DurableAgentStore
from .engine import ConversationEngine
from .engine_config import AgentSettings, EngineConfig, ModelInfo
from ..tools.registry import AnnotatedTool, ManagedToolRegistry

logger = logging.getLogger("aicf.harness.collab")

ROOT_AGENT = 'root'
_TASK_NAME_RE = re.compile(r'^[a-z0-9_]+$')

SUBAGENT_SYSTEM = (
    'You are a sub-agent. Complete the delegated task and report the result. '
    'Do not talk to the terminal user; report blockers back to your parent. '
    'You may delegate sub-tasks yourself while depth allows it.'
)

# child lifecycle
PENDING_INIT = 'pending_init'
RUNNING = 'running'
INTERRUPTED = 'interrupted'
COMPLETED = 'completed'
ERRORED = 'errored'
SHUTDOWN = 'shutdown'

ACTIVE_STATES = (PENDING_INIT, RUNNING)


@dataclass
class AgentRecord:
    name: str
    parent: Optional[str]
    depth: int
    # ``None`` only for records restored from a previous process: they are
    # history/visibility, not live execution handles.
    engine: Optional[ConversationEngine]
    status: str = PENDING_INIT
    final_message: str = ''
    error: str = ''
    inbox: deque = field(default_factory=deque)
    task: asyncio.Task | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    # ── replay / recovery metadata ──────────────────────────
    # These are persisted so an explicit resume can rebuild the child with
    # the same task, profile and fork policy after a restart.
    prompt: str = ''
    agent_type: str = ''
    fork_turns: Any = None
    system: str = ''
    attempts: int = 0
    task_id: str = ''
    session_name: str = ''
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """A serialisable view for logs, transports and app-side persistence.

        The live engine and asyncio task are deliberately excluded: they are
        process-local handles, not state a UI or a restart should replay.
        ``inbox`` is copied so a caller can persist the pending updates
        without mutating the live mailbox.
        """
        return {
            'name': self.name,
            'parent': self.parent,
            'depth': self.depth,
            'status': self.status,
            'final_message': self.final_message,
            'error': self.error,
            'inbox': list(self.inbox),
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'prompt': self.prompt,
            'agent_type': self.agent_type,
            'fork_turns': self.fork_turns,
            'system': self.system,
            'attempts': self.attempts,
            'task_id': self.task_id,
            'session_name': self.session_name,
            'meta': dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *,
                  engine: ConversationEngine | None = None) -> 'AgentRecord':
        record = cls(
            name=str(raw.get('name') or ''),
            parent=raw.get('parent'),
            depth=int(raw.get('depth') or 0),
            engine=engine,
            status=str(raw.get('status') or PENDING_INIT),
            final_message=str(raw.get('final_message') or ''),
            error=str(raw.get('error') or ''),
            created_at=float(raw.get('created_at') or time.time()),
            updated_at=float(raw.get('updated_at') or time.time()),
            prompt=str(raw.get('prompt') or ''),
            agent_type=str(raw.get('agent_type') or ''),
            fork_turns=raw.get('fork_turns'),
            system=str(raw.get('system') or ''),
            attempts=int(raw.get('attempts') or 0),
            task_id=str(raw.get('task_id') or ''),
            session_name=str(raw.get('session_name') or ''),
            meta=dict(raw.get('meta') or {}),
        )
        for message in raw.get('inbox') or []:
            record.inbox.append(str(message))
        return record


@dataclass
class AgentTypeSpec:
    """A named child profile: system text, model and tool allowlist.

    ``model`` is an opaque identifier the manager's ``model_resolver``
    understands (an application typically owns provider routing); '' keeps
    the parent's model.  An empty ``tools`` list inherits every registered
    tool; a non-empty one restricts the child to those names.
    """

    name: str
    system: str = ''
    model: str = ''
    tools: list[str] = field(default_factory=list)


def _sanitize(name: str) -> str:
    safe = re.sub(r'[^a-z0-9_]', '_', str(name).strip().lower())
    return safe.strip('_')[:48] or 'agent'


def _safe_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Context fork: user messages and plain assistant messages only.

    Tool-call exchanges belong to the turn that made them; copying them into
    a fresh child leaves dangling tool results no provider will accept.
    """
    return [copy.deepcopy(m) for m in messages
            if m.get('role') == 'user'
            or (m.get('role') == 'assistant' and not m.get('tool_calls'))]


def _last_assistant_text(engine: ConversationEngine) -> str:
    for item in reversed(engine.items_snapshot()):
        if item.kind == 'assistant' and item.text:
            return item.text
    return ''


def _tail_text(engine: ConversationEngine, limit: int = 400) -> str:
    """The end of the last assistant message: the live view wants the tail."""
    return _last_assistant_text(engine)[-limit:]


def _report_text(engine: ConversationEngine, limit: int = 4_000) -> str:
    """The child's final report, trimmed at both ends when it is too long.

    A report is read from the top: cutting the head (a plain tail slice)
    keeps the epilogue and drops the summary, and the parent then cannot
    tell what the child actually concluded.  Long reports keep both ends
    and say how much was elided.
    """
    text = _last_assistant_text(engine)
    if len(text) <= limit:
        return text
    head = limit * 3 // 5
    tail = limit - head
    elided = len(text) - limit
    return (f'{text[:head]}\n\n... <report truncated: {elided} characters '
            f'elided from the middle> ...\n\n{text[-tail:]}')


class _ChildMailbox:
    """What a child engine sees as ``engine.collab``.

    A child must consume its own mailbox -- that is how ``send_message`` and
    its parent's answers reach its context -- but it must not drain the
    manager's announcement queue.  That queue belongs to the root engine's
    transcript pump, and a child's sink feeds announcements back into it, so
    a child draining it would push the same events round forever.  Hence a
    proxy: mailboxes yes, announcements no.
    """

    def __init__(self, manager: 'AgentManager') -> None:
        self._manager = manager

    def drain_events(self, limit: int = 1_000) -> list[tuple[str, dict]]:
        return []

    def consume_mailbox(self, engine: ConversationEngine) -> list[str]:
        return self._manager.consume_mailbox(engine)

    def settle_mailbox(self, engine: ConversationEngine) -> int:
        return self._manager.settle_mailbox(engine)

    def agents_snapshot(self) -> list[dict[str, Any]]:
        return self._manager.agents_snapshot()


class AgentManager:
    """Delegation and mailboxes over a tree of ConversationEngines.

    The root engine is the one the application drives; children are spawned
    through the ``spawn_agent`` tool (or ``spawn()`` directly).  Every agent
    owns an inbox; a child posts one ``<subagent_update>`` block to its
    parent when it finishes, and the parent stages its mailbox as a user
    message before the next model round.

    ``config.auto_report`` additionally enqueues one root turn when a direct
    child finishes, so the main model can speak first.  ``state_path`` writes
    an atomic JSON history; on restart completed records are restored and a
    still-running record becomes ``interrupted`` (never replayed).
    """

    def __init__(self, *, client: IChatClient, registry: ManagedToolRegistry,
                 model: ModelInfo | None = None,
                 config: AgentSettings | None = None,
                 cwd: str = '',
                 store=None,
                 state_path: str | None = None,
                 durable_store: DurableAgentStore | None = None,
                 scheduler: Any = None,
                 resume_policy: str = 'manual',
                 model_resolver: Optional[Callable[
                     [str], tuple[IChatClient, ModelInfo] | None]] = None
                 ) -> None:
        self._client = client
        self._registry = registry
        self._model = model or ModelInfo()
        self.config = config or AgentSettings()
        self._cwd = cwd
        self._store = store
        # Optional JSON snapshot.  A restart can show what ran and what each
        # agent reported; live asyncio tasks are never replayed implicitly.
        self._state_path = os.fspath(state_path) if state_path else ''
        # Optional SQLite history + mailbox.  This is the durable source the
        # recovery scheduler reads; the JSON snapshot stays as a light export.
        self._durable = durable_store
        self._scheduler = scheduler
        self._resume_policy = (resume_policy or 'manual').lower()
        if (self._scheduler is not None
                and hasattr(self._scheduler, 'register_executor')):
            self._scheduler.register_executor('agent.resume',
                                              self._scheduler_resume)
        # resolves an AgentTypeSpec's model identifier to (client, ModelInfo)
        self._model_resolver = model_resolver
        self._agent_types: dict[str, AgentTypeSpec] = {}
        self._agents: dict[str, AgentRecord] = {}
        # set by ``_touch`` (from any thread) to release wait_for_activity
        self._wake = asyncio.Event()
        self._activity_version = 0
        self._events: deque[tuple[str, dict]] = deque(maxlen=2_000)
        # the full child stream (deltas, tool output, usage); the engine's
        # pump never consumes it, a UI drains it itself
        self._activity: deque[tuple[str, dict]] = deque(maxlen=2_000)
        # mailbox updates handed to a turn, kept until that turn commits
        self._pending_mailbox: dict[int, list[str]] = {}
        # False silences the transcript forwarding for a UI that consumes
        # the activity stream itself
        self.forward_events = True
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown = False

    # ── wiring ──────────────────────────────────────────────
    def attach(self, engine: ConversationEngine,
               loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Make an engine the root, register the tools, capture the loop.

        ``loop`` is the loop the manager lives on; it defaults to the
        running one, which only exists when attach is called from inside it.
        """
        self._loop = loop or asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._agents[ROOT_AGENT] = AgentRecord(
            name=ROOT_AGENT, parent=None, depth=0, engine=engine,
            status=RUNNING)
        engine.collab = self
        self._restore_state()
        self.reinstall_tools()
        if self._resume_policy == 'auto':
            if self._scheduler is not None:
                self.schedule_pending()
            elif self._loop.is_running():
                self._loop.create_task(self.resume_pending())

    def extra_tools(self) -> list[AnnotatedTool]:
        """Additional tools registered with the collaboration suite."""
        return []

    def reinstall_tools(self) -> None:
        """Re-register the collaboration tools after a registry refresh."""
        for tool in self._collab_tools() + self.extra_tools():
            self._registry.register(tool, replace=True, source='collab')

    def set_model(self, model: ModelInfo, client: IChatClient | None = None
                  ) -> None:
        """Future children spawn with this model; the client is optional."""
        self._model = model
        if client is not None:
            self._client = client

    # ── optional durable history ─────────────────────────────
    def _restore_state(self) -> None:
        """Load records from the durable store / ``state_path``.

        A record that was still active when the old process died becomes
        ``interrupted`` instead of silently pretending to be running.  The
        app decides whether to re-spawn it; this layer never replays
        effectful work on its own.
        """
        if self._durable is not None:
            self._durable.mark_interrupted()
            for raw in self._durable.list():
                self._merge_restored_record(raw)
            root = self._agents.get(ROOT_AGENT)
            if root is not None:
                for message in self._durable.pending(ROOT_AGENT):
                    if message not in root.inbox:
                        root.inbox.append(message)

        if not self._state_path:
            return
        path = Path(self._state_path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            logger.warning('could not read agent state %s', path, exc_info=True)
            return
        for raw in data.get('agents') or []:
            if isinstance(raw, dict):
                self._merge_restored_record(raw)

    def _merge_restored_record(self, raw: dict[str, Any]) -> None:
        name = str(raw.get('name') or '')
        if not name:
            return
        if name == ROOT_AGENT:
            root = self._agents.get(ROOT_AGENT)
            if root is not None:
                for message in raw.get('inbox') or []:
                    text = str(message)
                    if text not in root.inbox:
                        root.inbox.append(text)
            return
        if name in self._agents:
            return
        status = str(raw.get('status') or SHUTDOWN)
        final = str(raw.get('final_message') or '')
        error = str(raw.get('error') or '')
        if status in ACTIVE_STATES:
            status = INTERRUPTED
            final = (final or '(process restarted before this agent '
                      'finished; re-spawn it explicitly if it is still '
                      'needed)')
        record = AgentRecord.from_dict({**raw, 'status': status,
                                        'final_message': final,
                                        'error': error}, engine=None)
        if self._durable is not None:
            for message in self._durable.pending(name):
                if message not in record.inbox:
                    record.inbox.append(message)
        self._agents[name] = record

    def _save_state(self) -> None:
        """Persist the durable rows and (optionally) the JSON snapshot."""
        if self._durable is not None:
            try:
                for record in self._agents.values():
                    self._durable.save(record.to_dict())
            except Exception:      # noqa: BLE001 - history never kills a turn
                logger.warning('could not write durable agent state',
                               exc_info=True)
        if not self._state_path:
            return
        path = Path(self._state_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + '.tmp')
            tmp.write_text(json.dumps(self.export_state(), ensure_ascii=False,
                                      indent=2), encoding='utf-8')
            os.replace(tmp, path)
        except OSError:
            logger.warning('could not write agent state %s', path, exc_info=True)

    # ── agent types ─────────────────────────────────────────
    def register_agent_type(self, spec: AgentTypeSpec) -> None:
        self._agent_types[spec.name] = spec

    def agent_type(self, name: str) -> AgentTypeSpec | None:
        return self._agent_types.get(name)

    async def shutdown(self) -> None:
        """Stop every child engine and settle the records.

        The root engine belongs to the application, which shuts it down
        itself; a child was created here, so its engine has to be closed here
        too.  Skipping that step left every child's run loop alive until the
        event loop died -- at exit the process printed "Task was destroyed but
        it is pending" / "Event loop is closed" for each of them.
        """
        self._shutdown = True
        for record in list(self._agents.values()):
            if record.engine is not None:
                record.engine.interrupt()
            if record.task is not None:
                try:
                    await asyncio.wait_for(record.task, timeout=5)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    record.task.cancel()
            if record.status in ACTIVE_STATES:
                record.status = SHUTDOWN    # finished agents keep their outcome
            if record.name == ROOT_AGENT or record.engine is None:
                continue
            try:
                await record.engine.shutdown()
            except Exception:      # noqa: BLE001 - one engine must not block exit
                logger.warning('agent %s did not shut down cleanly',
                               record.name, exc_info=True)
        self._save_state()

    # ── engine-facing protocol ──────────────────────────────
    def consume_mailbox(self, engine: ConversationEngine) -> list[str]:
        """Take the inbox, but remember it until the turn that used it commits.

        A turn that fails or is interrupted after the updates were staged
        would drop them for good -- the parent never learns what its
        sub-agents found.  The copy kept here lets :meth:`settle_mailbox`
        return the undelivered updates when the turn ends.
        """
        record = self._record_for(engine)
        if record is None:
            return []
        messages = list(record.inbox)
        record.inbox.clear()
        if self._durable is not None:
            for message in self._durable.consume(record.name):
                if message not in messages:
                    messages.append(message)
        if messages:
            self._pending_mailbox.setdefault(id(engine), []).extend(messages)
        return messages

    def requeue_mailbox(self, engine: ConversationEngine,
                        messages: list[str]) -> None:
        record = self._record_for(engine)
        if record is None:
            return
        for message in reversed(messages):
            record.inbox.appendleft(message)
        if self._durable is not None:
            self._durable.requeue(record.name, messages)

    def settle_mailbox(self, engine: ConversationEngine) -> int:
        """Requeue the sub-agent updates a turn never put into the history.

        Called when the turn ends: the engine has committed or rolled back
        by then, so the history says which updates made it through.  Returns
        how many updates were put back.
        """
        pending = self._pending_mailbox.pop(id(engine), [])
        if not pending:
            return 0
        history = ''
        for message in engine.conversation.committed:
            content = message.get('content')
            if isinstance(content, str):
                history += content
        lost = [text for text in pending if text not in history]
        if lost:
            self.requeue_mailbox(engine, lost)
        return len(lost)

    def agents_snapshot(self) -> list[dict[str, Any]]:
        rows = []
        for record in self._agents.values():
            live = ''
            if record.engine is not None and record.engine.busy():
                live = _tail_text(record.engine)
            rows.append({'name': record.name, 'status': record.status,
                         'live': live})
        return rows

    def export_state(self) -> dict[str, Any]:
        """Export the agent tree for logs, a UI or app-side persistence.

        The result is JSON-friendly and intentionally excludes process-local
        handles (engine, asyncio task).  An application can write it wherever
        it keeps session state; on restart it can use it to show what ran and
        what each agent reported, while the new process decides which work to
        resume explicitly.
        """
        return {
            'exported_at': time.time(),
            'agents': [record.to_dict() for record in self._agents.values()],
        }

    def drain_events(self, limit: int = 1_000) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        while len(out) < limit and self._events:
            out.append(self._events.popleft())
        return out

    def drain_activity(self, limit: int = 1_000) -> list[tuple[str, dict]]:
        """Drain the full child stream (deltas, tool output, usage).

        The engine's round pump consumes only :meth:`drain_events`; this
        stream belongs to the application, which can read it per frame
        without starving the transcript.
        """
        out: list[tuple[str, dict]] = []
        while len(out) < limit and self._activity:
            out.append(self._activity.popleft())
        return out

    # ── spawning ────────────────────────────────────────────
    async def spawn(self, name: str, message: str, *,
                    agent_type: str = '',
                    fork_turns: str | int | None = None,
                    system: str = '',
                    parent: str | None = None,
                    session_name: str | None = None,
                    load_session: bool = False,
                    continuation_message: str | None = None) -> AgentRecord:
        if not _TASK_NAME_RE.match(str(name)):
            raise ValueError('task_name must match ^[a-z0-9_]+$')
        name = _sanitize(name)
        parent = _sanitize(parent) if parent else self._current_name()
        parent_record = self._agents.get(parent)
        depth = (parent_record.depth + 1) if parent_record else 0
        if not _TASK_NAME_RE.match(name):
            raise ValueError('task_name must match ^[a-z0-9_]+$')
        if not message.strip():
            raise ValueError('message must not be empty')
        if depth > self.config.max_depth:
            raise ValueError(f'max depth {self.config.max_depth} exceeded')
        if name in self._agents and self._agents[name].status in ACTIVE_STATES:
            raise ValueError(f'agent {name} is already active')
        active = [r for r in self._agents.values() if r.status in ACTIVE_STATES]
        if len(active) >= max(1, self.config.max_concurrent):
            raise ValueError('too many concurrent agents')

        spec = self._agent_types.get(agent_type or self.config.default_type)
        extra = system or (spec.system if spec is not None else '')
        model_info = self._model
        client = self._client
        if spec is not None and spec.model:
            resolved = (self._model_resolver(spec.model)
                        if self._model_resolver else None)
            if resolved is not None:
                client, model_info = resolved
            else:
                logger.warning('no client resolved for agent type model %s; '
                               'the child inherits the parent model',
                               spec.model)
        allowed_tools = set(spec.tools) if spec is not None and spec.tools \
            else None

        child = ConversationEngine(
            client=client, registry=self._registry,
            store=self._store, cwd=self._cwd, model=model_info,
            config=EngineConfig(agents=self.config),
            system_provider=lambda: self._child_system(
                parent_record, extra, model_info),
            allowed_tools=allowed_tools, agent_name=name)
        child.sink = _forwarding_sink(child, self)
        # without this a child never stages the messages sent to it:
        # ``send_message`` would fill an inbox nothing ever reads
        child.collab = _ChildMailbox(self)
        session_name = (session_name
                        or f'agent-{name}-{time.time_ns()}')
        child.session_name = session_name
        loaded_session = False
        if load_session:
            try:
                loaded_session = bool(child.load_session(session_name))
            except Exception:      # noqa: BLE001 - a bad session is not fatal
                logger.warning('agent %s could not load session %s',
                               name, session_name, exc_info=True)
        if fork_turns is None:
            fork_turns = self.config.default_fork_turns
        if loaded_session:
            history = []
        elif fork_turns == 'none':
            history = []
        elif fork_turns == 'all':
            history = (_safe_history(parent_record.engine.request_messages())
                       if parent_record and parent_record.engine is not None
                       else [])
        else:
            try:
                keep = int(fork_turns)
            except (TypeError, ValueError):
                raise ValueError('fork_turns must be none, all or an integer')
            history = (_safe_history(parent_record.engine.request_messages())
                       if parent_record and parent_record.engine is not None
                       else [])
            starts = [i for i, m in enumerate(history) if m.get('role') == 'user']
            if 0 < keep < len(starts):
                history = history[starts[-keep]:]
        child.conversation.committed.extend(history)
        record = AgentRecord(
            name=name, parent=parent, depth=depth, engine=child,
            prompt=message, agent_type=agent_type or '',
            fork_turns=fork_turns, system=system, session_name=session_name,
            meta={'loaded_session': loaded_session})
        self._agents[name] = record
        self._touch(record)
        self._save_state()
        run_message = (continuation_message
                       if loaded_session and continuation_message
                       else message)
        if self._loop.is_running():
            record.task = self._loop.create_task(
                self._run_child(record, run_message))
        else:
            logger.warning('agent %s spawned on a non-running loop; it is '
                           'recorded but will not execute', name)
        return record

    async def _run_child(self, record: AgentRecord, message: str) -> None:
        record.status = RUNNING
        self._touch(record)
        self._save_state()
        engine = record.engine
        try:
            engine.start()
            engine.submit(message)
            while engine.busy() or not engine._work.empty():
                await asyncio.sleep(0.02)
            late = await self._settle_descendants(record)
            record.status = (INTERRUPTED if engine.last_turn_interrupted
                             else COMPLETED)
            record.final_message = _report_text(engine) or '(no response)'
            if late:
                # Its own turn ended before these arrived; ride them along so
                # the report the parent receives is not missing the work this
                # agent started.
                record.final_message += (
                    '\n\n<reports received after this agent finished>\n'
                    + '\n'.join(late))
        except Exception as error:    # noqa: BLE001 - a child failing is a report
            record.status = ERRORED
            record.error = str(error)
            record.final_message = f'(error) {error}'
        finally:
            self._touch(record)
            self._deliver_to_parent(record)

    async def resume_agent(self, name: str, *,
                           message: str | None = None,
                           force: bool = False) -> AgentRecord | None:
        """Re-spawn an interrupted/historical agent explicitly.

        The original task prompt, profile, fork policy and system suffix are
        stored on the record, so a restart does not need the old engine.  A
        live agent is returned unchanged.  By default only ``interrupted`` /
        ``pending_init`` records are resumed; ``force=True`` re-runs a
        completed/errored record as a new attempt.  ``None`` means there is
        nothing to resume (unknown name / no prompt / not resumable).
        """
        record = self._agents.get(_sanitize(name))
        if record is None:
            return None
        if record.engine is not None and record.status in ACTIVE_STATES:
            return record
        if not force and record.status not in (INTERRUPTED, PENDING_INIT):
            return None
        prompt = (message if message is not None else record.prompt).strip()
        if not prompt:
            logger.warning('agent %s has no stored prompt to resume', name)
            return None
        previous = record
        can_load = bool(previous.session_name) and not force
        continuation = (message.strip() if message is not None else
                        'Continue the interrupted task from where it stopped. '
                        'Do not repeat steps that are already complete; inspect '
                        'the transcript and continue.')
        resumed = await self.spawn(
            previous.name, prompt,
            agent_type=previous.agent_type,
            fork_turns=previous.fork_turns,
            system=previous.system,
            parent=previous.parent,
            session_name=(previous.session_name if can_load else None),
            load_session=can_load,
            continuation_message=continuation,
        )
        resumed.attempts = previous.attempts + 1
        resumed.created_at = previous.created_at
        resumed.task_id = previous.task_id
        resumed.meta = {**previous.meta, **resumed.meta}
        self._save_state()
        self._publish('agent_event', {
            'agent': resumed.name, 'status': 'resumed',
            'content': f'attempt {resumed.attempts}'})
        return resumed

    async def resume_pending(self, *, parent: str | None = ROOT_AGENT,
                             limit: int = 0) -> list[AgentRecord]:
        """Resume every interrupted record, shallowest first.

        ``parent=None`` resumes the whole tree.  The default only resumes
        direct children, because a nested agent may depend on a parent that
        the application wants to review first.
        """
        candidates = [
            record for record in self._agents.values()
            if record.engine is None
            and record.status in (INTERRUPTED, PENDING_INIT)
            and (parent is None or record.parent == parent)
        ]
        candidates.sort(key=lambda record: (record.depth, record.created_at))
        if limit > 0:
            candidates = candidates[:limit]
        resumed: list[AgentRecord] = []
        for record in candidates:
            result = await self.resume_agent(record.name)
            if result is not None:
                resumed.append(result)
        return resumed

    def schedule_pending(self) -> list[int]:
        """Put interrupted records on the durable TaskScheduler.

        The caller owns the scheduler's lifecycle (``scheduler.start()``).
        Each scheduler task blocks until the resumed child finishes, so a
        crash while the child runs leaves the scheduler row in ``running``;
        TaskScheduler resets it to ``pending`` on the next process start.
        """
        if self._scheduler is None or not hasattr(self._scheduler, 'schedule'):
            return []
        ids: list[int] = []
        candidates = [
            record for record in self._agents.values()
            if record.engine is None
            and record.status in (INTERRUPTED, PENDING_INIT)
        ]
        candidates.sort(key=lambda record: (record.depth, record.created_at))
        for record in candidates:
            task_id = self._scheduler.schedule(
                f'agent:{record.name}', 'agent.resume',
                {'name': record.name}, retry_delay=5.0)
            record.task_id = str(task_id)
            self._save_state()
            ids.append(int(task_id))
        return ids

    def _scheduler_resume(self, payload: dict[str, Any]) -> dict[str, Any]:
        """TaskScheduler executor: resume one agent and wait for it.

        Runs on the scheduler's thread.  The work itself is scheduled onto
        the manager's event loop; blocking here is intentional, so the
        scheduler row stays ``running`` until the child is genuinely done.
        """
        name = str((payload or {}).get('name') or '')
        if not name:
            return {'resumed': False, 'error': 'missing agent name'}
        loop = self._loop
        if loop is None or not loop.is_running():
            return {'resumed': False,
                    'error': 'agent manager loop is not running'}

        async def run() -> dict[str, Any]:
            record = await self.resume_agent(name)
            if record is None:
                return {'resumed': False, 'error': f'no resumable agent: {name}'}
            if record.task is not None:
                try:
                    await record.task
                except asyncio.CancelledError:
                    raise
                except Exception as error:  # noqa: BLE001 - report as result
                    return {'resumed': True, 'agent': name,
                            'status': record.status, 'error': str(error)}
            return {'resumed': True, 'agent': name, 'status': record.status}

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        return future.result(timeout=3_600)

    async def _settle_descendants(self, record: AgentRecord) -> list[str]:
        """Wait for this agent's own descendants, then take what they sent.

        A child that delegates and finishes before its children report used to
        lose those reports for good: the updates landed in an inbox that no
        later turn would ever read, because nothing drives another turn on a
        finished agent.  Waiting here makes "completed" mean *this agent and
        everything it started are done*, and the late reports travel inside
        this agent's own report so its parent still sees them.
        """
        late: list[str] = []
        while True:
            while self._has_active_descendant(record.name):
                await asyncio.sleep(0.02)
            new = list(record.inbox)
            record.inbox.clear()
            late.extend(new)
            if not new and not self._has_active_descendant(record.name):
                return late

    def _has_active_descendant(self, name: str) -> bool:
        """True while any agent below ``name`` in the tree is still running."""
        children: dict[str, list[AgentRecord]] = {}
        for record in self._agents.values():
            children.setdefault(record.parent or '', []).append(record)
        stack = list(children.get(name, []))
        while stack:
            record = stack.pop()
            if record.status in ACTIVE_STATES:
                return True
            stack.extend(children.get(record.name, []))
        return False

    def _deliver_to_parent(self, record: AgentRecord) -> None:
        parent = self._agents.get(record.parent) if record.parent else None
        if parent is None:
            return
        body = record.error or record.final_message
        update = (f'<subagent_update agent="{record.name}" '
                  f'status="{record.status}">\n{body}\n</subagent_update>')
        parent.inbox.append(update)
        if self._durable is not None:
            self._durable.enqueue(parent.name, update)
        self._publish('agent_event', {
            'agent': record.name, 'status': record.status, 'content': body})
        self._publish('agents_refresh', {})
        self._touch(record)
        self._save_state()
        self._maybe_auto_report(record, parent)

    # ── proactive reporting ─────────────────────────────────
    def request_report(self, target: str = ROOT_AGENT, *,
                       reason: str = '') -> bool:
        """Ask an agent to speak to the user about what its sub-agents did.

        This is the explicit entry point an application uses when it wants
        the main model to report without waiting for the next user message.
        ``target`` defaults to the root agent.  The call only enqueues a turn;
        the engine's own turn loop decides when it actually runs.
        """
        record = self._agents.get(_sanitize(target))
        if record is None or record.engine is None:
            return False
        if reason.strip():
            text = reason.strip()
        elif record.name == ROOT_AGENT:
            text = ('Report the latest sub-agent updates to the user. State '
                    'what was done, what failed (if anything), and what '
                    'happens next. Keep it concise.')
        else:
            text = self._format_report_prompt(record)
        return record.engine.submit(text)

    def _format_report_prompt(self, record: AgentRecord) -> str:
        template = self.config.report_prompt or (
            'A sub-agent has finished. Read the <subagent_updates> block in '
            'your context and report the outcome to the user.'
        )
        try:
            text = template.format(agent=record.name, status=record.status)
        except (KeyError, ValueError):
            text = template
        if record.error:
            text += f'\n\nSub-agent error: {record.error}'
        return text

    def _maybe_auto_report(self, record: AgentRecord,
                           parent: AgentRecord) -> None:
        """Trigger one root turn when a direct child finishes.

        The update is already in the root mailbox; this only makes the root
        model *speak first*.  Nested children do not each wake the root: their
        report travels inside their own parent's report, exactly as the
        mailbox contract describes.
        """
        if not self.config.auto_report or self._shutdown:
            return
        if record.parent != ROOT_AGENT:
            return
        if record.status == COMPLETED and not self.config.report_on_success:
            return
        if record.status == ERRORED and not self.config.report_on_error:
            return
        if record.status not in (COMPLETED, ERRORED, INTERRUPTED):
            return
        prompt = self._format_report_prompt(record)
        if parent.engine.submit(prompt):
            self._publish('agent_report_requested', {
                'agent': record.name,
                'status': record.status,
            })

    def _publish(self, kind: str, payload: dict[str, Any]) -> None:
        """Lifecycle announcements: the transcript stream and the UI stream."""
        self._activity.append((kind, payload))
        if self.forward_events:
            self._events.append((kind, payload))

    def _touch(self, record: AgentRecord | None = None) -> None:
        if record is not None:
            record.updated_at = time.monotonic()
        self._activity_version += 1
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        # ``_touch`` runs from worker threads too (the tool backends), and a
        # bare ``create_task`` there is not safe and left "coroutine was never
        # awaited" warnings behind when the loop stopped first.  Handing the
        # wake to the loop itself has neither problem.
        try:
            loop.call_soon_threadsafe(self._wake_waiters)
        except RuntimeError:      # the loop closed between the check and here
            pass

    def _wake_waiters(self) -> None:
        """Release ``wait_for_activity`` waiters; always runs on the loop."""
        self._wake.set()

    # ── collaboration tools ─────────────────────────────────
    def _collab_tools(self) -> list[AnnotatedTool]:
        manager = self

        def spawn_agent(task_name, message, fork_turns=None, agent_type=''):
            spawned = manager._bridge(manager.spawn, name=task_name,
                                      message=message, fork_turns=fork_turns,
                                      agent_type=agent_type)
            # The model gets a compact receipt, not the live record (whose
            # engine field would leak an object repr into the transcript).
            if isinstance(spawned, AgentRecord):
                return {'agent': spawned.name, 'status': spawned.status,
                        'parent': spawned.parent, 'depth': spawned.depth}
            return spawned     # the bridge's 'Error: ...' text

        def send_message(target, message, trigger=False):
            return manager._bridge(manager.send_message, target=target,
                                   message=message, trigger=trigger)

        def wait_agent(timeout_ms=None):
            return manager._bridge(manager.wait_for_activity,
                                   timeout_ms=timeout_ms
                                   if timeout_ms is not None
                                   else manager.config.wait_timeout_ms)

        return [
            AnnotatedTool(
                name='spawn_agent',
                description=('Delegate a task to a fresh sub-agent with its own '
                             'context. fork_turns: none, all or an integer (last N '
                             'user turns). agent_type: a registered agent profile '
                             '(its system, model and tool allowlist), or empty '
                             'for the default type.'),
                parameters={'type': 'object', 'properties': {
                    'task_name': {'type': 'string',
                                  'description': 'lowercase identifier for the agent'},
                    'message': {'type': 'string', 'description': 'The task'},
                    'fork_turns': {'type': 'string',
                                   'description': 'none | all | <integer>'},
                    'agent_type': {'type': 'string',
                                   'description': 'a registered agent type name'},
                }, 'required': ['task_name', 'message']},
                handler=spawn_agent,
            ),
            AnnotatedTool(
                name='send_message',
                description='Deliver a message to another agent mailbox.',
                parameters={'type': 'object', 'properties': {
                    'target': {'type': 'string'},
                    'message': {'type': 'string'},
                    'trigger': {'type': 'boolean',
                                'description': 'also start a new turn'},
                }, 'required': ['target', 'message']},
                handler=send_message,
            ),
            AnnotatedTool(
                name='followup_task',
                description=('Deliver a message and trigger a new turn on the '
                             'target agent.'),
                parameters={'type': 'object', 'properties': {
                    'target': {'type': 'string'},
                    'message': {'type': 'string'},
                }, 'required': ['target', 'message']},
                handler=lambda target, message: send_message(
                    target=target, message=message, trigger=True),
            ),
            AnnotatedTool(
                name='list_agents', read_only=True,
                description='List agents with their status.',
                parameters={'type': 'object', 'properties': {
                    'path_prefix': {'type': 'string'}}, 'required': []},
                handler=lambda path_prefix=None: manager.list_agents(path_prefix),
            ),
            AnnotatedTool(
                name='wait_agent',
                description=('Wait until another agent shows activity or the '
                             'timeout passes.'),
                parameters={'type': 'object', 'properties': {
                    'timeout_ms': {'type': 'integer'}}, 'required': []},
                handler=wait_agent,
            ),
            AnnotatedTool(
                name='interrupt_agent',
                description='Interrupt a running sub-agent.',
                parameters={'type': 'object', 'properties': {
                    'target': {'type': 'string'}}, 'required': ['target']},
                handler=lambda target: manager.interrupt_agent(target),
            ),
            AnnotatedTool(
                name='resume_agent',
                description=('Resume an interrupted sub-agent from its stored '
                             'prompt, optionally with a replacement message.'),
                parameters={'type': 'object', 'properties': {
                    'target': {'type': 'string'},
                    'message': {'type': 'string'},
                    'force': {'type': 'boolean',
                              'description': 're-run a completed agent'}},
                    'required': ['target']},
                handler=lambda target, message=None, force=False: manager._bridge(
                    manager.resume_agent, name=target, message=message,
                    force=force),
            ),
        ]

    # ── tool backends (run on the manager's loop) ───────────
    def send_message(self, target: str, message: str,
                     trigger: bool = False) -> dict[str, Any]:
        record = self._agents.get(_sanitize(target))
        if record is None:
            return {'delivered': False, 'error': f'no such agent: {target}'}
        caller = self._current_name()
        update = f'From {caller}: {message}'
        record.inbox.append(update)
        if self._durable is not None:
            self._durable.enqueue(record.name, update)
        self._touch(record)
        if trigger:
            if record.engine is None:
                return {'delivered': True, 'turn_triggered': False,
                        'error': 'agent is historical and cannot run a turn'}
            record.engine.submit(message)
        return {'delivered': True, 'turn_triggered': bool(trigger)}

    def list_agents(self, path_prefix: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for name, record in list(self._agents.items()):
            if path_prefix and not name.startswith(path_prefix):
                continue
            row: dict[str, Any] = {'name': record.name, 'parent': record.parent,
                                   'status': record.status, 'depth': record.depth,
                                   'attempts': record.attempts}
            if record.prompt:
                row['prompt'] = record.prompt
            if record.status == COMPLETED:
                row['completed'] = record.final_message or None
            elif record.status == ERRORED:
                row['errored'] = record.error
            rows.append(row)
        return rows

    async def wait_for_activity(self, timeout_ms: int | None = None
                                ) -> dict[str, Any]:
        timeout_ms = (self.config.wait_timeout_ms
                      if timeout_ms is None else timeout_ms)
        timeout = max(0, min(int(timeout_ms), 3_600_000)) / 1000
        seen = self._activity_version

        def recent() -> list[str]:
            return [r.name for r in list(self._agents.values())
                    if time.monotonic() - r.updated_at < 5]

        deadline = time.monotonic() + timeout
        # Loop, not a single wait: a set left behind by an earlier touch would
        # otherwise return "activity" without any version change, and the
        # caller acts on that answer.
        while self._activity_version == seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {'timed_out': True, 'updated_agents': []}
            event = self._wake
            try:
                await asyncio.wait_for(event.wait(), timeout=remaining)
            except (asyncio.TimeoutError, TimeoutError):
                return {'timed_out': True, 'updated_agents': []}
            finally:
                # re-arm: the next activity has to wake the next wait.  A
                # waiter that grabbed the old object is already awake.
                if self._wake is event:
                    self._wake = asyncio.Event()
        return {'timed_out': False, 'updated_agents': recent()}

    def interrupt_agent(self, target: str) -> dict[str, Any]:
        record = self._agents.get(_sanitize(target))
        if record is None:
            return {'error': f'no such agent: {target}'}
        if record.engine is None:
            return {'error': 'agent is historical and has no live engine'}
        previous = record.status
        record.engine.interrupt()
        return {'previous_status': previous}

    # ── plumbing ────────────────────────────────────────────
    def _bridge(self, factory: Callable, **kwargs: Any) -> Any:
        """Run a manager method from a tool handler (worker thread).

        Tool handlers execute in asyncio.to_thread workers without a loop;
        the call hops onto the manager's loop and blocks this worker until
        the result is ready, which is exactly the sync-tool contract.

        ``factory`` may be a coroutine function or a plain sync method: both
        run on the manager's loop, because the backends touch asyncio state
        (``Queue.put_nowait`` in ``submit``, ``loop.create_task`` in
        ``_touch``) that is only safe on the owning loop.  Passing a sync
        method straight to ``run_coroutine_threadsafe`` used to raise
        "A coroutine object is required", which is how `send_message` and
        `followup_task` failed for every model call.
        """
        if self._loop is None or self._loop.is_closed():
            return 'Error: the collaboration manager is not attached to a loop'

        async def call() -> Any:
            result = factory(**kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result

        future = asyncio.run_coroutine_threadsafe(call(), self._loop)
        try:
            return future.result(timeout=600)
        except asyncio.TimeoutError:
            future.cancel()
            return 'Error: the operation timed out'

    def _record_for(self, engine: ConversationEngine) -> AgentRecord | None:
        for record in self._agents.values():
            if record.engine is engine:
                return record
        return None

    def _current_name(self) -> str:
        from ..tools.context import current_context
        agent = getattr(current_context(), 'agent', ROOT_AGENT)
        return agent if agent in self._agents else ROOT_AGENT

    def _child_system(self, parent_record: AgentRecord | None,
                      extra: str, model: ModelInfo | None = None) -> str:
        parts = []
        if parent_record is not None and parent_record.engine is not None:
            parts.append(self._parent_system(parent_record, model))
        parts.append(SUBAGENT_SYSTEM)
        if extra:
            parts.append(extra)
        suffix = self.config.system_suffix
        if suffix:
            parts.append(suffix)
        return '\n\n'.join(p for p in parts if p)

    def _parent_system(self, parent_record: AgentRecord,
                       model: ModelInfo | None = None) -> str:
        """The parent prompt a child starts from; ``model`` is the child's."""
        return parent_record.engine.system_prompt()


def _forwarding_sink(engine: ConversationEngine,
                     manager: 'AgentManager') -> Any:
    """A sink for a child engine that mirrors its events into the manager.

    Lifecycle announcements reach the transcript stream (the engine's round
    pump forwards them); the full stream -- deltas, tool output, usage --
    lands in the activity deque a UI drains itself, so a slow transcript
    pump never eats it.
    """
    from .events import EventSink

    def emit(kind: str, payload: dict[str, Any]) -> None:
        event = {'agent': engine.agent_name, **payload}
        manager._activity.append((kind, event))
        if manager.forward_events and kind in ('agent_event', 'agents_refresh'):
            manager._events.append((kind, event))

    return EventSink(emit=emit)

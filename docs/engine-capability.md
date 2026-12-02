# the conversation engine: capability and sdk assessment

Where the stateful conversation engine stands after the capability work, and
what the existing sdk (aicf/harness/sdk.py) can and cannot drive yet.

## what was added, layer by layer

The harness stays scenario-agnostic. Every addition below is a mechanism, not
an application. Application tools remain in the `aicf-ui` repository.

| capability | where it lives | state |
|---|---|---|
| effort dial + per-wire reasoning params | `aicf/infra/orchestrator/base.py` (`resolve_effort`, `effort_stream_params`) | done |
| stream-creation retry with visible retry events | `aicf/infra/orchestrator/base.py` (`retrying_stream`) | done |
| finish events (stop / length / incomplete) on all three wires | `openai.py`, `anthropic.py` | done |
| proxy-aware http clients, SOCKS included | `aicf/infra/net.py`, `http_client` kwargs on both clients | done |
| prompt cache key passthrough (responses wire) | `openai.py` | done |
| token estimation, usage normalization, budget math | `aicf/harness/usage.py` | done |
| image references: `[image: path]` markers, files-api id cache, stores | `aicf/harness/images.py` | done |
| file snapshots, unified diffs, work-tree diff | `aicf/harness/filediff.py` | done |
| per-turn tool context (cwd, interrupt, live sink) | `aicf/harness/tools/context.py` | done |
| registry ownership tracking + snapshot-diff execution | `aicf/harness/tools/registry.py` (`ManagedToolRegistry`) | done |
| persistent shell sessions as a tool | `aicf/harness/tools/shell.py` (`ShellSessions`) | done |
| draft-commit history, stable prefix fingerprints, compaction | `aicf/harness/conversation.py` (`ManagedConversation`) | done |
| deterministic summary fallback when streamed compaction fails | `aicf/harness/conversation.py` (`structured_summary`) | done |
| session persistence: transcript items, atomic JSON, rewind, fork | `aicf/harness/transcript.py` | done |
| stateful engine: turn queue, status machine, 29 event kinds | `aicf/harness/agent/engine.py` (`ConversationEngine`) | done |
| side questions that never touch main history | `engine.py` (`_run_aside`) | done |
| auto compaction mid-turn + manual compaction mode | `engine.py` (`_run_compact`) | done |
| continuation on `length` with a bounded retry of the answer | `engine.py` (`max_continuations`) | done |
| partial commit of interrupted turns (tool results kept, repaired) | `engine.py` (`_commit_partial`) | done |
| 30s session checkpoints + `__last__` resume | `engine.py` + `transcript.py` | done |
| mailboxes, delegation, wait/interrupt for sub-agent teams | `aicf/harness/agent/collab.py` (`AgentManager`) | done |
| stateful engine from the SDK | `sdk.create_engine(...)` → `ConversationEngine` | done |
| one-line team + background delegation | `sdk.create_team(...)`, `Team.spawn/request_report/export_state` | done |
| proactive report when a direct child finishes | `AgentSettings.auto_report`, `AgentManager.request_report` | done |
| durable agent records + mailbox | `AgentManager(durable_store=..., state_path=...)` | done (SQLite/JSON; no implicit replay) |
| restart recovery | `AgentManager.resume_agent` / `resume_pending` / `resume_policy` | done (explicit or auto) |
| durable recovery scheduling | `AgentManager(scheduler=TaskScheduler(...))` / `schedule_pending` | done |

Test coverage lives beside each layer: `tests/test_orchestrator_gaps.py`,
`test_harness_utilities.py`, `test_tools_runtime.py`,
`test_conversation_state.py`, `test_transcript_store.py`,
`test_agent_engine.py`, `test_agent_collab.py`.

## conventions the engine commits to

- Tool failures are model-facing text: the result starts with `Error: ` and
  the model recovers. `ToolResult.success=False` from an exception is
  normalized to the same shape by `ManagedToolRegistry.execute`.
- Tool results are staged as plain `role=tool` text messages (normalized and
  truncated), not as a JSON envelope. Images travel as `[image: path]`
  markers collected into a `<tool_images>` user block.
- Sub-agent outcomes are `<subagent_update agent status>` blocks in the
  parent's mailbox; the parent stages its mailbox as one
  `<subagent_updates>` user message before the next model round.
- The engine is asyncio-native. Control-plane methods are loop-affine; a
  thread-bound UI either drains the EventSink from its own thread (events
  are queue-backed) or wraps the engine in a thin thread bridge.

## sdk reachability

What `create_agent` / `AgentSpec` / `AgentRuntime` can drive today:

- any `IChatClient` (injection point exists and is honored)
- tool registration, toolbox two-phase activation, memory, budget caps
- mcp servers via config, standard harness tools
- a stateless agent: `chat` / `run` / `chat_stream` with a flat `Conversation`

The SDK now exposes both shapes:

| entry point | shape | use it when |
|---|---|---|
| `create_agent(...)` | short-lived `AgentLoop` + flat `Conversation` | one message in, one turn out |
| `AgentRuntime` | stateless one-shot wrapper | scripts and simple embeddings |
| `create_engine(...)` | `ConversationEngine` with turn queue, transcript, sessions, engine events and collab | a long-running interactive session |
| `create_team(...)` | `Team` (root engine + `AgentManager`) | the root model should delegate to background sub-agents |

`create_engine` reuses the same client/tool/mcp/budget assembly as
`create_agent`. It returns an **unstarted** engine by default; call
`await engine.start()` inside the event loop, or pass `auto_start=True` from
inside a running loop. `engine.assembled` is the underlying
`AssembledAgent`, so `await engine.assembled.setup_mcp()` remains available.

`create_team` starts lazily (`async with team:` or `await team.start()`). The
team surface now includes:

```python
team.submit("keep talking to the user")       # non-blocking turn
await team.spawn("researcher", "dig into X")  # background child, returns now
team.list_agents()                            # status snapshot
team.drain_activity()                         # child deltas/tools/usage
await team.wait_agent(timeout_ms=5000)        # wait for any activity
team.request_report("...")                    # ask the root to speak now
team.export_state()                           # JSON-friendly history
```

With `auto_report=True`, a direct child's completion enqueues one root turn
so the main model reports without waiting for the user's next message. The
default remains mailbox-only (the root sees the update at its next turn).

### Durable recovery

`AgentManager(state_path="...")` still writes a light JSON snapshot, but the
recovery source is `DurableAgentStore` (SQLite):

```python
from aicf.harness import AgentManager, DurableAgentStore, create_team
from aicf.infra.tasks import TaskScheduler

store = DurableAgentStore("~/.aicf/agents.db")
scheduler = TaskScheduler("~/.aicf/agents-tasks.db")

team = create_team(
    client=client,
    durable_store=store,
    scheduler=scheduler,
    resume_policy="manual",   # or "auto"
)
```

What is persisted:

- the original prompt, agent type, fork policy and system suffix;
- status / final report / error / attempt count;
- the child session name, so a saved transcript can be reloaded on resume;
- the parent→child tree;
- undelivered mailbox messages (survive a restart and are consumed by the
  root's next turn).

On restart, every row that was `pending_init`/`running` is opened as
`interrupted`; nothing is replayed implicitly. Recovery is explicit:

```python
await manager.resume_agent("scout")          # rebuild from the stored prompt
await manager.resume_pending()               # all direct interrupted children
manager.schedule_pending()                   # hand them to TaskScheduler
```

`resume_policy="auto"` performs the same step during `attach`. If a
`TaskScheduler` is wired, each recovery is a durable scheduler row: the
scheduler row stays `running` until the child actually finishes, and
`TaskScheduler` resets a crashed `running` row to `pending` on the next
process start. Effectful tool calls still go through `ToolGuard` +
`ManagedRuntime`; a resume never silently replays an effectful call whose
outcome is unknown.

### Remaining limits

1. `AgentSpec` still has no declarative fields for `EngineConfig`,
   `EventSink`, `allowed_tools` or an `agent_name`; `create_engine` passes
   them as factory arguments.
2. If the child session was saved before the crash, resume loads that
   transcript and sends a continuation message. If the crash happened before
   the first save (or the session file is gone), recovery falls back to
   re-planning from the stored prompt. Neither path replays a partially
   streamed model round; effectful tools still rely on `ToolGuard` +
   `ManagedRuntime` idempotency.
3. The engine's 29-kind event vocabulary is separate from the loop's
   `StreamEvent`; consumers of `create_agent` still see the smaller stream.

## how an application wires it today

```python
import asyncio

from aicf.harness.agent import ConversationEngine, EngineConfig, ManagedToolRegistry
from aicf.harness.transcript import SessionStore
from aicf.infra.orchestrator.openai import OpenAICompatClient


async def main():
    client = OpenAICompatClient(api_key="...", base_url="...", model="...")
    registry = ManagedToolRegistry()
    engine = ConversationEngine(
        client=client, registry=registry,
        store=SessionStore("sessions"),
        system_provider=lambda: "you are a helpful agent",
        cwd=".", model=my_model_info, config=EngineConfig())
    engine.start()
    engine.submit("inspect the repo and summarize")
    async for kind, payload in poll(engine):     # application's frame loop
        render(kind, payload)
    await engine.shutdown()
```

The tool suite an application installs is its own choice; the engine only
needs a `ManagedToolRegistry`.

# harness/agent/durable.py
# Durable agent state: records, prompts and mailboxes that survive a restart.
#
# This is deliberately a *history and recovery source*, not a second engine:
#   * AgentManager owns live engines and asyncio tasks;
#   * DurableAgentStore owns the rows a new process can read.
#
# The split keeps replay policy explicit.  A row that was `running` when the
# old process died is opened as `interrupted`; an application (or
# AgentManager.resume_agent / resume_pending) decides whether to run it again.
# Effectful tool calls are still governed by ToolGuard + ManagedRuntime, so a
# resume never silently repeats an `effectful` call whose outcome is unknown.

from __future__ import annotations

import json
import threading
import time
from typing import Any, Optional

from aicf.infra.store.sqlite import SqliteStore

ACTIVE_STATUSES = ('pending_init', 'running')

_SCHEMA = """
CREATE TABLE IF NOT EXISTS durable_agents (
    name           TEXT PRIMARY KEY,
    parent         TEXT,
    depth          INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL,
    prompt         TEXT NOT NULL DEFAULT '',
    agent_type     TEXT NOT NULL DEFAULT '',
    fork_turns     TEXT NOT NULL DEFAULT '',
    system         TEXT NOT NULL DEFAULT '',
    final_message  TEXT NOT NULL DEFAULT '',
    error          TEXT NOT NULL DEFAULT '',
    attempts       INTEGER NOT NULL DEFAULT 0,
    task_id        TEXT NOT NULL DEFAULT '',
    session_name   TEXT NOT NULL DEFAULT '',
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL,
    meta           TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_durable_agents_parent
    ON durable_agents (parent, status);

CREATE TABLE IF NOT EXISTS durable_agent_mailbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    agent       TEXT NOT NULL,
    message     TEXT NOT NULL,
    delivered   INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_durable_mailbox_pending
    ON durable_agent_mailbox (agent, delivered, id);
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=repr)


def _loads(value: Any, default: Any) -> Any:
    if value in (None, ''):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class DurableAgentStore:
    """SQLite-backed agent records and mailboxes.

    Thread-safe: SqliteStore serialises writes.  The store can be shared by
    the manager loop and a TaskScheduler worker thread.
    """

    def __init__(self, path: str = ':memory:', *,
                 store: Optional[SqliteStore] = None):
        self._store = store or SqliteStore(path)
        self._lock = threading.RLock()
        conn = self._store.get_connection()
        conn.executescript(_SCHEMA)
        columns = {row['name'] for row in
                   conn.execute('PRAGMA table_info(durable_agents)')}
        if 'session_name' not in columns:
            conn.execute("ALTER TABLE durable_agents "
                         "ADD COLUMN session_name TEXT NOT NULL DEFAULT ''")
        conn.commit()

    @property
    def path(self) -> str:
        return self._store.path

    # ── records ─────────────────────────────────────────────
    def save(self, record: dict[str, Any]) -> None:
        now = float(record.get('updated_at') or time.time())
        rows = self._store.execute(
            """
            INSERT INTO durable_agents
                (name, parent, depth, status, prompt, agent_type, fork_turns,
                 system, final_message, error, attempts, task_id, session_name,
                 created_at, updated_at, meta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                parent=excluded.parent,
                depth=excluded.depth,
                status=excluded.status,
                prompt=excluded.prompt,
                agent_type=excluded.agent_type,
                fork_turns=excluded.fork_turns,
                system=excluded.system,
                final_message=excluded.final_message,
                error=excluded.error,
                attempts=excluded.attempts,
                task_id=excluded.task_id,
                session_name=excluded.session_name,
                created_at=excluded.created_at,
                updated_at=excluded.updated_at,
                meta=excluded.meta
            """,
            (
                str(record.get('name') or ''),
                record.get('parent'),
                int(record.get('depth') or 0),
                str(record.get('status') or 'pending_init'),
                str(record.get('prompt') or record.get('message') or ''),
                str(record.get('agent_type') or ''),
                _dumps(record.get('fork_turns')),
                str(record.get('system') or ''),
                str(record.get('final_message') or ''),
                str(record.get('error') or ''),
                int(record.get('attempts') or 0),
                str(record.get('task_id') or ''),
                str(record.get('session_name') or ''),
                float(record.get('created_at') or now),
                now,
                _dumps(record.get('meta') or {}),
            ),
        )
        _ = rows

    def load(self, name: str) -> Optional[dict[str, Any]]:
        rows = self._store.execute(
            'SELECT * FROM durable_agents WHERE name = ?', (name,))
        return self._row_to_dict(rows[0]) if rows else None

    def list(self, *, parent: Optional[str] = None,
             status: Optional[str] = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if parent is not None:
            clauses.append('parent = ?')
            params.append(parent)
        if status is not None:
            clauses.append('status = ?')
            params.append(status)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        rows = self._store.execute(
            'SELECT * FROM durable_agents' + where +
            ' ORDER BY created_at, name', tuple(params))
        return [self._row_to_dict(row) for row in rows]

    def delete(self, name: str) -> None:
        self._store.execute('DELETE FROM durable_agents WHERE name = ?', (name,))

    def mark_interrupted(self) -> int:
        """Open every active row as interrupted after a process restart."""
        rows = self._store.execute(
            "SELECT name FROM durable_agents "
            "WHERE status IN (?, ?) AND name != 'root'",
            ACTIVE_STATUSES)
        count = 0
        for row in rows:
            name = row['name']
            self._store.execute(
                "UPDATE durable_agents SET status = 'interrupted', "
                "updated_at = ?, final_message = CASE WHEN final_message = '' "
                "THEN ? ELSE final_message END WHERE name = ?",
                (time.time(),
                 '(process restarted before this agent finished; resume it '
                 'explicitly if it is still needed)', name))
            count += 1
        return count

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        return {
            'name': row['name'],
            'parent': row['parent'],
            'depth': int(row['depth']),
            'status': row['status'],
            'prompt': row['prompt'],
            'agent_type': row['agent_type'],
            'fork_turns': _loads(row['fork_turns'], None),
            'system': row['system'],
            'final_message': row['final_message'],
            'error': row['error'],
            'attempts': int(row['attempts']),
            'task_id': row['task_id'],
            'session_name': row['session_name'],
            'created_at': float(row['created_at']),
            'updated_at': float(row['updated_at']),
            'meta': _loads(row['meta'], {}),
        }

    # ── mailbox ─────────────────────────────────────────────
    def enqueue(self, agent: str, message: str) -> None:
        self._store.execute(
            'INSERT INTO durable_agent_mailbox '
            '(agent, message, delivered, created_at) VALUES (?, ?, 0, ?)',
            (agent, message, time.time()))

    def pending(self, agent: str) -> list[str]:
        rows = self._store.execute(
            'SELECT message FROM durable_agent_mailbox '
            'WHERE agent = ? AND delivered = 0 ORDER BY id', (agent,))
        return [str(row['message']) for row in rows]

    def consume(self, agent: str) -> list[str]:
        rows = self._store.execute(
            'SELECT id, message FROM durable_agent_mailbox '
            'WHERE agent = ? AND delivered = 0 ORDER BY id', (agent,))
        if not rows:
            return []
        ids = [row['id'] for row in rows]
        markers = ','.join('?' for _ in ids)
        self._store.execute(
            f'UPDATE durable_agent_mailbox SET delivered = 1 '
            f'WHERE id IN ({markers})', tuple(ids))
        return [str(row['message']) for row in rows]

    def requeue(self, agent: str, messages: list[str]) -> None:
        for message in messages:
            self.enqueue(agent, message)

    def close(self) -> None:
        self._store.close()

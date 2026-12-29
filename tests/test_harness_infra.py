# tests/test_harness_infra.py
# store / auth / memory / tasks / conversation / cache / observability

from __future__ import annotations

import time

from aicf.infra.auth import APIKeyManager, SessionManager, TOTP
from aicf.infra.cache import SemanticCache
from aicf.harness.conversation import Conversation, ConversationManager
from aicf.harness.memory import InMemoryStore, MemoryEntry
from aicf.infra.models.stub import StubEmbeddingClient
from aicf.infra.store import Migration, MigrationRunner, SqliteStore
from aicf.infra.tasks import Task, TaskExecutorRegistry, TaskStatus


# ── store ──

def test_sqlite_store_execute_and_migration():
    store = SqliteStore(":memory:")
    runner = MigrationRunner(store)
    ran = runner.migrate([
        Migration("001_init", lambda c: c.execute(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")),
    ])
    assert ran == ["001_init"]
    store.execute("INSERT INTO items (name) VALUES (?)", ("apple",))
    rows = store.execute("SELECT name FROM items")
    assert rows[0]["name"] == "apple"


def test_migration_idempotent():
    store = SqliteStore(":memory:")
    runner = MigrationRunner(store)
    migs = [Migration("001", lambda c: c.execute("CREATE TABLE t (x)"))]
    assert runner.migrate(migs) == ["001"]
    assert runner.migrate(migs) == []  # 已应用


def test_the_same_migration_twice_in_one_list_is_not_an_error():
    """同一条迁移在列表里出现两次，不该炸。

    记账那一步是 INSERT，主键撞了就报 UNIQUE 约束 —— 而这条迁移本身
    早就在列表里写了两遍，第二次记账撞的是自己。
    """
    store = SqliteStore(":memory:")
    runner = MigrationRunner(store)
    mig = Migration("001", lambda c: c.execute(
        "CREATE TABLE IF NOT EXISTS t (x)"))
    ran = runner.migrate([mig, mig])
    assert ran == ["001"]          # 只算一次
    assert runner.migrate([mig]) == []


def test_concurrent_migrations_do_not_collide(tmp_path):
    """多个进程同时迁移同一个库，不能有人失败。

    「查已应用 → 执行 → 记账」三步之间有窗口：两个进程都认为某条
    迁移还没应用，都去执行（迁移体是幂等的，无害），然后都去记账 ——
    第二个撞 UNIQUE 约束，整个迁移失败，进程起不来。

    记账那一步必须幂等：重复记账是 no-op，且只有真正由本次进程插入的
    行才算「新应用」。

    这里用**两个连接手动交错**来复现竞态，而不是靠多进程碰运气：
    进程启动的抖动（导入 aicf 要几百毫秒）会让它们错开，窗口根本
    撞不上 —— 靠概率的测试要么抓不到 bug，要么自己变成 flaky。
    """
    from aicf.infra.store.base import MigrationRunner

    db = str(tmp_path / 'concurrent.db')
    store = SqliteStore(db)
    other = SqliteStore(db)           # 另一个进程，同一个库

    ran: list[str] = []
    mig = Migration('001_init', lambda c: c.execute(
        'CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY)'))

    runner = MigrationRunner(store)
    # 让「另一个进程」在本次查询已应用之后、记账之前完成迁移。
    original = runner.applied

    def applied_then_other_migrates():
        result = original()
        if not ran:
            # 另一个进程此刻查到的也是空的（它还没开始），
            # 但它会先记下这条迁移 —— 本进程随后记账就会撞车。
            ran.extend(MigrationRunner(other).migrate([mig]))
        return result

    runner.applied = applied_then_other_migrates
    applied = runner.migrate([mig])

    # 本进程没有抢到记账 —— 迁移不算它做的，但也不能因此失败。
    assert applied == []
    assert ran == ['001_init']
    # 表确实建好了
    assert SqliteStore(db).execute(
        "SELECT name FROM sqlite_master WHERE name='items'")


# ── auth ──

def test_api_key_generate_verify_revoke():
    mgr = APIKeyManager()
    key = mgr.generate()
    assert key.startswith("apk_")
    assert mgr.verify(key)
    assert mgr.revoke(key)
    assert not mgr.verify(key)


def test_session_roundtrip_and_expiry():
    sm = SessionManager("secret", ttl_seconds=10)
    token = sm.sign({"uid": "u1"})
    assert sm.verify(token) == {"uid": "u1"}
    assert sm.verify("garbage") is None


def test_session_expired():
    sm = SessionManager("secret", ttl_seconds=-1)
    token = sm.sign({"uid": "u1"})
    assert sm.verify(token) is None


def test_totp_generate_and_verify():
    totp = TOTP()
    secret = totp.generate_secret()
    code = totp.current_code(secret)
    assert totp.verify(code, secret)
    assert not totp.verify("000000", secret)


# ── memory ──

def test_in_memory_store_keyword_and_vector():
    store = InMemoryStore(StubEmbeddingClient())
    store.add_text("我喜欢喝咖啡", role="memo")
    store.add_text("今天天气不错", role="memo")
    hits = store.search("咖啡")
    assert hits and "咖啡" in hits[0].text
    assert store.count() == 2


def test_in_memory_store_no_embedding_fallback():
    store = InMemoryStore()
    store.add_text("hello world")
    assert store.search("hello")[0].text == "hello world"


# ── tasks ──

def test_task_executor_registry_sync():
    reg = TaskExecutorRegistry()
    reg.register_type("echo", lambda **p: p["msg"])
    task = reg.execute(Task(type="echo", params={"msg": "hi"}))
    assert task.ok and task.result == "hi"


def test_task_unknown_type_fails():
    reg = TaskExecutorRegistry()
    task = reg.execute(Task(type="nope"))
    assert task.status == TaskStatus.FAILED


# ── conversation ──

def test_conversation_history_trimming():
    conv = Conversation()
    for i in range(10):
        conv.add_text("user", f"msg{i}")
    hist = conv.history(max_messages=3)
    assert [m.content for m in hist] == ["msg7", "msg8", "msg9"]


def test_conversation_manager():
    mgr = ConversationManager()
    conv = mgr.create()
    assert mgr.get(conv.session_id) is conv
    assert mgr.require(conv.session_id) is conv
    assert mgr.delete(conv.session_id)


# ── cache / observability ──

def test_semantic_cache_exact_and_vector():
    cache = SemanticCache(StubEmbeddingClient(), similarity_threshold=0.5)
    cache.put("把提醒设到3点", "answer-A")
    hit, val = cache.get("把提醒设到3点")
    assert hit and val == "answer-A"
    # 相似查询命中 L2
    hit2, _ = cache.get("把提醒设到 3 点")
    assert hit2


def test_metrics_collector():
    from aicf.infra.observability import MetricsCollector
    mc = MetricsCollector()
    mc.incr("requests")
    with mc.timer_start("llm"):
        pass
    snap = mc.snapshot()
    assert snap["counters"]["requests"] == 1
    assert "llm" in snap["timings"]

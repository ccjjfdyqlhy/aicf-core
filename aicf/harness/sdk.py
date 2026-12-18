# harness/sdk.py
# Agent Harness SDK — 嵌入式高层接口
#
# 提供给外部 Python 项目直接嵌入使用的极简 API，支持：
# 1. create_agent(model=..., api_key=..., system_prompt=..., tools=...) 快速创建 Agent
# 2. Agent / ChatAgent 高层封装对象：
#    - agent.chat("你好") -> str (自动管理多轮历史)
#    - agent.chat_stream("你好") -> AsyncIterator[StreamEvent]
#    - agent.run("单次任务") -> AgentRunResult
# 3. 装饰器定义工具: @tool
# 4. 会话上下文与预算控制集成

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator, Callable, Iterator, List, Optional, Union

from .agent.assembler import AgentAssembler, AgentSpec, AssembledAgent
from .agent.loop import AgentLoop, AgentRunResult, StreamEvent
from .agent.preset import PresetError, resolve_preset
from .conversation import Conversation
from aicf.infra.orchestrator.base import ChatMessage, IChatClient
from aicf.infra.orchestrator.openai import OpenAICompatClient
from aicf.infra.orchestrator.lmstudio import LMStudioChat
from aicf.infra.orchestrator.dynamic_router import DynamicRouter
from aicf.infra.orchestrator.failover import FailoverChat
from aicf.infra.orchestrator.router import ModelOrchestrator
from .tools.base import Tool, ToolRegistry
from .tools.function_tool import tool, tool_from_function
from .tools.standard import ToolDeps, install_standard_tools


def _make_chat_client(model: str, api_key: Optional[str],
                      base_url: Optional[str], client: Optional[IChatClient],
                      options: dict) -> IChatClient:
    """Build the default OpenAI-compatible client unless one was injected."""
    if client is not None:
        return client
    return OpenAICompatClient(
        model=model,
        api_key=api_key or "",
        base_url=base_url or "",
        **options,
    )


def _deps_to_mapping(deps: Any) -> Optional[dict]:
    """把 deps（ToolDeps 实例或 dict）转成 AgentSpec.tool_deps 能吃的 dict。

    AgentSpec.tool_deps 是「ToolDeps 的构造 kwargs」，
    所以这里只把 extra 原样带过去，其余字段由框架自己填。
    """
    if deps is None:
        return None
    if isinstance(deps, dict):
        return dict(deps)
    extra = getattr(deps, "extra", None)
    if isinstance(extra, dict) and extra:
        return {"extra": dict(extra)}
    return None


class Agent:
    """SDK 嵌入式 Agent 客户端封装。

    支持单次执行、流式输出与带历史的多轮对话。
    """

    def __init__(
        self,
        client: IChatClient,
        *,
        system_prompt: Optional[str] = None,
        tools: Optional[Union[List[Union[Tool, Callable]], str, dict]] = None,
        max_steps: Optional[int] = None,
        preset: Any = None,
        workspace: Optional[str] = None,
        router_config: Optional[dict] = None,
        budget_config: Optional[dict] = None,
        enable_toolbox: bool = False,
        enable_memory: bool = False,
        memory_k: int = 5,
        mcp: Optional[Union[list, dict, str]] = None,
        deps: Optional[Any] = None,
        security_audit: Optional[bool] = None,
        runtime: Optional[Any] = None,
        embedding_client: Optional[Any] = None,
        memory_mode: str = "off",
        memory_budget: int = 12000,
        memory_budgets: Optional[dict] = None,
        profile_authorized: Optional[Any] = None,
        agent_identity: Optional[Any] = None,
        decision_gate: Optional[Any] = None,
    ):
        # The preset supplies what the caller left out: None means "whatever
        # the preset says", an explicit value wins over the preset.
        preset = resolve_preset(preset)
        if system_prompt is None:
            system_prompt = preset.system_prompt
        if tools is None:
            if preset.requires_engine():
                raise PresetError(
                    f'preset {preset.name!r} uses the session tools, which '
                    'need an engine: build it with create_engine()')
            tools = preset.agent_tools()
        if max_steps is None:
            max_steps = preset.max_steps
        self.preset = preset
        self.client = client
        self.system_prompt_text = system_prompt
        self.conversation = Conversation()
        self.memory_k = memory_k

        # 构建 ToolRegistry
        self.tool_registry = ToolRegistry()
        tool_spec: Any = None

        if isinstance(tools, str) or isinstance(tools, dict):
            tool_spec = tools
        elif isinstance(tools, list):
            # "standard" asks for the whole set, "standard:<ns>" for one
            # namespace.  The assembler already understands both; a list
            # that named a namespace used to be dropped here without a word.
            standard_all = False
            standard_include: list[str] = []
            for item in tools:
                if isinstance(item, Tool):
                    self.tool_registry.register(item)
                elif callable(item):
                    self.tool_registry.register(tool_from_function(item))
                elif isinstance(item, str) and item == "standard":
                    standard_all = True
                elif isinstance(item, str) and item.startswith("standard:"):
                    namespace = item.split(":", 1)[1].strip()
                    if namespace:
                        standard_include.append(namespace)
            if standard_all:
                tool_spec = "standard"
            elif standard_include:
                tool_spec = {"standard": {"include": standard_include}}

        # 外部 MCP 工具源：str = YAML 路径 / list = 服务器列表 / dict = 完整配置
        mcp_spec: Optional[dict] = None
        if isinstance(mcp, str):
            mcp_spec = {"config": mcp}
        elif isinstance(mcp, list):
            mcp_spec = {"servers": mcp}
        elif isinstance(mcp, dict):
            mcp_spec = mcp

        toolbox_spec = {"enabled": True} if enable_toolbox else None

        self.spec = AgentSpec(
            name="embedded-agent",
            system_prompt=system_prompt,
            max_steps=max_steps,
            workspace=workspace,
            router=router_config,
            tools=tool_spec,
            toolbox=toolbox_spec,
            budget=budget_config,
            tool_deps=_deps_to_mapping(deps),
            memory=enable_memory,
            mcp=mcp_spec,
            # 安全开关显式传递（None = 走 AgentSpec 默认 True）。
            # security_audit=False 时记忆退回普通实现 —— 这必须是显式选择。
            security_audit=True if security_audit is None else bool(security_audit),
            runtime=runtime,
            embedding_client=embedding_client,
            memory_mode=memory_mode,
            memory_budget=memory_budget,
            memory_budgets=memory_budgets,
            profile_authorized=profile_authorized,
            agent_identity=agent_identity,
            decision_gate=decision_gate,
        )

        assembler = AgentAssembler(self.client, embedding_client=embedding_client)
        self._assembled: AssembledAgent = assembler.assemble(self.spec)
        # layered recall (W3): route hits through the L0-L3 budget view when
        # asked; off keeps the flat block so the default path does not move
        self.memory_budget = memory_budget
        self._memory_view = None
        if memory_mode == "layered" and enable_memory:
            from .memory.layers import LayeredMemoryView
            self._memory_view = LayeredMemoryView(
                budgets=memory_budgets, profile_authorized=profile_authorized)
        # MCP 惰性预热标志：首个异步入口（chat_async/run_async/chat_stream）触发
        self._mcp_ready = False

        # 如果手动注册了自定义工具函数，合并到 assembled.loop.tools 中。
        #
        # 修复说明（DX-2026-11-18）：原来写的是 `if self._assembled.loop.tools:`。
        # ToolRegistry 定义了 __len__，**空注册表是 falsy** → 当 agent 没有
        # standard 工具时（最常见的情况），整个合并被跳过 → 用户传进来的工具
        # 从未注册进 loop，模型收到的工具 schema 是空的，工具调用永远不发生，
        # 而且**没有任何报错**。改成显式的 `is not None` 判断。
        for t in self.tool_registry.tools():
            if self._assembled.loop.tools is not None:
                self._assembled.loop.tools.register(t, replace=True)

    async def _ensure_mcp_ready(self) -> None:
        """首次运行前连接 MCP 服务器并注册工具（幂等，未配置时为 no-op）。

        并发安全由 MCPManager 内部的 per-server 锁保证；这里只做一次性标志，
        重复调用只会重复 load_tools（replace=True 覆盖注册，无累积）。
        """
        if self._mcp_ready or self._assembled.mcp is None:
            return
        errors = await self._assembled.setup_mcp()
        if errors:
            # 单服务器失败不阻断 Agent（对应服务器工具不可用），只暴露状态
            logging.getLogger("aicf.harness.sdk").warning("MCP 预热部分失败: %s", errors)
        self._mcp_ready = True

    def _ensure_mcp_ready_sync(self) -> None:
        """同步入口（chat/run）的 MCP 预热。

        修复说明：此前只有异步入口（chat_async/chat_stream/run_async）会触发
        预热，同步 chat()/run() 配置了 MCP 也永远不注册远端工具——模型根本
        看不到它们。chat()/run() 本身经 loop.run() 内部 asyncio.run 执行，
        说明调用时本线程没有运行中的事件循环，这里 asyncio.run 预热是安全的。
        """
        if self._mcp_ready or self._assembled.mcp is None:
            return
        asyncio.run(self._ensure_mcp_ready())

    async def aclose(self) -> None:
        """显式关停（关闭 MCP 连接等）。长驻服务在 shutdown 时调用。"""
        await self._assembled.aclose()

    @property
    def tools(self) -> ToolRegistry:
        """访问当前 Agent 注册的工具表。"""
        return self._assembled.loop.tools or self.tool_registry

    def add_tool(self, tool_or_fn: Union[Tool, Callable]) -> "Agent":
        """动态添加工具。"""
        t = tool_or_fn if isinstance(tool_or_fn, Tool) else tool_from_function(tool_or_fn)
        if self._assembled.loop.tools:
            self._assembled.loop.tools.register(t, replace=True)
        else:
            self.tool_registry.register(t, replace=True)
        return self

    def reset(self) -> None:
        """重置当前对话历史。"""
        self.conversation.clear()

    # ── 对话接口（带多轮会话记忆） ──

    def _memory_store(self):
        """The memory store the assembler created, or None.

        The store lives in the runtime because that is where the port is
        resolved from. None means the agent runs without memory.
        """
        try:
            return self._assembled.runtime.get("memory")
        except Exception:  # noqa: BLE001
            return None

    def _recall(self, message: str) -> list:
        """Build the memory block for this turn.

        Empty when the agent has no memory or nothing matches. The block
        goes in front of the conversation so the model reads it before the
        current request.
        """
        store = self._memory_store()
        if store is None:
            return []
        try:
            hits = store.search(message, k=self.memory_k)
        except Exception as error:  # noqa: BLE001
            logging.getLogger("aicf.harness.sdk").warning(
                f'memory recall failed: {error}')
            return []
        if not hits:
            return []
        if self._memory_view is not None:
            # layered mode: cut by the L0-L3 budget view, tag each line with
            # its layer so the model can tell working memory from identity
            pairs = self._memory_view.assemble(hits, self.memory_budget)
            if not pairs:
                return []
            lines = '\n'.join(f'- [{layer}] {text}' for layer, text in pairs)
        else:
            lines = '\n'.join(f'- {hit.text}' for hit in hits)
        return [ChatMessage.system(f'Relevant memory:\n{lines}')]

    def _remember(self, message: str, reply: str) -> None:
        """Store the turn so the next one can recall it."""
        store = self._memory_store()
        if store is None:
            return
        try:
            store.add_text(message, role='user')
            store.add_text(reply, role='assistant')
        except Exception as error:  # noqa: BLE001
            logging.getLogger("aicf.harness.sdk").warning(
                f'memory write failed: {error}')

    def chat(self, message: str) -> str:
        """同步多轮对话：追加用户输入，运行 Agent 循环，追加助手回复，返回结果文本。"""
        self._ensure_mcp_ready_sync()
        self.conversation.add(ChatMessage.user(message))
        msgs = self._recall(message) + list(self.conversation.messages)
        result: AgentRunResult = self._assembled.loop.run(msgs, system_prompt=self.system_prompt_text)
        self.conversation.add(ChatMessage.assistant(result.reply))
        self._remember(message, result.reply)
        return result.reply

    async def chat_async(self, message: str) -> str:
        """异步多轮对话。"""
        await self._ensure_mcp_ready()
        self.conversation.add(ChatMessage.user(message))
        msgs = self._recall(message) + list(self.conversation.messages)
        result: AgentRunResult = await self._assembled.loop.run_async(msgs, system_prompt=self.system_prompt_text)
        self.conversation.add(ChatMessage.assistant(result.reply))
        self._remember(message, result.reply)
        return result.reply

    async def chat_stream(self, message: str) -> AsyncGenerator[StreamEvent, None]:
        """异步流式多轮对话：yield 实时事件（round_start, delta, tool_call, tool_result, reply, done）。"""
        await self._ensure_mcp_ready()
        self.conversation.add(ChatMessage.user(message))
        msgs = self._recall(message) + list(self.conversation.messages)
        final_reply = ""
        async for event in self._assembled.loop.run_stream(msgs, system_prompt=self.system_prompt_text):
            if event.kind == "done":
                final_reply = event.reply
            yield event
        if final_reply:
            self.conversation.add(ChatMessage.assistant(final_reply))
            self._remember(message, final_reply)

    # ── 单次任务执行（无状态） ──

    def run(self, message: str) -> AgentRunResult:
        """单次执行模式（不计入多轮历史）。"""
        self._ensure_mcp_ready_sync()
        msgs = [ChatMessage.user(message)]
        return self._assembled.loop.run(msgs, system_prompt=self.system_prompt_text)

    async def run_async(self, message: str) -> AgentRunResult:
        """异步单次执行模式（不计入多轮历史）。"""
        await self._ensure_mcp_ready()
        msgs = [ChatMessage.user(message)]
        return await self._assembled.loop.run_async(msgs, system_prompt=self.system_prompt_text)


#: create_agent 认识的「Agent 侧」选项。**其余**关键字参数会被转交给模型客户端
#: （temperature / timeout / max_tokens / max_retries …），因此签名不需要列全。
_AGENT_OPTIONS = (
    "max_steps", "workspace", "router_config", "budget_config",
    "enable_toolbox", "enable_memory", "memory_k", "mcp", "deps",
    "security_audit", "runtime", "embedding_client",
    "memory_mode", "memory_budget", "memory_budgets", "profile_authorized",
    "agent_identity", "decision_gate",
)


def create_agent(
    model: str = "gpt-4o-mini",
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    client: Optional[IChatClient] = None,
    system_prompt: Optional[str] = None,
    tools: Optional[Union[List[Union[Tool, Callable]], str, dict]] = None,
    preset: Any = None,
    **options: Any,
) -> Agent:
    """SDK 快速工厂函数：一行代码创建嵌入式 Agent。

    **常用的只有前 7 个参数**；其余全部写进 ``options``：

    ==================  ==========================================
    选项                 含义
    ==================  ==========================================
    max_steps           单次任务工具调用最大循环步数（默认 8）
    workspace           工作目录（标准文件工具用）
    budget_cap          预算花费上限（美元）
    token_cap           Token 数量上限
    enable_toolbox      两阶段工具动态激活
    enable_memory       向量记忆检索
    mcp_servers         外部 MCP 服务器列表
    mcp_config          mcp_servers.yaml 路径
    deps                工具依赖（ToolDeps 或 {"extra": {...}}）
    ==================  ==========================================

    **不属于上表的关键字参数会转交给模型客户端**
    （temperature / timeout / max_tokens / max_retries …），
    所以不必为了调模型参数去改这个函数的签名。

    示例:
        from aicf.harness import create_agent, tool

        @tool
        def add(a: int, b: int) -> int:
            '''把两个数相加'''
            return a + b

        agent = create_agent(model="deepseek-chat", api_key="sk-...", tools=[add])
        print(agent.chat("计算 123 + 456"))
    """
    options = dict(options)

    max_steps = options.pop("max_steps", None)
    workspace = options.pop("workspace", None)
    router_config = options.pop("router_config", None)
    budget_config = options.pop("budget_config", None)
    enable_toolbox = options.pop("enable_toolbox", False)
    enable_memory = options.pop("enable_memory", False)
    memory_k = options.pop("memory_k", 5)
    mcp = options.pop("mcp", None)
    security_audit = options.pop("security_audit", None)
    runtime = options.pop("runtime", None)
    embedding_client = options.pop("embedding_client", None)
    memory_mode = options.pop("memory_mode", "off")
    memory_budget = options.pop("memory_budget", 12000)
    memory_budgets = options.pop("memory_budgets", None)
    profile_authorized = options.pop("profile_authorized", None)
    agent_identity = options.pop("agent_identity", None)
    decision_gate = options.pop("decision_gate", None)
    deps = options.pop("deps", None)

    budget_cap = options.pop("budget_cap", None)
    token_cap = options.pop("token_cap", None)
    if budget_cap is not None or token_cap is not None:
        budget_config = {
            "cost_cap": budget_cap,
            "token_cap": token_cap,
        }

    mcp_servers = options.pop("mcp_servers", None)
    mcp_config = options.pop("mcp_config", None)
    if mcp_servers is not None or mcp_config is not None:
        mcp = {"servers": mcp_servers or [], "config": mcp_config}

    client = _make_chat_client(model, api_key, base_url, client, options)

    return Agent(
        client=client,
        system_prompt=system_prompt,
        tools=tools,
        max_steps=max_steps,
        preset=preset,
        workspace=workspace,
        router_config=router_config,
        budget_config=budget_config,
        enable_toolbox=enable_toolbox,
        enable_memory=enable_memory,
        memory_k=memory_k,
        mcp=mcp,
        deps=deps,
        security_audit=security_audit,
        runtime=runtime,
        embedding_client=embedding_client,
        memory_mode=memory_mode,
        memory_budget=memory_budget,
        memory_budgets=memory_budgets,
        profile_authorized=profile_authorized,
        agent_identity=agent_identity,
        decision_gate=decision_gate,
    )


def create_engine(
    model: str = "gpt-4o-mini",
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    client: Optional[IChatClient] = None,
    system_prompt: Optional[str] = None,
    tools: Optional[Union[List[Union[Tool, Callable]], str, dict]] = None,
    engine_config: Any = None,
    model_info: Any = None,
    session_store: Any = None,
    cwd: str = "",
    auto_start: bool = False,
    preset: Any = None,
    **options: Any,
) -> Any:
    """Create a stateful :class:`ConversationEngine` with the same SDK wiring.

    ``create_agent`` is the short-lived path: one message in, one turn out.
    ``create_engine`` keeps the turn queue, transcript, session persistence,
    event sink, aside/compaction and the collaboration suite alive, so an
    application can drive a long-running session with ``engine.submit()``.

    ``preset`` names the agent to build: a built-in preset (``default``,
    ``bash``), a path to a YAML/JSON preset file, a mapping or an
    ``AgentPreset``.  It supplies the system prompt, the tool set and the
    context strategy; ``system_prompt``, ``tools`` and ``engine_config``
    given here win over the preset.  Without a preset the built-in
    ``default`` preset applies, which is the agent this factory always built.

    The returned engine is **not started** unless ``auto_start=True``; call
    ``await engine.start()`` inside your event loop, or use the async context
    helpers on ``Team``.  ``engine.assembled`` exposes the underlying
    :class:`AssembledAgent` (useful for ``await engine.assembled.setup_mcp()``).
    """
    from .agent.engine import ConversationEngine
    from .agent.engine_config import EngineConfig, ModelInfo

    preset = resolve_preset(preset)
    tools_from_preset = tools is None
    if system_prompt is None:
        system_prompt = preset.system_prompt
    if tools_from_preset:
        tools = preset.agent_tools()
    if engine_config is None:
        engine_config = preset.engine_config()
    workspace = cwd or options.get("workspace") or "."
    # The engine runs every tool with this directory as its cwd; the
    # standard tools resolve relative paths against their own workspace, so
    # both have to be the same directory.
    options.setdefault("workspace", workspace)
    agent = create_agent(
        model=model, api_key=api_key, base_url=base_url, client=client,
        system_prompt=system_prompt, tools=tools, preset=preset, **options,
    )
    assembled = agent._assembled
    if model_info is None:
        model_info = ModelInfo(
            id=str(getattr(assembled.loop.client, "model", model) or model),
            provider=str(getattr(assembled.loop.client, "provider", "") or ""),
            endpoint=str(getattr(assembled.loop.client, "base_url", "") or ""),
            wire=str(getattr(assembled.loop.client, "wire", "") or ""),
        )
    if engine_config is None:
        engine_config = EngineConfig()

    engine = ConversationEngine(
        client=assembled.loop.client,
        registry=assembled.loop.tools,
        store=session_store,
        system_provider=lambda: (assembled.system_prompt()
                                 or agent.system_prompt_text),
        cwd=workspace,
        model=model_info,
        config=engine_config,
    )
    # Tools that manage this engine's own context can only be built once the
    # engine exists; the prefix is rebuilt so the model sees them.
    # A caller who passed tools gets exactly those, engine-bound ones included.
    engine_tools = preset.engine_tools(engine) if tools_from_preset else []
    for tool in engine_tools:
        assembled.loop.tools.register(tool, replace=True, source='preset')
    if engine_tools:
        engine.refresh_tools()
    # Keep the assembled object reachable for MCP setup, budget/meter access
    # and application introspection.  These are attributes on the engine,
    # not global state.
    engine.assembled = assembled
    engine.sdk_agent = agent
    engine.preset = preset
    if auto_start:
        try:
            engine.start()
        except RuntimeError as error:
            raise RuntimeError(
                "create_engine(auto_start=True) must be called inside a "
                "running event loop; use auto_start=False and await "
                "engine.start() instead."
            ) from error
    return engine


def create_team(
    model: str = "gpt-4o-mini",
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    client: Optional[IChatClient] = None,
    tools: Any = (),
    worker_tools: Any = (),
    workers: Optional[dict] = None,
    system_prompt: str = "",
    max_concurrent: int = 2,
    max_depth: int = 3,
    auto_report: bool = False,
    report_prompt: str = "",
    registry: Any = None,
    store: Any = None,
    cwd: str = "",
    model_info: Any = None,
    state_path: Optional[str] = None,
    durable_store: Any = None,
    scheduler: Any = None,
    resume_policy: str = 'manual',
    **options: Any,
) -> Any:
    """Create a :class:`Team` (root agent + worker types) in one call.

    ``Team`` starts lazily: use ``async with team:`` or ``await team.start()``.
    ``auto_report=True`` makes a direct child's completion enqueue one root
    turn that reports the result to the user; the default keeps the old
    mailbox-only behavior.
    """
    from .agent.team import Team

    client = _make_chat_client(model, api_key, base_url, client, options)
    return Team(
        client,
        tools=tools,
        worker_tools=worker_tools,
        workers=workers,
        system_prompt=system_prompt,
        max_concurrent=max_concurrent,
        max_depth=max_depth,
        auto_report=auto_report,
        report_prompt=report_prompt,
        registry=registry,
        store=store,
        cwd=cwd,
        model=model_info,
        state_path=state_path,
        durable_store=durable_store,
        scheduler=scheduler,
        resume_policy=resume_policy,
    )

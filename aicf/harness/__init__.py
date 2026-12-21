# harness/__init__.py
# AICF（Agent Infrastructure Cybernetics Framework）—— Agent 核心层
#
# Scenario-agnostic agent core. harness only handles messages in and
# events/stream out. Product semantics such as voice, personality or reminders
# belong to the application layer.
#
# 分层: AICF 的基础设施与运行时管理位于 infra/，Agent 核心位于 harness/。
# 本包保留的 Agent 核心模块:
#   tools            工具抽象 + 注册表
#   pipeline         通用管线 (Plugin / Pipeline / EventBus / OutputRenderer)
#   agent            Agent 循环 (AgentLoop / ToolCallAdapter)
#   agent_runtime    Agent 运行时
#   personality      人格与角色卡
#   memory           记忆抽象 (IMemoryStore / VectorIndex)
#   prompts          模块化提示词引擎
#   skills           技能加载
#   codegraph        代码图谱与文件监听
#   conversation     会话管理
#   groupchat        群聊
#   todo             Todo 计划/条目状态 + 变更事件（文件可持久化）
#   context_assembly 分段上下文装配
#   context_gatherer @ 指令上下文采集
#   sdk              嵌入式 SDK (Agent / create_agent / tool)
#
# 已迁至 infra/ 的基础设施模块（其中一部分在本模块再导出，见下方 import）:
#   runtime         Runtime DI 容器 + 生命周期
#   settings        命名空间化配置
#   subapps         AppBundle 抽象基类 + 装配器
#   orchestrator    模型编排与路由调度 (ModelOrchestrator / IChatClient / 适配器)
#   models          模型层（兼容别名）
#   resources       异构资源池 (ASR / TTS)
#   tasks           任务抽象 (Task / TaskExecutorRegistry)
#   store           持久化 (IStore / Migration / SqliteStore)
#   auth            认证 (Identity / APIKey / TOTP / Session)
#   gateway         Web 网关 (IGateway / FlaskGateway)
#   cache           语义缓存
#   observability   可观测性
#   policy          策略对象（路由 / 计量 / 预测 / 保活）

from aicf.infra.runtime import Runtime
from aicf.infra.settings import Settings
from aicf.infra.subapps import AppBundle, AppBundleRegistry
from .tools import Tool, ToolResult, ToolRegistry, ToolboxManager, RegistryIndexSource
from .agent_runtime import AgentRuntime
from aicf.infra import orchestrator
from aicf.infra import models
from . import pipeline
from . import agent
from . import memory
from aicf.infra import tasks
from aicf.infra import store
from aicf.infra import auth
from aicf.infra import gateway
from . import codegraph
from . import personality
from .personality import PersonalitySystemV3, CharacterCard, random_indicator_vector
from .conversation import Conversation, ConversationManager
from aicf.infra.cache import SemanticCache
from .prompts import PromptEngine, PromptFragment
from aicf.infra import policy
from .tools.standard import ToolDeps, install_standard_tools
from .context_gatherer import ContextGatherer, ParseResult
from .context_assembly import (
    ContextBudget,
    ContextSegment,
    SegmentedContextAssembler,
    SEG_MEMO,
    SEG_SUMMARY,
    SEG_VERBATIM,
    SEG_TAIL,
)
from .todo import TodoItem, TodoPlan, TodoStore, default_todo_path
from .sdk import Agent, create_agent, create_engine, create_team, tool
from .agent import (
    AgentManager,
    AgentPreset,
    AgentRecord,
    AgentTypeSpec,
    AgentSettings,
    ConversationEngine,
    DurableAgentStore,
    EngineConfig,
    EngineSnapshot,
    EventSink,
    EVENT_KINDS,
    ModelInfo,
    PresetError,
    resolve_preset,
)
from .agent.swarm import Blackboard, SwarmMember, SwarmRunResult, SwarmRuntime
from .agent.modes import AgentMode, ModeState
from .agent.team import Team

__version__ = "1.1.0"

__all__ = [
    "Runtime",
    "Settings",
    "AppBundle",
    "AppBundleRegistry",
    "Tool",
    "ToolResult",
    "ToolRegistry",
    "TodoItem",
    "TodoPlan",
    "TodoStore",
    "default_todo_path",
    "AgentRuntime",
    "Conversation",
    "ConversationManager",
    "SemanticCache",
    "ContextBudget",
    "ContextSegment",
    "SegmentedContextAssembler",
    "PromptEngine",
    "PromptFragment",
    "ToolDeps",
    "install_standard_tools",
    "ContextGatherer",
    "ParseResult",
    "Agent",
    "create_agent",
    "create_engine",
    "create_team",
    "tool",
    "Team",
    "AgentManager",
    "AgentRecord",
    "AgentTypeSpec",
    "AgentSettings",
    "ConversationEngine",
    "DurableAgentStore",
    "EngineConfig",
    "AgentPreset",
    "PresetError",
    "resolve_preset",
    "EngineSnapshot",
    "EventSink",
    "EVENT_KINDS",
    "ModelInfo",
    "Blackboard",
    "SwarmMember",
    "SwarmRunResult",
    "SwarmRuntime",
    "AgentMode",
    "ModeState",
    "policy",
    "orchestrator",
    "models",
    "pipeline",
    "agent",
    "memory",
    "tasks",
    "store",
    "auth",
    "gateway",
    "codegraph",
    "personality",
    "PersonalitySystemV3",
    "CharacterCard",
    "__version__",
]

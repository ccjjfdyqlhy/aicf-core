# harness/agent/__init__.py
# Agent 执行层 — 模型调用 + 工具执行的循环。

from .loop import AgentLoop, AgentRunResult, ToolExecution, RoundResult, StreamEvent
from .adapters import ToolCallAdapter, NativeToolCallAdapter, TaggedToolCallAdapter
from .context import (
    ThreeZoneContext,
    SpeculativePrefetch,
    PrefetchPlaceholders,
)
from .swarm import Blackboard, SwarmMember, SwarmRuntime, SwarmRunResult
from .assembler import AgentAssembler, AssembledAgent, AgentSpec
from .subagent import SubAgentRunner, SubTask, SubAgentRunResult
from .modes import AgentMode, ModeState
from .events import EVENT_KINDS, EventSink, LEVELS, STATUSES
from .engine_config import (
    AgentSettings, ContextSettings, EngineConfig, HoldSettings, ModelInfo,
    ReasoningSettings, ThinkingSettings,
)
from .engine import ConversationEngine, EngineSnapshot
from .preset import AgentPreset, PresetError, resolve_preset
from .collab import AgentManager, AgentRecord, AgentTypeSpec
from .durable import DurableAgentStore

__all__ = [
    "AgentLoop",
    "AgentRunResult",
    "ToolExecution",
    "RoundResult",
    "StreamEvent",
    "AgentAssembler",
    "AssembledAgent",
    "AgentSpec",
    "SubAgentRunner",
    "SubTask",
    "SubAgentRunResult",
    "AgentMode",
    "ModeState",
    "ToolCallAdapter",
    "NativeToolCallAdapter",
    "TaggedToolCallAdapter",
    "ThreeZoneContext",
    "SpeculativePrefetch",
    "PrefetchPlaceholders",
    "Blackboard",
    "SwarmMember",
    "SwarmRuntime",
    "SwarmRunResult",
    "ConversationEngine",
    "EngineSnapshot",
    "AgentPreset",
    "PresetError",
    "resolve_preset",
    "AgentManager",
    "AgentRecord",
    "DurableAgentStore",
    "EngineConfig",
    "HoldSettings",
    "ModelInfo",
    "AgentTypeSpec",
    "EventSink",
    "EVENT_KINDS",
    "STATUSES",
    "LEVELS",
]

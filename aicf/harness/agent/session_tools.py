# harness/agent/session_tools.py
# Tools that let an agent manage its own context.
#
# The engine compacts on its own while a preset leaves auto compaction on.
# A preset can hand that job to the agent instead: these tools show it what
# its context holds and let it replace chosen segments with a summary it
# writes itself.  They only touch the conversation of the engine they are
# bound to, and another agent that shares the registry is refused.
#
# The tool names carry no dot.  The wire encodes a dotted name away
# (session.compact -> session__compact), and the engine looks a call up by
# the name the provider sent, so a dotted tool would be visible to the model
# and still not callable.

from __future__ import annotations

from typing import Any

from ..tools.base import Tool, ToolResult
from ..tools.context import current_context
from ..tools.spec import ToolSpec

GROUP = 'session'


def session_tools(engine: Any) -> list[Tool]:
    """Build the session tools bound to one engine."""
    return [_status_tool(engine), _history_tool(engine), _compact_tool(engine)]


def _tool(name: str, description: str, parameters: dict, handler: Any) -> Tool:
    # Managing the context changes nothing outside the conversation: no
    # files, no network, no external system.  Declaring the tools pure keeps
    # them out of the approval queue, which is where a tool that changes the
    # world belongs.
    return Tool(name=name, description=description, parameters=parameters,
                handler=handler,
                spec=ToolSpec(name=name, effect='pure', sandbox='none',
                              summary=description, group=GROUP,
                              params_schema=parameters))


def _foreign_agent(engine: Any) -> ToolResult | None:
    """Refuse a call made by another agent that shares the tool registry."""
    agent = getattr(current_context(), 'agent', 'root')
    owner = getattr(engine, 'agent_name', 'root')
    if agent == owner:
        return None
    return ToolResult.fail(
        f'this tool manages the context of agent {owner!r}; '
        f'agent {agent!r} has its own.')


def _status_tool(engine: Any) -> Tool:
    def handler() -> ToolResult:
        refused = _foreign_agent(engine)
        if refused is not None:
            return refused
        return ToolResult.ok(engine.context_status())

    return _tool(
        'session_status',
        'Report the context of this session: tokens used and usable, '
        'segments, messages, and whether the engine compacts by itself.',
        {'type': 'object', 'properties': {}},
        handler)


def _history_tool(engine: Any) -> Tool:
    def handler() -> ToolResult:
        refused = _foreign_agent(engine)
        if refused is not None:
            return refused
        segments = engine.context_segments()
        if not segments:
            return ToolResult.ok('(the context is empty)')
        lines = []
        for segment in segments:
            tools = ', '.join(segment['tools']) or '-'
            lines.append(
                f"{segment['index']}. [{segment['where']}] "
                f"{segment['tokens']} tokens, {segment['messages']} messages, "
                f"tools: {tools}\n   {segment['preview']}")
        return ToolResult.ok('\n'.join(lines))

    return _tool(
        'session_history',
        'List the segments of your context, oldest first, with their size, '
        'the tools they used and a preview. Segment numbers are the ones '
        'session_compact takes.',
        {'type': 'object', 'properties': {}},
        handler)


def _compact_tool(engine: Any) -> Tool:
    def handler(first: int, last: int, summary: str) -> ToolResult:
        refused = _foreign_agent(engine)
        if refused is not None:
            return refused
        try:
            result = engine.compact_segments(int(first), int(last),
                                             str(summary))
        except (TypeError, ValueError) as error:
            return ToolResult.fail(str(error))
        return ToolResult.ok(result)

    return _tool(
        'session_compact',
        'Replace segments first..last of your context with a summary you '
        'write. Use it when older parts are no longer needed in full. The '
        'summary is the only thing kept from those segments, so keep what '
        'still matters: goals, decisions, paths, commands and results. The '
        'request of the running turn is never removed. Check '
        'session_history for the segment numbers.',
        {'type': 'object', 'properties': {
            'first': {'type': 'integer',
                      'description': 'Oldest segment to replace (1-based)'},
            'last': {'type': 'integer',
                     'description': 'Newest segment to replace'},
            'summary': {'type': 'string',
                        'description': 'What to keep from those segments, '
                                       'in your own words'}},
         'required': ['first', 'last', 'summary']},
        handler)


__all__ = ['session_tools']

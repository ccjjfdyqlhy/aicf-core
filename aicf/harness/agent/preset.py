# harness/agent/preset.py
# Agent presets: a named init prompt, tool set and context strategy.
#
# The SDK factories used to hard-code the agent they build: one system
# prompt, one tool set and one compaction strategy.  A preset turns that
# into data an application can replace.  A built-in name, a YAML/JSON file,
# a plain dict and an AgentPreset instance all resolve to the same object,
# and that object drives both create_agent and create_engine.
#
# A preset never loosens a guard.  Tools still run through the registry's
# guard, and the context strategy only decides when the engine compacts.

from __future__ import annotations

import importlib
import json
import os
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from ..tools.base import Tool, ToolRegistry
from .engine_config import EngineConfig

#: directory holding the presets shipped with the harness
PRESET_DIR = Path(__file__).resolve().parent / 'presets'
#: the preset the SDK factories use when the caller names none
DEFAULT_PRESET = 'default'
#: tool sets a preset can name without importing anything
BUILTIN_TOOLS = ('standard', 'bash', 'session')

_SAFE_NAME = re.compile(r'^[a-z0-9][a-z0-9_-]*$')
_MISSING = object()
_TYPE_CHECKS: dict[str, Any] = {
    'bool': bool, 'int': int, 'float': (int, float), 'str': str,
}


class PresetError(ValueError):
    """A preset could not be loaded or applied."""


@dataclass
class AgentPreset:
    """A named agent definition: init prompt, tool set, context strategy.

    ``tools`` holds tool references: a built-in name (``standard``,
    ``standard:file``, ``bash``, ``session``), a mapping with ``builtin`` or
    ``import``, or - when the preset is built in Python - a Tool or a plain
    function.  ``context`` and ``engine`` override the matching
    :class:`EngineConfig` fields.
    """

    KEYS = ('name', 'description', 'system_prompt', 'tools', 'context',
            'engine', 'max_steps')

    name: str = DEFAULT_PRESET
    description: str = ''
    system_prompt: str = ''
    tools: list[Any] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    engine: dict[str, Any] = field(default_factory=dict)
    max_steps: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.tools, str):
            self.tools = [self.tools]
        if not isinstance(self.tools, list):
            raise PresetError('tools must be a list')
        self.tools = [_normalize_tool_ref(ref) for ref in self.tools]
        # Fail at load time, not at the first turn: a typo in a context
        # setting has to surface where the preset was written.
        self.engine_config()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentPreset:
        """Build a preset from a mapping, as parsed from YAML or JSON."""
        if not isinstance(data, Mapping):
            raise PresetError(
                f'a preset must be a mapping, got {type(data).__name__}')
        unknown = sorted(str(key) for key in data if key not in cls.KEYS)
        if unknown:
            raise PresetError(
                f'unknown preset key(s): {", ".join(unknown)}; '
                f'known keys: {", ".join(cls.KEYS)}')
        for key in ('name', 'description', 'system_prompt'):
            if not isinstance(data.get(key, ''), str):
                raise PresetError(f'{key} must be a string')
        max_steps = data.get('max_steps', 8)
        if (isinstance(max_steps, bool) or not isinstance(max_steps, int)
                or max_steps < 0):
            raise PresetError('max_steps must be a non-negative integer')
        return cls(
            name=data.get('name', DEFAULT_PRESET),
            description=data.get('description', ''),
            system_prompt=data.get('system_prompt', ''),
            tools=data.get('tools', []),
            context=dict(_mapping(data.get('context', {}), 'context')),
            engine=dict(_mapping(data.get('engine', {}), 'engine')),
            max_steps=max_steps,
        )

    def engine_config(self) -> EngineConfig:
        """An EngineConfig with this preset's context strategy applied."""
        config = EngineConfig()
        for key, value in self.context.items():
            _set_field(config.context, key, value, 'context')
        for key, value in self.engine.items():
            if key == 'context':
                raise PresetError("context settings belong under the "
                                  "top-level 'context' key")
            current = getattr(config, key, _MISSING)
            if current is _MISSING:
                known = ', '.join(f.name for f in fields(config))
                raise PresetError(
                    f'unknown engine setting {key!r}; known: {known}')
            if is_dataclass(current):
                if not isinstance(value, Mapping):
                    raise PresetError(f'engine.{key} must be a mapping')
                for sub_key, sub_value in value.items():
                    _set_field(current, sub_key, sub_value, f'engine.{key}')
            else:
                _set_field(config, key, value, 'engine')
        return config

    def requires_engine(self) -> bool:
        """True when a tool reference only works with a ConversationEngine."""
        return any(_ref_base(ref) == 'session' for ref in self.tools)

    def agent_tools(self) -> list[Any]:
        """Tool entries for ``AgentSpec.tools``, without the engine-bound ones."""
        items: list[Any] = []
        for ref in self.tools:
            if _ref_base(ref) == 'session':
                continue
            if isinstance(ref, Mapping) and 'import' in ref:
                items.extend(_imported_tools(ref))
            elif isinstance(ref, (str, Mapping)):
                items.extend(_builtin_items(ref))
            else:
                items.append(ref)
        return items

    def engine_tools(self, engine: Any) -> list[Tool]:
        """Tools that could only be built once the engine existed."""
        if not any(_ref_base(ref) == 'session' for ref in self.tools):
            return []
        from .session_tools import session_tools
        return session_tools(engine)


def resolve_preset(preset: Any = None) -> AgentPreset:
    """Turn whatever the caller passed into an AgentPreset.

    ``None`` gives the built-in default preset.  A string is a built-in name
    or a path to a YAML/JSON file, a mapping is parsed as preset data, and an
    AgentPreset is returned unchanged.
    """
    if preset is None:
        return builtin_preset(DEFAULT_PRESET)
    if isinstance(preset, AgentPreset):
        return preset
    if isinstance(preset, Mapping):
        return AgentPreset.from_dict(preset)
    if isinstance(preset, (str, os.PathLike)):
        text = os.fspath(preset)
        if _SAFE_NAME.match(text) and (PRESET_DIR / f'{text}.yaml').is_file():
            return builtin_preset(text)
        if (Path(text).suffix.lower() in ('.yaml', '.yml', '.json')
                or Path(text).expanduser().is_file()):
            return load_preset_file(text)
        raise PresetError(
            f'unknown preset {text!r}: it is neither a built-in preset '
            f'({", ".join(builtin_presets())}) nor a readable file')
    raise PresetError(
        f'a preset is a name, a path, a mapping or an AgentPreset, '
        f'got {type(preset).__name__}')


def builtin_preset(name: str) -> AgentPreset:
    """Load one of the presets shipped with the harness."""
    if not _SAFE_NAME.match(name or '') \
            or not (PRESET_DIR / f'{name}.yaml').is_file():
        raise PresetError(
            f'unknown preset {name!r}; built-in presets: '
            f'{", ".join(builtin_presets())}')
    return load_preset_file(PRESET_DIR / f'{name}.yaml')


def builtin_presets() -> dict[str, AgentPreset]:
    """Every preset shipped with the harness, by name."""
    if not PRESET_DIR.is_dir():
        return {}
    return {path.stem: load_preset_file(path)
            for path in sorted(PRESET_DIR.glob('*.yaml'))}


def load_preset_file(path: str | os.PathLike[str]) -> AgentPreset:
    """Load a preset from a YAML or JSON file."""
    target = Path(path).expanduser()
    try:
        text = target.read_text(encoding='utf-8')
    except OSError as error:
        raise PresetError(f'cannot read preset {target}: {error}') from error
    if target.suffix.lower() == '.json':
        try:
            data = json.loads(text)
        except ValueError as error:
            raise PresetError(f'{target} is not valid JSON: {error}') from error
    else:
        data = _parse_yaml(text, target)
    if not isinstance(data, Mapping):
        raise PresetError(f'{target} must hold a mapping')
    try:
        return AgentPreset.from_dict(data)
    except PresetError as error:
        raise PresetError(f'{target}: {error}') from error


# -- tool references --

def _normalize_tool_ref(ref: Any) -> Any:
    """Validate one entry of ``tools`` and return it in canonical form."""
    if isinstance(ref, str):
        _check_builtin(ref)
        return ref
    if isinstance(ref, Mapping):
        keys = set(ref)
        if 'builtin' in keys:
            extra = sorted(str(key) for key in keys - {'builtin', 'include'})
            if extra:
                raise PresetError(
                    f'a builtin tool entry takes only include, got: '
                    f'{", ".join(extra)}')
            name = str(ref['builtin'])
            _check_builtin(name)
            include = ref.get('include') or []
            if (not isinstance(include, (list, tuple))
                    or not all(isinstance(item, str) for item in include)):
                raise PresetError('include must be a list of namespaces')
            if include and name.split(':', 1)[0] != 'standard':
                raise PresetError('include only applies to the standard set')
            if not include:
                return {'builtin': name}
            return {'builtin': name, 'include': list(include)}
        if 'import' in keys:
            extra = sorted(str(key) for key in keys - {'import', 'args'})
            if extra:
                raise PresetError(
                    f'an import tool entry takes only args, got: '
                    f'{", ".join(extra)}')
            args = _mapping(ref.get('args', {}), 'args')
            target = str(ref['import'])
            module_name, sep, attribute = target.partition(':')
            if not sep or not module_name or not attribute:
                raise PresetError(
                    "an import tool must look like 'package.module:callable'")
            return {'import': target, 'args': dict(args)}
        raise PresetError("a tool entry needs 'builtin' or 'import'")
    if isinstance(ref, Tool) or (callable(ref) and not isinstance(ref, type)):
        return ref
    raise PresetError(
        f'a tool entry must be a built-in name, a mapping, a tool or a '
        f'function, got {type(ref).__name__}')


def _ref_base(ref: Any) -> str:
    """The kind of a tool reference: a built-in name or 'import' / 'object'."""
    if isinstance(ref, str):
        return ref.split(':', 1)[0]
    if isinstance(ref, Mapping):
        if 'import' in ref:
            return 'import'
        return str(ref.get('builtin', '')).split(':', 1)[0]
    return 'object'


def _check_builtin(name: str) -> None:
    base = name.split(':', 1)[0]
    if base not in BUILTIN_TOOLS:
        raise PresetError(
            f'unknown built-in tool set {name!r}; '
            f'known: {", ".join(BUILTIN_TOOLS)}')
    if ':' in name and base != 'standard':
        raise PresetError(f'{base!r} takes no namespace')


def _builtin_items(ref: Any) -> list[Any]:
    """Assembler entries for one built-in tool reference."""
    if isinstance(ref, str):
        name, include = ref, ()
    else:
        name, include = str(ref['builtin']), tuple(ref.get('include') or ())
    base = name.split(':', 1)[0]
    if base == 'standard':
        return [f'standard:{namespace}' for namespace in include] or [name]
    if base == 'bash':
        return [_bash_tool()]
    raise PresetError(f'{name!r} cannot be installed without an engine')


def _bash_tool() -> Tool:
    """The persistent shell session as a single tool named bash."""
    from ..tools.shell import session_shell_tool
    from ..tools.spec import ToolSpec
    tool = session_shell_tool(name='bash')
    # Same contract as the standard proc.run: a shell changes the world,
    # writes stay inside the working directory, no network.
    tool.spec = ToolSpec(name='bash', effect='effectful', sandbox='workspace',
                         scopes=('proc.run',), destructive=True, group='proc',
                         summary=tool.description)
    return tool


def _imported_tools(ref: Mapping[str, Any]) -> list[Any]:
    """Call an external factory and collect the tools it returned."""
    from ..tools.function_tool import tool_from_function
    target = str(ref.get('import', ''))
    module_name, sep, attribute = target.partition(':')
    if not sep or not module_name or not attribute:
        raise PresetError(
            "an import tool must look like 'package.module:callable'")
    try:
        module = importlib.import_module(module_name)
    except Exception as error:    # noqa: BLE001 - reported as a preset error
        raise PresetError(f'cannot import {module_name!r}: {error}') from error
    factory: Any = module
    for part in attribute.split('.'):
        factory = getattr(factory, part, None)
        if factory is None:
            raise PresetError(
                f'{module_name!r} has no attribute {attribute!r}')
    if not callable(factory):
        raise PresetError(f'{target!r} is not callable')
    try:
        produced = factory(**dict(ref.get('args') or {}))
    except Exception as error:    # noqa: BLE001 - reported as a preset error
        raise PresetError(f'{target!r} failed: {error}') from error
    if isinstance(produced, Tool):
        return [produced]
    if isinstance(produced, ToolRegistry):
        return list(produced.tools())
    if isinstance(produced, (list, tuple)):
        items: list[Any] = []
        for item in produced:
            if isinstance(item, Tool):
                items.append(item)
            elif callable(item) and not isinstance(item, type):
                items.append(tool_from_function(item))
            else:
                raise PresetError(
                    f'{target!r} returned {item!r}, which is not a tool')
        return items
    raise PresetError(
        f'{target!r} must return a tool, a list of tools or a registry')


# -- helpers --

def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PresetError(f'{where} must be a mapping')
    return value


def _set_field(target: Any, key: str, value: Any, where: str) -> None:
    """Assign one dataclass field, refusing unknown names and wrong types."""
    known = {item.name: item for item in fields(target)}
    if key not in known:
        raise PresetError(
            f'unknown setting {where}.{key}; known: '
            f'{", ".join(sorted(known))}')
    annotation = str(known[key].type)
    expected = _TYPE_CHECKS.get(annotation)
    if expected is int and isinstance(value, bool):
        raise PresetError(f'{where}.{key} must be an integer')
    if expected is not None:
        if not isinstance(value, expected):
            raise PresetError(f'{where}.{key} must be {annotation}')
        setattr(target, key, value)
        return
    if annotation.startswith('tuple'):
        if not isinstance(value, (list, tuple)):
            raise PresetError(f'{where}.{key} must be a list')
        setattr(target, key, tuple(value))
        return
    setattr(target, key, value)


def _parse_yaml(text: str, target: Path) -> Any:
    try:
        import yaml
    except ImportError as error:    # pragma: no cover - PyYAML is a dependency
        raise PresetError(
            'PyYAML is needed to load YAML presets; use a .json preset'
        ) from error
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PresetError(f'{target} is not valid YAML: {error}') from error


__all__ = [
    'AgentPreset', 'PresetError', 'BUILTIN_TOOLS', 'DEFAULT_PRESET',
    'PRESET_DIR', 'builtin_preset', 'builtin_presets', 'load_preset_file',
    'resolve_preset',
]

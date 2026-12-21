# harness/tools/denylist.py
# A deny net for tool calls that have no benign reading.
#
# The guard here refuses a command outright. It never asks a human.
#
# Why no approval: the applications that need this guard are autonomous
# voice assistants. Nobody is at the keyboard to answer a prompt, and an
# approval request that times out turns into a refusal anyway. So the rule
# set is deliberately narrow. It blocks the commands that cannot be
# explained as normal work (a recursive delete of the filesystem root, a
# raw write to a disk device, a fork bomb) and leaves everything else to
# the application.
#
# Two layers:
#   * regex rules over the raw command line, for shapes that read better as
#     text (a fork bomb, a download piped into a shell)
#   * token rules, for shapes that need to see the arguments (rm flags plus
#     its target, dd writing to a device)
#
# The token layer reuses the sandbox path helpers, so a write target is
# resolved the same way the sandbox resolves it.

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from ..policy.base import PolicyDecision
from .sandbox.paths import extract_write_targets, tokenize

logger = logging.getLogger(__name__)


#: Device files that are safe to write to. Everything else under /dev that
#: looks like a disk is treated as a raw device write.
SAFE_DEVICE_PATHS: tuple[str, ...] = (
    '/dev/null', '/dev/zero', '/dev/random', '/dev/urandom',
    '/dev/tty', '/dev/ptmx', '/dev/fd', '/dev/stdout', '/dev/stderr',
)

#: Roots that a command must never write to.
DENIED_WRITE_ROOTS: tuple[str, ...] = (
    '/etc', '/boot', '/sys', '/proc', '/lib', '/lib64',
    '/usr/bin', '/usr/sbin', '/bin', '/sbin',
)

#: Files that a command must never write to. Shell startup files are not
#: here: editing a profile is ordinary work, these are the ones that grant
#: access instead.
DENIED_WRITE_FILES: tuple[str, ...] = (
    '~/.ssh/authorized_keys', '~/.ssh/id_rsa', '~/.ssh/id_ed25519',
    '~/.ssh/known_hosts', '~/.bash_history', '~/.zsh_history',
)

#: Prefixes that mark a raw device.
RAW_DEVICE_PREFIXES: tuple[str, ...] = (
    '/dev/sd', '/dev/hd', '/dev/vd', '/dev/xvd', '/dev/nvme',
    '/dev/mmcblk', '/dev/mapper/', '/dev/loop',
)

#: Targets that mean "the whole filesystem" or "the whole home directory".
ROOT_TARGETS: frozenset[str] = frozenset({
    '/', '/*', '//', '~', '~/', '~/.*', '$HOME', '${HOME}', '$HOME/*',
    '.', './', './*', '*',
})


@dataclass(frozen=True)
class DenyVerdict:
    """The outcome of a deny net check.

    allowed  True when nothing matched
    rule_id  the rule that matched, empty when allowed
    reason  a short operator-facing reason
    detail  what was found, safe to show to the caller
    """

    allowed: bool
    rule_id: str = ''
    reason: str = ''
    detail: str = ''

    def to_dict(self) -> dict[str, Any]:
        return {
            'allowed': self.allowed,
            'rule_id': self.rule_id,
            'reason': self.reason,
            'detail': self.detail,
        }


@dataclass(frozen=True)
class CommandRule:
    """One regex rule that blocks a command line."""

    id: str
    pattern: re.Pattern[str]
    reason: str


#: Rules that match on the raw command text.
DEFAULT_DENY_RULES: tuple[CommandRule, ...] = (
    CommandRule(
        id='rm-recursive-root',
        pattern=re.compile(
            r'\brm\b(?=[^|;&\n]*\s-{1,2}[A-Za-z-]*[rR])'
            r'[^|;&\n]*?\s(?:/|/\*|~|~/|\$HOME|\$\{HOME\}|\*)\]?'
            r'\s*(?=$|[|;&)\"\'\n])'),
        reason='recursive delete of a root or home directory',
    ),
    CommandRule(
        id='fork-bomb',
        pattern=re.compile(r':\s*\(\s*\)\s*\{[^}]*\|[^}]*&[^}]*\}\s*;\s*:'),
        reason='fork bomb',
    ),
    CommandRule(
        id='download-pipe-shell',
        pattern=re.compile(
            r'\b(?:curl|wget|fetch)\b[^|;]*\|\s*(?:sudo\s+)?(?:ba|z|k|da)?sh\b'),
        reason='remote script piped into a shell',
    ),
    CommandRule(
        id='base64-pipe-shell',
        pattern=re.compile(r'\bbase64\s+(-d|--decode)\b[^|;]*\|\s*(?:ba|z|k)?sh\b'),
        reason='encoded script piped into a shell',
    ),
    CommandRule(
        id='raw-device-write',
        pattern=re.compile(r'>\s*/dev/(?:sd|hd|vd|xvd|nvme|mmcblk)\w*'),
        reason='write to a raw disk device',
    ),
    CommandRule(
        id='filesystem-format',
        pattern=re.compile(r'\bmkfs(?:\.\w+)?\b|\bfdisk\b|\bparted\b.*\bmklabel\b'),
        reason='format a filesystem',
    ),
    CommandRule(
        id='disk-wipe',
        pattern=re.compile(r'\bwipe\s+(?:-\S+\s+)*/dev/'),
        reason='wipe a block device',
    ),
    CommandRule(
        id='system-power-control',
        pattern=re.compile(r'\b(?:shutdown|reboot|poweroff|halt)\b'),
        reason='shut the system down',
    ),
    CommandRule(
        id='account-deletion',
        pattern=re.compile(r'\b(?:userdel|groupdel|userdel)\b'),
        reason='delete a user or group',
    ),
    CommandRule(
        id='history-wipe',
        pattern=re.compile(r'\bhistory\s+-c\b'),
        reason='erase the shell history',
    ),
    CommandRule(
        id='crontab-removal',
        pattern=re.compile(r'\bcrontab\s+-r\b'),
        reason='remove the crontab',
    ),
    CommandRule(
        id='firewall-flush',
        pattern=re.compile(r'\biptables\s+-F\b|\bnft\s+flush\s+ruleset\b'),
        reason='flush the firewall rules',
    ),
    CommandRule(
        id='recursive-root-ownership',
        pattern=re.compile(r'\b(?:chmod|chown)\b[^|;&\n]*\s-R[a-zA-Z]*\s+/(\s|$)'),
        reason='recursive permission change on the filesystem root',
    ),
    CommandRule(
        id='init-kill',
        pattern=re.compile(r'\bkill\s+(?:-9|-KILL)\s+1\b'),
        reason='kill the init process',
    ),
    CommandRule(
        id='private-key-read',
        pattern=re.compile(
            r'\b(?:cat|less|more|head|tail|cp|base64|xxd|od|strings)\b'
            r'[^|;&\n]*\.ssh/(?:id_[a-z0-9]+|identity)\b'),
        reason='read a private key',
    ),
    CommandRule(
        id='credential-file-read',
        pattern=re.compile(
            r'\b(?:cat|less|more|head|tail|cp|base64|xxd|od|strings)\b'
            r'[^|;&\n]*(?:/etc/shadow|/etc/sudoers|\.(?:pem|p12|pfx)\b)'),
        reason='read a credential file',
    ),
)


@dataclass
class CommandGuard:
    """Blocks commands that have no benign reading.

    The guard is a deny net, not an approval flow. A blocked command gets
    a verdict back immediately so the caller can refuse it and keep going.

    extra_rules  additional regex rules, tried after the built-in ones
    denied_roots  roots a command must never write to
    denied_files  files a command must never write to
    audit  optional sink with a ``record(kind, payload)`` method
    """

    extra_rules: tuple[CommandRule, ...] = ()
    denied_roots: tuple[str, ...] = DENIED_WRITE_ROOTS
    denied_files: tuple[str, ...] = DENIED_WRITE_FILES
    safe_device_paths: tuple[str, ...] = SAFE_DEVICE_PATHS
    audit: Optional[Any] = None
    _rules: tuple[CommandRule, ...] = field(default=DEFAULT_DENY_RULES,
                                            init=False, repr=False)

    def rules(self) -> tuple[CommandRule, ...]:
        """The active rule set, built-in rules first."""
        return self._rules + tuple(self.extra_rules)

    # ── checks ────────────────────────────────────────────

    def check(self, command: str, *, tool: str = '') -> DenyVerdict:
        """Check one command line.

        Args:
            command: the command line as it would be handed to a shell.
            tool: the tool name, used only for the audit record.

        Returns:
            A verdict. ``allowed`` is False when a rule matched.
        """
        text = (command or '').strip()
        if not text:
            return DenyVerdict(True)

        for rule in self.rules():
            if rule.pattern.search(text):
                return self._block(rule.id, rule.reason, text, tool=tool)

        tokens = tokenize(text)
        verdict = self._check_tokens(tokens)
        if verdict is not None:
            return self._block(verdict.rule_id, verdict.reason, text,
                               tool=tool, detail=verdict.detail)
        return DenyVerdict(True)

    def check_args(self, tool: str, args: dict[str, Any],
                   *, command_keys: Iterable[str] = ('command', 'cmd',
                                                      'script')) -> DenyVerdict:
        """Check the command-like arguments of a tool call.

        Only the keys in ``command_keys`` are looked at, so free text that
        happens to look like a command is never blocked by accident.
        """
        keys = {str(key) for key in command_keys}
        for key, value in (args or {}).items():
            if str(key) not in keys or not isinstance(value, str):
                continue
            verdict = self.check(value, tool=tool)
            if not verdict.allowed:
                return verdict
        return DenyVerdict(True)

    # ── internals ──────────────────────────────────────────

    def _check_tokens(self, tokens: list[str]) -> Optional[DenyVerdict]:
        verdict = self._check_recursive_delete(tokens)
        if verdict is not None:
            return verdict
        verdict = self._check_delete_targets(tokens)
        if verdict is not None:
            return verdict
        verdict = self._check_device_write(tokens)
        if verdict is not None:
            return verdict
        return self._check_write_targets(tokens)

    def _check_recursive_delete(self,
                                tokens: list[str]) -> Optional[DenyVerdict]:
        for index, token in enumerate(tokens):
            if token != 'rm':
                continue
            recursive = False
            targets: list[str] = []
            for arg in tokens[index + 1:]:
                if arg in (';', '&&', '||', '|', '&'):
                    break
                if arg.startswith('-') and len(arg) > 1:
                    if 'r' in arg.lower():
                        recursive = True
                    continue
                targets.append(arg)
            if not recursive:
                continue
            for target in targets:
                if _is_root_target(target):
                    return DenyVerdict(
                        False, 'rm-recursive-root',
                        'recursive delete of a root or home directory',
                        f'target {target}')
        return None

    def _check_delete_targets(self, tokens: list[str]) -> Optional[DenyVerdict]:
        """A delete of a protected file, recursive or not."""
        for index, token in enumerate(tokens):
            if token != 'rm':
                continue
            for arg in tokens[index + 1:]:
                if arg in (';', '&&', '||', '|', '&'):
                    break
                if arg.startswith('-') and len(arg) > 1:
                    continue
                resolved = os.path.expanduser(arg)
                if not resolved.startswith('/'):
                    continue
                if _is_denied_path(resolved, self.denied_roots,
                                   self.denied_files):
                    return DenyVerdict(
                        False, 'denied-delete-target',
                        'delete a protected path', f'target {arg}')
        return None

    def _check_device_write(self, tokens: list[str]) -> Optional[DenyVerdict]:
        for token in tokens:
            if token.startswith('of='):
                target = token[3:]
                if _is_raw_device(target, self.safe_device_paths):
                    return DenyVerdict(
                        False, 'raw-device-write',
                        'write to a raw disk device', f'target {target}')
        return None

    def _check_write_targets(self, tokens: list[str]) -> Optional[DenyVerdict]:
        for target in extract_write_targets(tokens):
            resolved = os.path.expanduser(target)
            if not resolved.startswith('/'):
                continue
            if _is_raw_device(resolved, self.safe_device_paths):
                return DenyVerdict(
                    False, 'raw-device-write',
                    'write to a raw disk device', f'target {target}')
            if _is_denied_path(resolved, self.denied_roots,
                               self.denied_files):
                return DenyVerdict(
                    False, 'denied-write-target',
                    'write to a protected path', f'target {target}')
        return None

    def _block(self, rule_id: str, reason: str, command: str, *,
               tool: str = '', detail: str = '') -> DenyVerdict:
        verdict = DenyVerdict(False, rule_id, reason,
                              detail or command[:200])
        logger.warning(f'command blocked by rule {rule_id}: {reason}')
        self._audit(rule_id, reason, command, tool=tool)
        return verdict

    def _audit(self, rule_id: str, reason: str, command: str, *,
               tool: str = '') -> None:
        if self.audit is None:
            return
        try:
            self.audit.record('tool.denied', {
                'tool': tool,
                'rule_id': rule_id,
                'reason': reason,
                'command': command[:200],
            })
        except Exception as exc:   # noqa: BLE001 - an audit sink must not break the block
            logger.warning(f'could not write the deny audit record: {exc}')


def _is_root_target(target: str) -> bool:
    """Whether a delete target covers a whole tree."""
    text = target.strip()
    if text in ROOT_TARGETS:
        return True
    # an absolute path that ends in a glob covers a whole subtree
    return text.startswith('/') and text.endswith('/*')


def _is_raw_device(path: str, safe_paths: tuple[str, ...]) -> bool:
    """Whether a path is a disk device rather than a normal file."""
    if any(path == safe or path.startswith(safe + '/')
           for safe in safe_paths):
        return False
    return any(path.startswith(prefix) for prefix in RAW_DEVICE_PREFIXES)


def _is_denied_path(path: str, roots: tuple[str, ...],
                    files: tuple[str, ...]) -> bool:
    """Whether a path is on the protected list."""
    for root in roots:
        if path == root or path.startswith(root + '/'):
            return True
    for name in files:
        expanded = os.path.expanduser(name)
        if path == expanded:
            return True
    return False


class DenyListPolicy:
    """A policy engine that denies what the guard blocks and allows the rest.

    This differs from RulePolicyEngine in one way that matters: it never
    returns a decision that needs approval. An autonomous application has
    no human in the loop, so a rule that waits for a decision would stall
    the tool call until the approval timeout turned it into a refusal.

    denied_tools  tool names that are always refused
    denied_prefixes  tool name prefixes that are always refused
    """

    def __init__(self, guard: Optional[CommandGuard] = None, *,
                 denied_tools: Iterable[str] = (),
                 denied_prefixes: Iterable[str] = ()) -> None:
        self._guard = guard or CommandGuard()
        self._denied_tools = {str(name) for name in denied_tools}
        self._denied_prefixes = tuple(str(p) for p in denied_prefixes)

    def admit(self, tool: str, *, args: Optional[dict[str, Any]] = None,
              spec: Any = None, identity: Any = None) -> PolicyDecision:
        """Decide whether a tool call may run.

        Returns:
            A PolicyDecision. Denials carry the rule id so the audit trail
            points at the rule that fired.
        """
        name = str(tool or '')
        if name in self._denied_tools:
            return PolicyDecision.deny(
                'policy', detail=f'tool {name} is on the deny list',
                rule_id='denied-tool')
        for prefix in self._denied_prefixes:
            if name.startswith(prefix):
                return PolicyDecision.deny(
                    'policy', detail=f'tool {name} is on the deny list',
                    rule_id='denied-tool-prefix')

        verdict = self._guard.check_args(name, args or {})
        if not verdict.allowed:
            return PolicyDecision.deny(
                'policy', detail=f'{verdict.reason} ({verdict.rule_id})',
                rule_id=verdict.rule_id, risk='high')
        return PolicyDecision.allow(detail='not on the deny list')

    def gate(self, tools: Iterable[str] = ()) -> 'CommandGate':
        """A decision gate for the same rule set."""
        return CommandGate(self._guard, tools=tools)


class CommandGate:
    """Adapts a CommandGuard to the ToolGuard decision_gate port.

    The port is called before execution and may refuse a call outright.
    Returning None means "no opinion", which is what the gate does for
    every tool that is not in ``tools``.
    """

    def __init__(self, guard: CommandGuard, *,
                 tools: Iterable[str] = ()) -> None:
        self._guard = guard
        self._tools = {str(name) for name in tools}

    def check(self, *, tool: str, args: dict[str, Any],
              spec: Any = None) -> Optional[dict[str, Any]]:
        """Refuse a tool call when the guard blocks its command."""
        if self._tools and str(tool) not in self._tools:
            return None
        verdict = self._guard.check_args(str(tool), args or {})
        if verdict.allowed:
            return None
        return {'allow': False,
                'reason': f'{verdict.reason} ({verdict.rule_id})'}


__all__ = [
    'CommandGuard',
    'CommandRule',
    'CommandGate',
    'DenyListPolicy',
    'DenyVerdict',
    'DEFAULT_DENY_RULES',
    'DENIED_WRITE_ROOTS',
    'DENIED_WRITE_FILES',
    'SAFE_DEVICE_PATHS',
]

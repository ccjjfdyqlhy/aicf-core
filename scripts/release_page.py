#!/usr/bin/env python3
"""release_page.py —— 为一个已发布的版本生成 GitHub Release 页面。

## 为什么要有这个脚本

PyPI 上的包是 `release.yml` 自动发的，GitHub 上的 Release 页面却是手工建的。
两边一漂，页面上写的「当前版本」就可能和 pip 真正装到的不一致 ——
仓库里已经有三个版本（1.0.1 / 1.0.2 / 1.0.3 / 1.1.0）出现了这种状态：
PyPI 上有、tag 有、Release 页面没有。

所以让页面也由 tag 驱动：tag 推上来 → 页面自动出现，正文**不另编一份**，
而是从仓库里已经写好的地方取：

1. `docs/releases/<version>.md` —— 有人手写了长文发布说明就用它；
2. 否则取 `CHANGELOG.md` 里 `## [<version>]` 那一节。

取不到就**报错退出**，不发布空页面 —— 页面写「这次改了什么」是它的职责，
写不出内容说明 changelog 漏了，那是个该被人看见的缺口。

## 用法

    GITHUB_TOKEN=... python scripts/release_page.py --tag v1.1.0
    python scripts/release_page.py --tag v1.1.0 --dry-run   # 只打印将提交的内容

`--dry-run` 不需要 token，也不动网络上的任何东西。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
API = 'https://api.github.com'

#: 补页面时的版本下限。
#:
#: 1.0.0 之前的 wheel 是**坏的** —— docs/releases/v1.0.0.md 写着「0.6.2 的
#: wheel 喂给 wheel_smoke，每一条静态检查都变红」。给一个坏掉的版本发一个
#: 写着「pip install aicf-core==0.6.2」的发布页，是在劝人装一个装完就坏的
#: 包。所以补页面只补 1.0.0 及以后。
MIN_BACKFILL_VERSION = '1.0.0'

#: 链接指不到那个 tag 时退回的分支。
DEFAULT_BRANCH = 'main'

#: `## [1.1.0] - 2026-12-21` / `## [1.0.1] — 2026-11-21` / `## [0.5.1] / [0.5.0] — ...`
#: 三种写法在 CHANGELOG 里都出现过，所以破折号和版本个数都不能写死。
_HEADING = re.compile(
    r'^##\s+(?P<versions>\[.*\])\s*'
    r'(?:[-\u2013\u2014]\s*(?P<date>\d{4}-\d{2}-\d{2}))?\s*$'
)

#: `1.0.0` / `1.0.0rc0` —— 这个仓库目前只有 rc 这一种预发布后缀。
_VERSION = re.compile(r'(\d+)\.(\d+)\.(\d+)(?:rc(\d+))?')

_FOOTER = '---'


class ReleaseError(RuntimeError):
    """发版页面相关的一切失败。"""


# ── 版本 ────────────────────────────────────────────────
def version_of(tag: str) -> str:
    """`v1.1.0` → `1.1.0`。"""
    return tag.removeprefix('v')


def is_prerelease(version: str) -> bool:
    """rc 版不是正式版，不能当 latest。"""
    return 'rc' in version.lower()


def version_key(version: str) -> tuple:
    """版本的大小序。rc 版排在同号正式版**之前**（1.0.0rc0 < 1.0.0）。"""
    match = _VERSION.fullmatch(version)
    if not match:
        raise ReleaseError(f'cannot parse version {version!r}')
    major, minor, patch, rc = match.groups()
    if rc is None:
        return (int(major), int(minor), int(patch), 1, 0)
    return (int(major), int(minor), int(patch), 0, int(rc))


def version_line(version: str) -> tuple:
    """版本号里的 (major, minor, patch)，不看后缀。

    补页面的下限要按**版本线**算，不能按完整排序算：1.0.0rc0 排在 1.0.0
    之前（rc 是 1.0.0 的候选版），但它属于 1.0.0 这一线，该有页面。
    """
    match = _VERSION.fullmatch(version)
    if not match:
        raise ReleaseError(f'cannot parse version {version!r}')
    major, minor, patch, _ = match.groups()
    return (int(major), int(minor), int(patch))


# ── CHANGELOG ───────────────────────────────────────────
def parse_sections(text: str) -> list[dict]:
    """把 CHANGELOG 切成若干节。

    每节 = `{'versions': [...], 'date': '2026-12-21' | None, 'body': '...'}`。
    一个标题里可能挂多个版本（`## [0.5.1] / [0.5.0]`），所以 versions 是列表。
    """
    sections: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            if current is not None:
                sections.append(current)
            current = {
                'versions': re.findall(r'\[([^\]]+)\]', heading.group('versions')),
                'date': heading.group('date'),
                'body': [],
            }
        elif current is not None:
            current['body'].append(line)
    if current is not None:
        sections.append(current)
    for section in sections:
        section['body'] = _clean_body('\n'.join(section['body']))
    return sections


def _clean_body(body: str) -> str:
    """去掉首尾空行和节尾那条 `---` 分隔线。"""
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and lines[-1].strip() == _FOOTER:
        lines.pop()
    return '\n'.join(lines).strip()


def changelog_entry(version: str, root: Path = ROOT) -> dict | None:
    """CHANGELOG 里属于某个版本的那一节。"""
    text = (root / 'CHANGELOG.md').read_text(encoding='utf-8')
    for section in parse_sections(text):
        if version in section['versions']:
            return section
    return None


def release_doc(version: str, root: Path = ROOT) -> Path | None:
    """手写的长文发布说明（如果存在）。

    文件名带 `v` 前缀（`docs/releases/v1.0.1.md`），和 tag 一样 ——
    找不到带 `v` 的就退回不带 `v` 的，两种命名都认。
    """
    for name in (f'v{version}.md', f'{version}.md'):
        path = root / 'docs' / 'releases' / name
        if path.is_file():
            return path
    return None


# ── 正文 ────────────────────────────────────────────────
def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith('# '):
            return line[2:].strip()
    return None


def _footer(version: str, repo: str, tag: str, root: Path = ROOT) -> str:
    pre = '--pre ' if is_prerelease(version) else ''
    changelog = _link_target('CHANGELOG.md', tag, repo, root)
    return (
        f'{_FOOTER}\n\n'
        f'Install: `pip install {pre}--upgrade aicf-core=={version}`\n\n'
        f'Changelog: {changelog}'
    )


#: `](相对路径)` —— Release 页面不在仓库里，相对链接会 404。
_LINK = re.compile(r'(!?\[[^\]]*\]\()([^)\s]+)((?:\s+"[^"]*")?\))')


def _exists_at_tag(path: str, tag: str, root: Path = ROOT) -> bool:
    """这个文件在那个 tag 的树里存在吗。

    CHANGELOG.md 是 1.0.0 才有的，1.0.0 之前的候选版（rc0/rc2/rc3）没有它。
    指着一个不存在的文件的链接就是个 404。
    """
    try:
        result = subprocess.run(
            ['git', 'cat-file', '-e', f'{tag}:{path}'],
            cwd=root, capture_output=True, text=True, check=False)
    except OSError:
        return True            # 查不了就别拦着，链接照发
    return result.returncode == 0


def _link_target(path: str, tag: str, repo: str,
                 root: Path = ROOT) -> str:
    """一个仓库内文件的可点击地址。

    指到那个 tag 上；如果那个 tag 里没有这个文件，就指到默认分支 ——
    一个 404 的链接比一个指向会漂移的链接更糟。
    """
    ref = tag if _exists_at_tag(path, tag, root) else DEFAULT_BRANCH
    return f'https://github.com/{repo}/blob/{ref}/{path}'


def _absolutize(body: str, source: Path, repo: str, tag: str,
                root: Path = ROOT) -> str:
    """把正文里的相对链接改写成指向那个 tag 的绝对 URL。

    `source` 是正文原本所在的文件（相对链接以它为基准）。
    绝对链接（http/https/#/mailto）和锚点原样保留。
    """
    try:
        base = source.resolve().parent.relative_to(root.resolve())
    except ValueError:
        base = Path('.')

    def replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if target.startswith(('http://', 'https://', '#', 'mailto:')):
            return match.group(0)
        path, _, anchor = target.partition('#')
        if not path:
            return match.group(0)
        resolved = os.path.normpath(str(base / path)).replace(os.sep, '/')
        if resolved.startswith('..'):
            return match.group(0)          # 指到仓库外，改不了
        url = _link_target(resolved, tag, repo, root)
        if anchor:
            url += f'#{anchor}'
        return f'{prefix}{url}{suffix}'

    return _LINK.sub(replace, body)


def build_entry(version: str, repo: str, tag: str, root: Path = ROOT) -> dict:
    """凑出这一版的标题与正文。

    返回 `{'title': ..., 'body': ..., 'source': '...'}`。
    """
    doc = release_doc(version, root)
    if doc is not None:
        text = doc.read_text(encoding='utf-8')
        title = _first_heading(text) or f'v{version}'
        body = _absolutize(text.strip(), doc, repo, tag)
        source = str(doc.relative_to(root))
    else:
        entry = changelog_entry(version, root)
        if entry is None:
            raise ReleaseError(
                f'no release notes for {version}: neither '
                f'docs/releases/{version}.md nor a CHANGELOG.md section exists'
            )
        date = entry['date']
        title = f'v{version}' + (f' \u2014 {date}' if date else '')
        body = _absolutize(entry['body'], root / 'CHANGELOG.md', repo, tag)
        source = 'CHANGELOG.md'
    return {
        'title': title,
        'body': f'{body}\n\n{_footer(version, repo, tag, root)}',
        'source': source,
    }


def build_payload(version: str, repo: str, tag: str, make_latest: str,
                  root: Path = ROOT) -> dict:
    """GitHub Releases API 要的 body。"""
    entry = build_entry(version, repo, tag, root)
    return {
        'tag_name': tag,
        'name': entry['title'],
        'body': entry['body'],
        'draft': False,
        'prerelease': is_prerelease(version),
        'make_latest': make_latest,
    }


# ── latest 的判定 ───────────────────────────────────────
def decide_make_latest(version: str, existing_tags: list[str]) -> str:
    """这一版该不该被标成 latest。

    规则：只有正式版、且不小于任何一个已经存在的正式版时才可以是 latest。
    否则一次「补建旧版本页面」就会把 latest 从最新版抢走。
    """
    if is_prerelease(version):
        return 'false'
    mine = version_key(version)
    for tag in existing_tags:
        other = version_of(tag)
        if other == version or is_prerelease(other):
            continue
        try:
            key = version_key(other)
        except ReleaseError:
            continue
        if key > mine:
            return 'false'
    return 'true'


# ── GitHub API ──────────────────────────────────────────
def _api(method: str, path: str, token: str,
         payload: dict | None = None) -> tuple[int, object]:
    """一次 REST 调用。返回 (status, 解析后的 json 或 None)。"""
    url = f'{API}{path}'
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header('Accept', 'application/vnd.github+json')
    request.add_header('X-GitHub-Api-Version', '2022-11-28')
    request.add_header('Authorization', f'Bearer {token}')
    request.add_header('User-Agent', 'aicf-core-release-page')
    if data is not None:
        request.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as error:
        detail = error.read().decode('utf-8', 'replace')
        try:
            parsed = json.loads(detail)
        except ValueError:
            parsed = detail
        return error.code, parsed


def detect_repo() -> str:
    """`owner/name`。"""
    env = os.environ.get('GITHUB_REPOSITORY')
    if env:
        return env
    try:
        remote = subprocess.run(
            ['git', 'remote', 'get-url', 'origin'],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ReleaseError('cannot determine the repository: '
                           'set GITHUB_REPOSITORY') from error
    match = re.search(r'[:/]([^/:]+)/([^/]+?)(?:\.git)?$', remote)
    if not match:
        raise ReleaseError(f'cannot parse the origin remote {remote!r}')
    return f'{match.group(1)}/{match.group(2)}'


def find_release(repo: str, tag: str, token: str) -> dict | None:
    status, body = _api('GET', f'/repos/{repo}/releases/tags/{tag}', token)
    if status == 404:
        return None
    if status != 200:
        raise ReleaseError(f'cannot look up release {tag}: HTTP {status} {body}')
    return body


def list_release_tags(repo: str, token: str) -> list[str]:
    status, body = _api('GET', f'/repos/{repo}/releases?per_page=100', token)
    if status != 200:
        raise ReleaseError(f'cannot list releases: HTTP {status} {body}')
    return [item['tag_name'] for item in body]


def tag_exists(repo: str, tag: str, token: str) -> bool:
    status, _ = _api('GET', f'/repos/{repo}/git/ref/tags/{tag}', token)
    return status == 200


def upload_asset(release: dict, path: Path, token: str) -> str:
    """把一个文件挂到 release 上。

    上传走的是 release 里的 `upload_url` —— 它和 api.github.com **不是**
    一个主机（是 uploads.github.com），所以这里不能用 API 拼路径，
    必须用返回来的绝对地址。
    """
    upload_url = release['upload_url'].split('{')[0]
    url = f'{upload_url}?name={quote(path.name)}'
    request = urllib.request.Request(url, data=path.read_bytes(), method='POST')
    request.add_header('Accept', 'application/vnd.github+json')
    request.add_header('X-GitHub-Api-Version', '2022-11-28')
    request.add_header('Authorization', f'Bearer {token}')
    request.add_header('User-Agent', 'aicf-core-release-page')
    request.add_header('Content-Type', 'application/octet-stream')
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read())
            return body['browser_download_url']
    except urllib.error.HTTPError as error:
        detail = error.read().decode('utf-8', 'replace')
        raise ReleaseError(f'cannot upload {path.name}: '
                           f'HTTP {error.code} {detail}') from error


def local_tags(root: Path = ROOT) -> list[str]:
    """本地已有的 tag。"""
    try:
        result = subprocess.run(
            ['git', 'tag', '-l', 'v*'],
            cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


# ── 入口 ────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--tag',
                        help='the tag to publish a page for, e.g. v1.1.0')
    parser.add_argument('--repo', default=None,
                        help='owner/name (default: $GITHUB_REPOSITORY or origin)')
    parser.add_argument('--token', default=None,
                        help='default: $GITHUB_TOKEN or $GH_TOKEN')
    parser.add_argument('--dry-run', action='store_true',
                        help='print what would be posted and exit')
    parser.add_argument('--force', action='store_true',
                        help='update an existing page instead of skipping it')
    parser.add_argument('--asset', action='append', default=[],
                        help='a file to attach to the page (repeatable)')
    parser.add_argument('--assets-dir', default=None,
                        help='attach every file in this directory')
    parser.add_argument('--all-tags', action='store_true',
                        help='publish a page for every local tag that has none')
    args = parser.parse_args(argv)

    try:
        repo = args.repo or detect_repo()
        token = (args.token or os.environ.get('GITHUB_TOKEN')
                 or os.environ.get('GH_TOKEN'))

        if args.all_tags:
            return _publish_all(repo, token, args)
        if not args.tag:
            raise ReleaseError('--tag is required (or use --all-tags)')
        return _publish_one(repo, token, args)
    except ReleaseError as error:
        print(f'error: {error}', file=sys.stderr)
        return 1


def _publish_one(repo: str, token: str | None, args) -> int:
    version = version_of(args.tag)

    if args.dry_run:
        entry = build_entry(version, repo, args.tag)
        print(f'# repo:    {repo}')
        print(f'# tag:     {args.tag}')
        print(f'# source:  {entry["source"]}')
        print(f'# title:   {entry["title"]}')
        print(f'# latest:  {decide_make_latest(version, [])}')
        print()
        print(entry['body'])
        return 0

    if not token:
        raise ReleaseError('no token: set GITHUB_TOKEN or GH_TOKEN')
    if not tag_exists(repo, args.tag, token):
        raise ReleaseError(f'tag {args.tag} does not exist in {repo}')

    existing = find_release(repo, args.tag, token)
    if existing is not None and not args.force:
        print(f'release {args.tag} already exists -> skipped '
              f'({existing["html_url"]})')
        return 0

    # 本地 tag 也要算进去：给一个还没发页面的旧 tag 补页面时，
    # 如果更新的版本已经在本地了，这一版就不该抢 latest。
    known = sorted(set(list_release_tags(repo, token)) | set(local_tags()))
    make_latest = decide_make_latest(version, known)
    payload = build_payload(version, repo, args.tag, make_latest)

    if existing is None:
        status, body = _api('POST', f'/repos/{repo}/releases', token, payload)
        if status not in (200, 201):
            raise ReleaseError(f'cannot create release {args.tag}: '
                               f'HTTP {status} {body}')
    else:
        payload.pop('tag_name', None)
        status, body = _api('PATCH',
                            f'/repos/{repo}/releases/{existing["id"]}',
                            token, payload)
        if status != 200:
            raise ReleaseError(f'cannot update release {args.tag}: '
                               f'HTTP {status} {body}')

    for asset in _assets(args):
        path = Path(asset)
        if not path.is_file():
            raise ReleaseError(f'asset {asset} does not exist')
        url = upload_asset(body, path, token)
        print(f'  attached {path.name} -> {url}')

    print(f'release {args.tag} published: {body["html_url"]}')
    return 0


def _assets(args) -> list[str]:
    """要挂到页面上的文件。

    走文件列表而不是拼 shell 字符串：路径里有空格也不会被拆开。
    """
    assets = list(args.asset)
    if args.assets_dir:
        directory = Path(args.assets_dir)
        if not directory.is_dir():
            raise ReleaseError(f'{args.assets_dir} is not a directory')
        assets += [str(path) for path in sorted(directory.iterdir())
                   if path.is_file()]
    return assets


def _publish_all(repo: str, token: str | None, args) -> int:
    """给每个还没有页面的 tag 补一个页面。"""
    if not token:
        raise ReleaseError('no token: set GITHUB_TOKEN or GH_TOKEN')

    def sort_key(tag: str) -> tuple:
        try:
            return version_key(version_of(tag))
        except ReleaseError:
            return (0, 0, 0, 0, 0)

    published = 0
    floor = version_line(MIN_BACKFILL_VERSION)
    for tag in sorted(local_tags(), key=sort_key):
        try:
            if version_line(version_of(tag)) < floor:
                print(f'{tag}: below {MIN_BACKFILL_VERSION} -> skipped '
                      f'(that release shipped a broken wheel)')
                continue
        except ReleaseError:
            continue
        status, _ = _api('GET', f'/repos/{repo}/releases/tags/{tag}', token)
        if status == 200 and not args.force:
            print(f'{tag}: page exists -> skipped')
            continue
        print(f'{tag}: publishing...')
        one = argparse.Namespace(
            tag=tag, repo=repo, token=token, dry_run=False,
            force=bool(args.force), asset=list(args.asset),
            assets_dir=args.assets_dir, all_tags=False)
        if _publish_one(repo, token, one) != 0:
            return 1
        published += 1
    print(f'{published} page(s) published')
    return 0


if __name__ == '__main__':
    sys.exit(main())

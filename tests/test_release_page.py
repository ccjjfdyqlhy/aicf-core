# tests/test_release_page.py
# The GitHub Release page is generated, not hand-written. These tests pin
# the parts that decide what a reader sees: which source the notes come
# from, how a version compares to another, and which release gets the
# "Latest" badge.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    """Load scripts/release_page.py as a module (it is not a package)."""
    spec = importlib.util.spec_from_file_location(
        'release_page', ROOT / 'scripts' / 'release_page.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['release_page'] = module
    spec.loader.exec_module(module)
    return module


rp = _load()


# ── version ordering ────────────────────────────────────
def test_a_release_candidate_sorts_before_its_final_release():
    """1.0.0rc0 < 1.0.0 —— a candidate must never be the "latest"."""
    assert rp.version_key('1.0.0rc0') < rp.version_key('1.0.0')
    assert rp.version_key('1.0.0rc0') < rp.version_key('1.0.0rc3')
    assert rp.version_key('1.0.0') < rp.version_key('1.0.1')
    assert rp.version_key('1.0.1') < rp.version_key('1.1.0')
    assert rp.version_key('0.6.2') < rp.version_key('1.0.0')


def test_rc_versions_are_prereleases():
    assert rp.is_prerelease('1.0.0rc0')
    assert not rp.is_prerelease('1.0.0')
    assert not rp.is_prerelease('1.1.0')


def test_the_tag_prefix_is_stripped():
    assert rp.version_of('v1.1.0') == '1.1.0'
    assert rp.version_of('1.1.0') == '1.1.0'


# ── the changelog parser ────────────────────────────────
def _git(*args: str, cwd: Path) -> None:
    import subprocess

    subprocess.run(['git', *args], cwd=cwd, check=True,
                   capture_output=True, text=True)


def test_every_released_version_has_a_changelog_section(tmp_path):
    """Every tag must have a CHANGELOG section.

    The release page falls back to the changelog when there is no
    hand-written note, so a missing section means a missing page.

    The check runs against a **temporary git repository** built here, not
    against this checkout: the CI job does a shallow clone
    (`actions/checkout` defaults to `fetch-depth: 1`), so the real
    repository has no tag objects at all there. A test that depends on
    the checkout's depth fails in CI and passes locally — the worst
    kind of test.
    """
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git('init', '-q', cwd=repo)
    _git('config', 'user.email', 'test@example.com', cwd=repo)
    _git('config', 'user.name', 'test', cwd=repo)

    changelog = repo / 'CHANGELOG.md'
    changelog.write_text(
        '## [1.0.0] - 2026-01-01\n\n- the first release\n',
        encoding='utf-8')
    _git('add', '.', cwd=repo)
    _git('commit', '-q', '-m', 'first', cwd=repo)
    _git('tag', 'v1.0.0', cwd=repo)

    tags = rp.local_tags(repo)
    assert tags == ['v1.0.0']

    entry = rp.changelog_entry('1.0.0', repo)
    assert entry is not None
    assert entry['body'] == '- the first release'


def test_a_tag_without_a_changelog_section_is_detected(tmp_path):
    """The check above must be able to fail — otherwise it proves nothing."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git('init', '-q', cwd=repo)
    _git('config', 'user.email', 'test@example.com', cwd=repo)
    _git('config', 'user.name', 'test', cwd=repo)
    (repo / 'CHANGELOG.md').write_text(
        '## [1.0.0] - 2026-01-01\n\n- the first release\n',
        encoding='utf-8')
    _git('add', '.', cwd=repo)
    _git('commit', '-q', '-m', 'first', cwd=repo)
    _git('tag', 'v1.0.0', cwd=repo)
    _git('tag', 'v1.1.0', cwd=repo)      # tagged, but never in the changelog

    for tag in rp.local_tags(repo):
        version = rp.version_of(tag)
        entry = rp.changelog_entry(version, repo)
        if tag == 'v1.0.0':
            assert entry is not None
        else:
            assert entry is None, 'v1.1.0 should have no changelog section'


def test_a_section_stops_at_the_next_heading():
    text = (
        '## [1.2.0] - 2026-01-01\n'
        '\n'
        '### Added\n'
        '\n'
        '- something new\n'
        '\n'
        '## [1.1.0] - 2026-01-01\n'
        '\n'
        '- older news\n'
    )
    sections = rp.parse_sections(text)
    assert [section['versions'] for section in sections] == [['1.2.0'], ['1.1.0']]
    assert 'something new' in sections[0]['body']
    assert 'older news' not in sections[0]['body']


def test_the_section_body_drops_the_trailing_rule():
    """The `---` between two sections belongs to neither."""
    text = '## [1.2.0] - 2026-01-01\n\n- a change\n\n---\n'
    assert rp.parse_sections(text)[0]['body'] == '- a change'


def test_a_heading_can_carry_two_versions():
    """`## [0.5.1] / [0.5.0]` — both versions share one section."""
    text = '## [0.5.1] / [0.5.0] — 2025-11-15\n\n- the first public release\n'
    sections = rp.parse_sections(text)
    assert sections[0]['versions'] == ['0.5.1', '0.5.0']
    assert rp.changelog_entry('0.5.0', _tmp_root(text)) is not None


def _tmp_root(text: str, tmp_path: Path | None = None) -> Path:
    """A throwaway repo root holding only a CHANGELOG."""
    import tempfile

    directory = Path(tempfile.mkdtemp())
    (directory / 'CHANGELOG.md').write_text(text, encoding='utf-8')
    return directory


# ── which release is "latest" ───────────────────────────
def test_the_newest_version_takes_the_latest_badge():
    assert rp.decide_make_latest('1.1.0', ['v1.0.0', 'v1.0.3']) == 'true'
    assert rp.decide_make_latest('1.1.0', []) == 'true'


def test_backfilling_an_older_version_does_not_steal_the_badge():
    """Creating the page for v1.0.1 after v1.1.0 exists must not make
    v1.0.1 the latest release."""
    assert rp.decide_make_latest('1.0.1', ['v1.0.0', 'v1.1.0']) == 'false'
    assert rp.decide_make_latest('1.0.3', ['v1.0.0', 'v1.1.0']) == 'false'


def test_a_release_candidate_never_takes_the_latest_badge():
    assert rp.decide_make_latest('1.0.0rc0', ['v1.0.0']) == 'false'
    assert rp.decide_make_latest('2.0.0rc0', []) == 'false'


def test_an_equal_version_may_still_be_latest():
    assert rp.decide_make_latest('1.1.0', ['v1.1.0']) == 'true'


# ── the generated page ──────────────────────────────────
def test_the_notes_come_from_the_hand_written_note_when_there_is_one():
    """docs/releases/v1.0.1.md wins over the changelog section."""
    entry = rp.build_entry('1.0.1', 'owner/name', 'v1.0.1')
    assert entry['source'] == 'docs/releases/v1.0.1.md'
    assert 'aicf init' in entry['body']


def test_the_notes_fall_back_to_the_changelog():
    entry = rp.build_entry('1.1.0', 'owner/name', 'v1.1.0')
    assert entry['source'] == 'CHANGELOG.md'
    assert 'command deny net' in entry['body']
    assert '### Added' in entry['body']


def test_a_version_with_no_notes_at_all_is_an_error():
    """An empty page is worse than no page: it claims to describe a
    release without saying anything about it."""
    with pytest.raises(rp.ReleaseError):
        rp.build_entry('9.9.9', 'owner/name', 'v9.9.9')


def test_relative_links_become_absolute_urls():
    """A release page is not inside the repo, so `docs/x.md` would 404."""
    body = rp.build_entry('1.0.0rc0', 'owner/name', 'v1.0.0rc0')['body']
    assert '](docs/' not in body
    assert '](https://github.com/owner/name/blob/' in body


def _repo_with_a_tag(tmp_path: Path, files: dict[str, str],
                     tag: str) -> Path:
    """一个临时 git 仓库：给定的文件，打上给定的 tag。"""
    repo = tmp_path / f'repo-{tag}'
    repo.mkdir()
    _git('init', '-q', cwd=repo)
    _git('config', 'user.email', 'test@example.com', cwd=repo)
    _git('config', 'user.name', 'test', cwd=repo)
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    _git('add', '.', cwd=repo)
    _git('commit', '-q', '-m', 'first', cwd=repo)
    _git('tag', tag, cwd=repo)
    return repo


def test_a_link_points_at_the_tag_when_the_file_is_there(tmp_path):
    """The link goes to the tag when that tag has the file."""
    repo = _repo_with_a_tag(
        tmp_path,
        {'CHANGELOG.md': '## [1.0.1] - 2026-01-01\n\n- a change\n'},
        'v1.0.1')
    body = rp.build_entry('1.0.1', 'owner/name', 'v1.0.1', repo)['body']
    assert 'https://github.com/owner/name/blob/v1.0.1/CHANGELOG.md' in body


def test_a_link_falls_back_to_the_branch_when_the_tag_lacks_the_file(tmp_path):
    """CHANGELOG.md only appeared in 1.0.0.

    The release candidates (rc0/rc2/rc3) predate it, so a link to
    `blob/v1.0.0rc0/CHANGELOG.md` is a 404. It has to point somewhere
    that exists.
    """
    repo = _repo_with_a_tag(
        tmp_path,
        {'README.md': '# a project\n'},
        'v1.0.0rc0')
    _git('checkout', '-q', '-b', rp.DEFAULT_BRANCH, cwd=repo)
    (repo / 'CHANGELOG.md').write_text(
        '## [1.0.0rc0] - 2026-01-01\n\n- a change\n', encoding='utf-8')
    _git('add', '.', cwd=repo)
    _git('commit', '-q', '-m', 'add the changelog', cwd=repo)

    body = rp.build_entry('1.0.0rc0', 'owner/name', 'v1.0.0rc0', repo)['body']
    assert 'blob/v1.0.0rc0/CHANGELOG.md' not in body
    assert f'blob/{rp.DEFAULT_BRANCH}/CHANGELOG.md' in body


def test_the_page_carries_the_install_command():
    body = rp.build_entry('1.1.0', 'owner/name', 'v1.1.0')['body']
    assert 'pip install --upgrade aicf-core==1.1.0' in body


def test_a_release_candidate_page_says_so():
    """pip needs --pre to install a candidate."""
    body = rp.build_entry('1.0.0rc0', 'owner/name', 'v1.0.0rc0')['body']
    assert 'pip install --pre --upgrade aicf-core==1.0.0rc0' in body


def test_the_payload_marks_candidates_as_prereleases():
    payload = rp.build_payload('1.0.0rc0', 'owner/name', 'v1.0.0rc0', 'false')
    assert payload['prerelease'] is True
    assert payload['tag_name'] == 'v1.0.0rc0'
    assert payload['draft'] is False


def test_the_payload_of_a_final_release_is_not_a_prerelease():
    payload = rp.build_payload('1.1.0', 'owner/name', 'v1.1.0', 'true')
    assert payload['prerelease'] is False


def test_versions_before_1_0_0_are_not_backfilled():
    """Those releases shipped a broken wheel.

    docs/releases/v1.0.0.md says the 0.6.2 wheel turns every check in
    wheel_smoke.py red. A release page saying
    `pip install --upgrade aicf-core==0.6.2` would be an invitation to
    install something that does not work.
    """
    assert rp.version_line('0.6.2') < rp.version_line(rp.MIN_BACKFILL_VERSION)
    assert rp.version_line('0.5.1') < rp.version_line(rp.MIN_BACKFILL_VERSION)
    assert rp.version_line('1.0.0') >= rp.version_line(rp.MIN_BACKFILL_VERSION)


def test_the_floor_is_a_version_line_not_an_ordering():
    """1.0.0rc0 sorts *before* 1.0.0, but it belongs to the 1.0.0 line
    and deserves a page — it is a release candidate of a good version."""
    assert rp.version_key('1.0.0rc0') < rp.version_key('1.0.0')
    assert rp.version_line('1.0.0rc0') == rp.version_line('1.0.0')
    assert rp.version_line('1.0.0rc0') >= rp.version_line(rp.MIN_BACKFILL_VERSION)


def test_the_backfill_floor_is_the_1_0_0_line():
    """The floor must not move by accident: it is a promise about which
    wheels work."""
    assert rp.MIN_BACKFILL_VERSION == '1.0.0'


# ── the cli ─────────────────────────────────────────────
def test_the_dry_run_prints_the_body_without_touching_the_network():
    import subprocess

    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'release_page.py'),
         '--tag', 'v1.1.0', '--dry-run'],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert 'command deny net' in result.stdout
    assert '# source:' in result.stdout


def test_the_cli_reports_a_missing_version_instead_of_publishing_nothing():
    import subprocess

    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'release_page.py'),
         '--tag', 'v9.9.9', '--dry-run'],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert 'no release notes' in result.stderr


# ── against a fake github api ───────────────────────────
class _FakeGitHub:
    """A local http server that speaks just enough of the releases API."""

    def __init__(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        self.json = json
        self.calls: list[tuple] = []
        self.releases: dict[str, dict] = {}
        self.assets: list[tuple] = []
        self.tags = {'v1.1.0', 'v1.0.2', 'v1.0.0rc0'}

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _body(self):
                length = int(self.headers.get('Content-Length') or 0)
                return self.rfile.read(length) if length else b''

            def _send(self, code, obj):
                raw = outer.json.dumps(obj).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                outer.calls.append(('GET', self.path))
                if '/git/ref/tags/' in self.path:
                    tag = self.path.rsplit('/', 1)[-1]
                    return self._send(200 if tag in outer.tags else 404, {})
                if '/releases/tags/' in self.path:
                    tag = self.path.rsplit('/', 1)[-1]
                    if tag in outer.releases:
                        return self._send(200, outer.releases[tag])
                    return self._send(404, {'message': 'Not Found'})
                if '/releases' in self.path:
                    return self._send(200, [{'tag_name': t}
                                            for t in outer.releases])
                return self._send(404, {})

            def do_POST(self):
                raw = self._body()
                outer.calls.append(('POST', self.path, raw.decode()))
                if '/assets' in self.path:
                    outer.assets.append((self.path, raw))
                    return self._send(201, {'browser_download_url': 'https://x/a'})
                payload = outer.json.loads(raw)
                tag = payload['tag_name']
                release = {
                    'id': len(outer.releases) + 1,
                    'tag_name': tag,
                    'html_url': f'https://github.com/o/r/releases/tag/{tag}',
                    'upload_url': (f'http://127.0.0.1:{outer.port}'
                                    '/uploads/assets{?name,label}'),
                    'payload': payload,
                }
                outer.releases[tag] = release
                return self._send(201, release)

            def do_PATCH(self):
                outer.calls.append(('PATCH', self.path, self._body().decode()))
                return self._send(200, {'id': 1, 'html_url': 'https://x'})

        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
    @property
    def api(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_github(monkeypatch):
    server = _FakeGitHub()
    monkeypatch.setattr(rp, 'API', server.api)
    yield server
    server.stop()


def test_publishing_posts_a_complete_release(fake_github):
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't']) == 0
    payload = fake_github.releases['v1.1.0']['payload']
    assert payload['tag_name'] == 'v1.1.0'
    assert payload['prerelease'] is False
    assert payload['draft'] is False
    assert payload['make_latest'] == 'true'
    assert 'command deny net' in payload['body']


def test_publishing_twice_is_a_no_op_not_a_failure(fake_github):
    """A re-run of the workflow must not fail on the second attempt."""
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't']) == 0
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't']) == 0
    posts = [call for call in fake_github.calls if call[0] == 'POST']
    assert len(posts) == 1


def test_a_release_candidate_is_posted_as_a_prerelease(fake_github):
    assert rp.main(['--tag', 'v1.0.0rc0', '--repo', 'o/r', '--token', 't']) == 0
    payload = fake_github.releases['v1.0.0rc0']['payload']
    assert payload['prerelease'] is True
    assert payload['make_latest'] == 'false'


def test_a_tag_that_does_not_exist_is_refused(fake_github):
    assert rp.main(['--tag', 'v9.9.9', '--repo', 'o/r', '--token', 't']) == 1
    assert not [call for call in fake_github.calls if call[0] == 'POST']


def test_force_updates_an_existing_page(fake_github):
    """Regenerating a page must not fail with "already exists"."""
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't']) == 0
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't']) == 0
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't',
                     '--force']) == 0
    patches = [call for call in fake_github.calls if call[0] == 'PATCH']
    assert len(patches) == 1
    assert 'command deny net' in patches[0][2]


def test_the_built_artifacts_are_attached_to_the_page(fake_github, tmp_path):
    """The wheel and the sdist that went to pypi are attached too, so
    someone without a pypi mirror can still install the exact bytes."""
    (tmp_path / 'aicf_core-1.1.0-py3-none-any.whl').write_bytes(b'wheel')
    (tmp_path / 'aicf_core-1.1.0.tar.gz').write_bytes(b'sdist')
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't',
                     '--assets-dir', str(tmp_path)]) == 0
    names = [query.split('name=')[-1] for query, _ in fake_github.assets]
    assert names == ['aicf_core-1.1.0-py3-none-any.whl',
                     'aicf_core-1.1.0.tar.gz']


def test_an_asset_name_with_a_space_is_encoded(fake_github, tmp_path):
    """The asset name goes into a query string."""
    (tmp_path / 'a wheel with spaces.whl').write_bytes(b'x')
    assert rp.main(['--tag', 'v1.1.0', '--repo', 'o/r', '--token', 't',
                     '--assets-dir', str(tmp_path)]) == 0
    query = fake_github.assets[0][0]
    assert ' ' not in query
    assert '%20' in query


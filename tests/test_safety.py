import os
import sys

import pytest

from local_agent_mcp.safety import (
    PathEscapeError,
    command_allowed,
    is_protected_secret_path,
    normalize_working_dir,
    parse_and_validate_command,
    resolve_within,
)


# ---------------------------------------------------------------------------
# normalize_working_dir & resolve_within
# ---------------------------------------------------------------------------


def test_normalize_working_dir_resolves_real_dir_and_expands_tilde(tmp_path, monkeypatch):
    home = tmp_path / "fake_home"
    proj = home / "project"
    proj.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))

    resolved = normalize_working_dir("~/project")
    assert resolved == os.path.realpath(str(proj))


def test_normalize_working_dir_rejects_empty_nul_missing_and_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    regular_file = tmp_path / "file.txt"
    regular_file.write_text("hi")

    for bad in ("", "   ", f"{tmp_path}\x00evil", str(tmp_path / "missing"), "~/missing_dir", str(regular_file)):
        with pytest.raises(PathEscapeError):
            normalize_working_dir(bad)

    assert not (tmp_path / "~").exists()


def test_resolve_within_allows_child(tmp_path):
    target = resolve_within(str(tmp_path), "sub/file.txt")
    assert target.startswith(os.path.realpath(str(tmp_path)))


def test_resolve_within_rejects_parent_escape(tmp_path):
    with pytest.raises(PathEscapeError):
        resolve_within(str(tmp_path), "../outside.txt")


def test_resolve_within_rejects_absolute_outside(tmp_path):
    with pytest.raises(PathEscapeError):
        resolve_within(str(tmp_path), "/etc/hosts")


def test_resolve_within_rejects_nul_and_escaping_symlink(tmp_path):
    wd = tmp_path / "workspace"
    wd.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (wd / "escape_link").symlink_to(outside)

    with pytest.raises(PathEscapeError):
        resolve_within(str(wd), "escape_link")

    with pytest.raises(PathEscapeError):
        resolve_within(str(wd), "sub\x00/file.txt")


# ---------------------------------------------------------------------------
# is_protected_secret_path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        ".env",
        ".ENV",
        ".env.local",
        ".env.production",
        "nested/dir/.env",
        "nested/dir/.env.staging",
        ".npmrc",
        "sub/.pypirc",
        ".netrc",
        "certs/server.pem",
        "keys/AuthKey_ABC123.p8",
        "tls/private.key",
        "certs/client.pfx",
        "certs/client.p12",
        "id_rsa",
        "id_rsa.pub",
        ".ssh/id_ed25519",
        ".ssh/id_ed25519.pub",
        ".ssh/id_ed25519_sk",
        ".ssh/id_ecdsa",
        ".ssh/id_dsa",
        "keys/backup.agekey",
        "age-secret-key.txt",
    ],
)
def test_is_protected_secret_path_blocks_sensitive_files(rel_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DOTENV_ACCESS", raising=False)
    assert is_protected_secret_path(rel_path) is True


@pytest.mark.parametrize(
    "rel_path",
    [
        ".env.example",
        ".env.sample",
        ".env.template",
        "config/.env.example",
        "src/app.py",
        "README.md",
        "monkey.py",
        "id_generator.py",
    ],
)
def test_is_protected_secret_path_allows_templates_and_normal_files(rel_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DOTENV_ACCESS", raising=False)
    assert is_protected_secret_path(rel_path) is False


@pytest.mark.parametrize("truthy", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_is_protected_secret_path_honors_allow_dotenv_access_override(truthy, monkeypatch):
    monkeypatch.setenv("ALLOW_DOTENV_ACCESS", truthy)
    assert is_protected_secret_path(".env") is False
    assert is_protected_secret_path("certs/server.pem") is False


def test_is_protected_secret_path_ignores_falsy_override(monkeypatch):
    monkeypatch.setenv("ALLOW_DOTENV_ACCESS", "false")
    assert is_protected_secret_path(".env") is True


# ---------------------------------------------------------------------------
# parse_and_validate_command & command_allowed
# ---------------------------------------------------------------------------


def test_command_allowed_prefix_glob():
    assert command_allowed("pytest -q", ["pytest*"]) is True
    assert command_allowed("go build ./...", ["go build*"]) is True


def test_parse_and_validate_command_quoted_executable():
    py = sys.executable
    argv = parse_and_validate_command(
        f'"{py}" -m pytest -q',
        [f'"{py}"*'],
    )
    assert argv == [py, "-m", "pytest", "-q"]


def test_parse_and_validate_command_allows_quoted_metacharacters_as_literal_args():
    argv = parse_and_validate_command(
        'pytest -k "test_one or test_two" tests/test_a.py::test_b',
        ["pytest*"],
    )
    assert argv == ["pytest", "-k", "test_one or test_two", "tests/test_a.py::test_b"]


def test_command_allowed_rejects_unlisted():
    assert command_allowed("rm -rf /", ["pytest*"]) is False


def test_command_allowed_empty_list_denies_all():
    assert command_allowed("pytest", []) is False
    assert command_allowed("", ["pytest*"]) is False
    assert command_allowed("   ", ["pytest*"]) is False


@pytest.mark.parametrize(
    "bad_pattern",
    [
        "*",
        "***",
        "?*",
        "[! ]*",
        "[a-z]*",
        "*pytest*",
        '""*',
        "''*",
        "/*",
        "/usr/bin/*",
        "---*",
    ],
)
def test_command_allowed_rejects_unbounded_and_wildcard_binary_patterns(bad_pattern):
    assert command_allowed("pytest -q", [bad_pattern]) is False
    with pytest.raises(ValueError):
        parse_and_validate_command("pytest -q", [bad_pattern])


def test_command_allowed_rejects_slash_traversal_on_bare_binary_pattern():
    assert command_allowed("pytest/../../bin/sh", ["pytest*"]) is False


@pytest.mark.parametrize(
    "injected_cmd",
    [
        "pytest && rm -rf /",
        "pytest; id",
        "pytest || true",
        "pytest | cat",
        "pytest |& cat",
        "pytest &",
        "pytest > out.txt",
        "pytest >> out.txt",
        "pytest 2>&1",
        "pytest < in.txt",
        "pytest << EOF",
        "(pytest)",
        "pytest;(id)",
        "pytest `id`",
        'pytest "`id`"',
        "pytest $(id)",
        'pytest "$(id)"',
        "pytest ${HOME}",
        'pytest "${HOME}"',
        "pytest\nid",
        "pytest -q\n",
        "pytest\rid",
        "pytest\x00id",
        "pytest # && rm -rf /",
        'pytest "unbalanced',
        "pytest 'unbalanced",
        "pytest \\",
    ],
)
def test_command_allowed_rejects_shell_chaining_expansion_and_control_chars(injected_cmd):
    assert command_allowed(injected_cmd, ["pytest*"]) is False
    with pytest.raises(ValueError):
        parse_and_validate_command(injected_cmd, ["pytest*"])


@pytest.mark.parametrize(
    "ro_denied_cmd,allow",
    [
        ("rm -f foo.txt", ["rm*"]),
        ("/bin/rm -f foo.txt", ["/bin/rm*"]),
        ("mv a b", ["mv*"]),
        ("cp a b", ["cp*"]),
        ("mkdir newdir", ["mkdir*"]),
        ("touch a.txt", ["touch*"]),
        ("tee out.txt", ["tee*"]),
        ("chmod +x a.sh", ["chmod*"]),
        ("ln -s a b", ["ln*"]),
        ("patch -p1", ["patch*"]),
        ("sh -c 'ls'", ["sh*"]),
        ("/bin/bash -c 'ls'", ["/bin/bash*"]),
        ("zsh -c 'ls'", ["zsh*"]),
        ("osascript -e 'beep'", ["osascript*"]),
        ("launchctl list", ["launchctl*"]),
        ("sudo ls", ["sudo*"]),
        ("xargs rm", ["xargs*"]),
        ("find . -delete", ["find*"]),
        ("find . -name '*.py'", ["find*"]),
        ("python3 -c 'print(1)'", ["python*"]),
        ("python3 -Ic 'print(1)'", ["python*"]),
        ("pypy3 -c 'print(1)'", ["pypy*"]),
        ("ruby -c app.rb", ["ruby*"]),
        ("ruby -e 'puts 1'", ["ruby*"]),
        ("node -e 'console.log(1)'", ["node*"]),
        ("node --eval 'console.log(1)'", ["node*"]),
        ("node -p 'console.log(1)'", ["node*"]),
        ("node -p\"1\"", ["node*"]),
        ("node -pe '1'", ["node*"]),
        ("deno --eval '1'", ["deno*"]),
        ("deno eval '1'", ["deno*"]),
        ("deno -q eval '1'", ["deno*"]),
        ("deno repl", ["deno*"]),
        ("bun -e '1'", ["bun*"]),
        ("bun -p '1'", ["bun*"]),
        ("awk 'BEGIN { system(\"id\") }'", ["awk*"]),
        ("nice rm a.txt", ["nice*"]),
        ("timeout 5 rm a.txt", ["timeout*"]),
        ("arch -arm64 sh -c 'ls'", ["arch*"]),
        ("perl -e 'unlink \"a\"'", ["perl*"]),
        ("perl -pi -e 's/a/b/' file.txt", ["perl*"]),
        ("sed -i '' 's/a/b/' file.txt", ["sed*"]),
        ("sed -i.bak 's/a/b/' file.txt", ["sed*"]),
        ("sed --in-place 's/a/b/' file.txt", ["sed*"]),
        ("git reset --hard", ["git*"]),
        ("git checkout -b feat", ["git*"]),
        ("git clean -fd", ["git*"]),
        ("git -c core.pager=sh status", ["git*"]),
        ("git diff --output=stolen.patch", ["git*"]),
        ("git branch -D feat", ["git*"]),
        ("git branch -df feat", ["git*"]),
        ("git branch new-branch", ["git*"]),
        ("git branch new-branch HEAD~1", ["git*"]),
        ("git tag v1.0.0", ["git*"]),
        ("git tag -am 'rel' v1.0.0", ["git*"]),
        ("git tag -d v1.0.0", ["git*"]),
    ],
)
def test_read_only_mode_blocks_mutating_and_interpreter_eval_commands(ro_denied_cmd, allow):
    assert command_allowed(ro_denied_cmd, allow, read_only=True) is False
    with pytest.raises(ValueError):
        parse_and_validate_command(ro_denied_cmd, allow, read_only=True)


@pytest.mark.parametrize(
    "ro_ok_cmd,allow",
    [
        ("pytest -q tests/test_safety.py", ["pytest*"]),
        ("python3 -m pytest -q", ["python3*"]),
        ("git status -sb", ["git*"]),
        ("git -C subdir diff HEAD~1", ["git*"]),
        ("git log -n 5 --oneline", ["git*"]),
        ("git rev-parse HEAD", ["git*"]),
        ("git branch --show-current", ["git*"]),
        ("git branch -a", ["git*"]),
        ("git branch -l 'feat/*'", ["git*"]),
        ("git branch --merged HEAD", ["git*"]),
        ("git branch --contains", ["git*"]),
        ("git branch --no-contains", ["git*"]),
        ("git tag", ["git*"]),
        ("git tag -l 'v1.*'", ["git*"]),
        ("git tag --points-at", ["git*"]),
        ("git tag --points-at HEAD", ["git*"]),
        ("git ls-files", ["git*"]),
        ("deno test -q", ["deno*"]),
    ],
)
def test_read_only_mode_allows_safe_inspection_commands(ro_ok_cmd, allow):
    assert command_allowed(ro_ok_cmd, allow, read_only=True) is True
    argv = parse_and_validate_command(ro_ok_cmd, allow, read_only=True)
    assert len(argv) >= 1

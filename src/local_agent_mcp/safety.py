import fnmatch
import os
import shlex
from typing import Optional


class PathEscapeError(Exception):
    """Raised when a path resolves outside the allowed working directory or is invalid."""


_SAFE_DOTENV_NAMES = frozenset({
    ".env.example",
    ".env.sample",
    ".env.template",
})

_EXACT_SECRET_NAMES = frozenset({
    ".npmrc",
    ".pypirc",
    ".netrc",
})

_SECRET_SUFFIXES = (
    ".pem",
    ".p8",
    ".key",
    ".pfx",
    ".p12",
    ".agekey",
)

_SECRET_PREFIXES = (
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "age-secret-key",
)

_SHELL_PUNCTUATION_CHARS = frozenset("();<>|&")

_READ_ONLY_DENIED_BINARIES = frozenset({
    "rm",
    "rmdir",
    "unlink",
    "mv",
    "cp",
    "dd",
    "truncate",
    "chmod",
    "chown",
    "chgrp",
    "ln",
    "mkdir",
    "touch",
    "tee",
    "install",
    "patch",
    "sh",
    "bash",
    "zsh",
    "dash",
    "ksh",
    "fish",
    "csh",
    "tcsh",
    "osascript",
    "launchctl",
    "sudo",
    "su",
    "doas",
    "chroot",
    "nohup",
    "nice",
    "timeout",
    "caffeinate",
    "arch",
    "script",
    "awk",
    "gawk",
    "nawk",
    "mawk",
    "xargs",
    "find",
})

_READ_ONLY_GIT_SUBCOMMANDS = frozenset({
    "status",
    "diff",
    "log",
    "show",
    "rev-parse",
    "branch",
    "tag",
    "grep",
    "ls-files",
    "blame",
    "shortlog",
})

_GIT_OPTS_WITH_VALUE = frozenset({
    "-C",
    "--git-dir",
    "--work-tree",
    "--namespace",
    "--super-prefix",
})


def normalize_working_dir(working_dir: str) -> str:
    """Expand `~`, resolve symlinks, and verify `working_dir` is an existing directory."""
    if not isinstance(working_dir, str) or not working_dir or not working_dir.strip():
        raise PathEscapeError("working_dir must be a non-empty directory path")
    if "\x00" in working_dir:
        raise PathEscapeError("working_dir must not contain NUL bytes")

    expanded = os.path.expanduser(working_dir)
    if working_dir.startswith("~") and expanded.startswith("~"):
        raise PathEscapeError(f"Cannot expand home directory in {working_dir!r}")

    base = os.path.realpath(expanded)
    if not os.path.isdir(base):
        raise PathEscapeError(
            f"Working directory does not exist or is not a directory: {working_dir!r}"
        )
    return base


def resolve_within(working_dir: str, path: str) -> str:
    """Resolve `path` relative to `working_dir` and ensure it stays inside it.

    Resolves symlinks and `..` before checking. Raises PathEscapeError on escape
    or invalid working directory / NUL bytes.
    """
    if not isinstance(path, str) or "\x00" in path:
        raise PathEscapeError("path must be a string without NUL bytes")

    base = normalize_working_dir(working_dir)
    candidate = os.path.realpath(os.path.join(base, path))
    try:
        common = os.path.commonpath([base, candidate])
    except ValueError as exc:
        raise PathEscapeError(f"{path!r} resolves outside {working_dir!r}") from exc
    if common != base:
        raise PathEscapeError(f"{path!r} resolves outside {working_dir!r}")
    return candidate


def is_protected_secret_path(rel_path: str) -> bool:
    """Return True if any path component matches protected credential/secret patterns."""
    if os.environ.get("ALLOW_DOTENV_ACCESS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False

    if not isinstance(rel_path, str) or not rel_path:
        return False

    normalized = rel_path.replace("\\", "/")
    for part in normalized.split("/"):
        if not part or part in {".", ".."}:
            continue
        low = part.lower()
        if low in _SAFE_DOTENV_NAMES:
            continue
        if low == ".env" or low.startswith(".env."):
            return True
        if low in _EXACT_SECRET_NAMES:
            return True
        if low.endswith(_SECRET_SUFFIXES):
            return True
        if low.startswith(_SECRET_PREFIXES):
            return True
    return False


def _extract_valid_pattern_binary(pattern: str) -> Optional[str]:
    stripped = pattern.strip()
    if not stripped:
        return None
    try:
        tokens = shlex.split(stripped, posix=True)
    except ValueError:
        return None
    if not tokens:
        return None

    first = tokens[0]
    base = os.path.basename(first) if ("/" in first or "\\" in first) else first
    for tok in (first, base):
        if not tok:
            return None
        if tok[0] in {"*", "?", "["}:
            return None
        if not any(ch.isalnum() for ch in tok):
            return None
    return first


def _pattern_variants(pattern: str) -> list[str]:
    variants = [pattern]
    if pattern and pattern[0] in {'"', "'"}:
        quote_char = pattern[0]
        end_idx = pattern.find(quote_char, 1)
        if end_idx > 1:
            exe_part = pattern[1:end_idx]
            rest = pattern[end_idx + 1 :]
            if " " not in exe_part and "\t" not in exe_part:
                variants.append(f"{exe_part}{rest}")
            elif "'" not in exe_part:
                variants.append(f"'{exe_part}'{rest}")
    return variants


def _validate_read_only_git_branch(sub_args: list[str]) -> None:
    denied_long = {
        "--delete",
        "--move",
        "--copy",
        "--force",
        "--set-upstream-to",
        "--unset-upstream",
        "--edit-description",
        "--track",
        "--create-reflog",
    }
    denied_short_chars = frozenset("dDmMcCufFt")
    value_opts = {"--sort", "--format"}
    opt_value_opts = {"--merged", "--no-merged", "--contains", "--no-contains", "--points-at"}

    list_mode = False
    positional: list[str] = []
    i = 0
    while i < len(sub_args):
        tok = sub_args[i]
        if tok == "--":
            positional.extend(sub_args[i + 1 :])
            break
        if tok in denied_long or tok.startswith(("--set-upstream-to=", "--track=")):
            raise ValueError(f"git branch flag {tok!r} is denied in read-only mode")
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            short = tok[1:]
            if any(ch in denied_short_chars for ch in short):
                raise ValueError(f"git branch flag {tok!r} is denied in read-only mode")
            if "l" in short:
                list_mode = True
            i += 1
            continue
        if tok == "--list":
            list_mode = True
            i += 1
            continue
        if tok in value_opts:
            if i + 1 >= len(sub_args):
                raise ValueError(f"git branch option {tok!r} is missing its argument")
            i += 2
            continue
        if tok in opt_value_opts:
            if i + 1 < len(sub_args) and not sub_args[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positional.append(tok)
        i += 1

    if positional and not list_mode:
        raise ValueError(
            f"git branch creation ({positional[0]!r}) is denied in read-only mode"
        )


def _validate_read_only_git_tag(sub_args: list[str]) -> None:
    denied_long = {
        "--delete",
        "--force",
        "--annotate",
        "--sign",
        "--local-user",
        "--message",
        "--file",
        "--cleanup",
        "--create-reflog",
        "--edit",
        "--no-sign",
    }
    denied_short_chars = frozenset("dfasumeF")
    value_opts = {"--sort", "--format"}
    opt_value_opts = {"--merged", "--no-merged", "--contains", "--no-contains", "--points-at"}

    inspect_mode = False
    positional: list[str] = []
    i = 0
    while i < len(sub_args):
        tok = sub_args[i]
        if tok == "--":
            positional.extend(sub_args[i + 1 :])
            break
        if tok in denied_long or tok.startswith(
            ("--local-user=", "--message=", "--file=", "--cleanup=")
        ):
            raise ValueError(f"git tag flag {tok!r} is denied in read-only mode")
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            short = tok[1:]
            if any(ch in denied_short_chars for ch in short):
                raise ValueError(f"git tag flag {tok!r} is denied in read-only mode")
            if "l" in short or "v" in short:
                inspect_mode = True
            if tok == "-n" and i + 1 < len(sub_args) and sub_args[i + 1].isdigit():
                i += 2
                continue
            i += 1
            continue
        if tok in {"--list", "--verify"}:
            inspect_mode = True
            i += 1
            continue
        if tok in value_opts:
            if i + 1 >= len(sub_args):
                raise ValueError(f"git tag option {tok!r} is missing its argument")
            i += 2
            continue
        if tok in opt_value_opts:
            if i + 1 < len(sub_args) and not sub_args[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positional.append(tok)
        i += 1

    if positional and not inspect_mode:
        raise ValueError(
            f"git tag creation ({positional[0]!r}) is denied in read-only mode"
        )


def _validate_read_only_argv(argv: list[str]) -> None:
    prog = os.path.basename(argv[0]).lower()
    if prog.endswith(".exe"):
        prog = prog[:-4]

    if prog in _READ_ONLY_DENIED_BINARIES:
        raise ValueError(f"Binary {prog!r} is denied in read-only mode")

    if prog == "env" and len(argv) > 1:
        raise ValueError("Wrapped command execution via 'env' is denied in read-only mode")

    args = argv[1:]

    if prog.startswith(("python", "pypy", "ruby")):
        for arg in args:
            if arg == "-c" or arg.startswith("-c"):
                raise ValueError(f"Inline code flag '-c' on {prog!r} is denied in read-only mode")
            if (
                arg.startswith("-")
                and not arg.startswith("--")
                and not arg.startswith(("-W", "-X"))
                and "c" in arg[1:]
            ):
                raise ValueError(f"Inline code flag '-c' on {prog!r} is denied in read-only mode")

    if prog in {"node", "nodejs", "perl", "deno", "bun"} or prog.startswith("ruby"):
        if prog == "deno":
            for arg in args:
                if arg == "--":
                    break
                if arg.startswith("-"):
                    continue
                if arg in {"eval", "repl", "install", "uninstall", "upgrade", "compile"}:
                    raise ValueError(f"'deno {arg}' is denied in read-only mode")
                break
        for arg in args:
            if arg in {"-e", "-E", "--eval", "-p", "--print"} or arg.startswith(
                ("-e", "-p", "--eval=", "--print=")
            ):
                raise ValueError(
                    f"Inline evaluation flag {arg!r} on {prog!r} is denied in read-only mode"
                )
            if (
                (prog in {"node", "nodejs", "bun", "perl"} or prog.startswith("ruby"))
                and arg.startswith("-")
                and not arg.startswith("--")
            ):
                short_flags = arg[1:]
                if (
                    "e" in short_flags
                    or "E" in short_flags
                    or (prog in {"node", "nodejs", "bun"} and "p" in short_flags)
                ):
                    raise ValueError(
                        f"Inline evaluation flag {arg!r} on {prog!r} is denied in read-only mode"
                    )

    if prog in {"sed", "gsed", "perl"} or prog.startswith("ruby"):
        for arg in args:
            if arg in {"-i", "--in-place"} or arg.startswith(("-i", "--in-place=")):
                raise ValueError(
                    f"In-place mutation flag {arg!r} on {prog!r} is denied in read-only mode"
                )
            if arg.startswith("-") and not arg.startswith("--") and "i" in arg[1:]:
                raise ValueError(
                    f"In-place mutation flag {arg!r} on {prog!r} is denied in read-only mode"
                )

    if prog == "git":
        idx = 0
        subcmd: Optional[str] = None
        while idx < len(args):
            tok = args[idx]
            if (
                tok == "-c"
                or tok.startswith("-c")
                or tok == "--config-env"
                or tok.startswith("--config-env=")
                or tok == "--exec-path"
                or tok.startswith("--exec-path=")
            ):
                raise ValueError(f"git option {tok!r} is denied in read-only mode")
            if tok in _GIT_OPTS_WITH_VALUE:
                if idx + 1 >= len(args):
                    raise ValueError(f"git option {tok!r} is missing its argument")
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            subcmd = tok
            idx += 1
            break

        if not subcmd or subcmd not in _READ_ONLY_GIT_SUBCOMMANDS:
            raise ValueError(
                f"git subcommand {subcmd!r} is not allowed in read-only mode"
            )

        sub_args = args[idx:]
        for rest_arg in sub_args:
            if (
                rest_arg == "--output"
                or rest_arg.startswith("--output=")
                or rest_arg == "--ext-diff"
            ):
                raise ValueError(f"git option {rest_arg!r} is denied in read-only mode")

        if subcmd == "branch":
            _validate_read_only_git_branch(sub_args)
        elif subcmd == "tag":
            _validate_read_only_git_tag(sub_args)


def parse_and_validate_command(
    command: str,
    allowlist: list[str],
    *,
    read_only: bool = False,
) -> list[str]:
    """Parse a single shell-free command into argv and validate against `allowlist`.

    Raises ValueError with an explanatory message if the command contains shell
    chaining/redirection/expansion, malformed quoting, fails allowlist matching,
    or violates `read_only` safety rules.
    """
    if not isinstance(command, str):
        raise ValueError("Command must be a string")
    if "\x00" in command:
        raise ValueError("Command must not contain NUL bytes")
    if "\n" in command or "\r" in command:
        raise ValueError("Command must not contain newline characters")
    if "`" in command:
        raise ValueError("Command substitution via backticks is not allowed")
    if "$(" in command or "${" in command:
        raise ValueError("Shell expansion ($() or ${}) is not allowed")

    cmd = command.strip()
    if not cmd:
        raise ValueError("Command must not be empty")
    if not allowlist:
        raise ValueError("Command allowlist is empty")

    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lexer.whitespace_split = False
    lexer.commenters = ""
    try:
        punct_tokens = list(lexer)
    except ValueError as exc:
        raise ValueError(f"Invalid command syntax: {exc}") from exc

    for tok in punct_tokens:
        if tok and set(tok) <= _SHELL_PUNCTUATION_CHARS:
            raise ValueError(
                f"Unquoted shell operator {tok!r} is not allowed; pass a single command"
            )

    try:
        argv = shlex.split(cmd, posix=True)
    except ValueError as exc:
        raise ValueError(f"Invalid command syntax: {exc}") from exc

    if not argv:
        raise ValueError("Command produced empty argv")

    normalized_cmd = shlex.join(argv)
    has_valid_pattern = False
    matched = False

    for raw_pattern in allowlist:
        if not isinstance(raw_pattern, str):
            continue
        pat = raw_pattern.strip()
        first_tok = _extract_valid_pattern_binary(pat)
        if first_tok is None:
            continue
        has_valid_pattern = True

        if "/" not in first_tok and "/" in argv[0]:
            continue
        if "\\" not in first_tok and "\\" in argv[0]:
            continue
        if not fnmatch.fnmatchcase(argv[0], first_tok):
            continue

        if any(
            fnmatch.fnmatchcase(cmd, variant)
            or fnmatch.fnmatchcase(normalized_cmd, variant)
            for variant in _pattern_variants(pat)
        ):
            matched = True
            break

    if not has_valid_pattern:
        raise ValueError("Allowlist contains no valid command patterns")
    if not matched:
        raise ValueError(f"Command {cmd!r} does not match allowlist")

    if read_only:
        _validate_read_only_argv(argv)

    return argv


def command_allowed(
    command: str,
    allowlist: list[str],
    *,
    read_only: bool = False,
) -> bool:
    """Return True if `command` passes shell-free parsing and `allowlist` validation."""
    try:
        parse_and_validate_command(command, allowlist, read_only=read_only)
    except ValueError:
        return False
    return True

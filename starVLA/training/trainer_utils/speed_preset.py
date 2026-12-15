"""Opt-in speed preset loader for StarVLA training.

Modeled on OpenWAM's literal KEY=VALUE preset loader:
- Completely disabled (no-op) by default so all upstream StarVLA commands and
  YAML configurations execute unmodified unless explicitly opted in.
- Opt in via `--speed_preset presets/fast.env` or `STARVLA_PRESET=presets/fast.env`.
- Explicitly set `--speed_preset null` (or `none` / `off`) to disable even when
  `STARVLA_PRESET` is exported in the parent shell.
- Never executes shell syntax; validates the entire preset file before modifying
  `os.environ`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, MutableMapping, Optional, Sequence

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DISABLE_TOKENS = frozenset({"", "null", "none", "off", "false", "0"})


def read_speed_preset(path: Path) -> dict[str, str]:
    """Read literal KEY=VALUE assignments from a `.env` preset file.

    Blank lines and `#`-prefixed comments are ignored. Matching outer quotes
    (`"..."` or `'...'`) are stripped without shell expansion. The complete file
    is validated before returning.
    """
    settings: dict[str, str] = {}
    text = path.read_text(encoding="utf-8")
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        if "\x00" in raw_line:
            raise ValueError(f"Invalid speed preset {path}:{line_number}: NUL byte is not allowed")
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or not _KEY_RE.fullmatch(key):
            raise ValueError(
                f"Invalid speed preset {path}:{line_number}: expected KEY=VALUE "
                "with a valid environment variable name"
            )
        if value[:1] in ("'", '"'):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Invalid speed preset {path}:{line_number}: unmatched value quotes")
            value = value[1:-1]
        settings[key] = value
    return settings


def extract_preset_from_argv(argv: Sequence[str]) -> tuple[bool, Optional[str]]:
    """Return `(found, value)` for `--speed_preset` / `--speed-preset` in `argv`."""
    found = False
    selected: Optional[str] = None
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg in ("--speed_preset", "--speed-preset"):
            if i + 1 >= n:
                raise ValueError(f"{arg} requires a preset file path or 'null'")
            found = True
            selected = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--speed_preset="):
            found = True
            selected = arg.split("=", 1)[1]
            i += 1
            continue
        if arg.startswith("--speed-preset="):
            found = True
            selected = arg.split("=", 1)[1]
            i += 1
            continue
        i += 1
    return found, selected


def apply_speed_preset(
    preset: Optional[str],
    *,
    repo_root: Optional[Path] = None,
    environ: Optional[MutableMapping[str, str]] = None,
    overwrite: bool = False,
    quiet: bool = False,
) -> dict[str, str]:
    """Load `preset` into `environ` (default `os.environ`).

    When `preset` is `None` or a disable token (`null`, `none`, `off`, `false`, `0`),
    this function is a silent no-op so upstream default-OFF behavior is preserved.
    By default (`overwrite=False`), pre-existing environment variables take precedence
    so users can override individual switches (e.g. `OPT_DIT_BF16=0`).
    """
    env = os.environ if environ is None else environ
    if preset is None:
        return {}
    if not isinstance(preset, str):
        raise ValueError("speed_preset must be a file path string or None")
    token = preset.strip()
    if token.lower() in _DISABLE_TOKENS:
        return {}

    path = Path(token)
    if not path.is_absolute():
        base = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Speed preset file not found: {path}")

    settings = read_speed_preset(path)
    applied: dict[str, str] = {}
    for key, value in settings.items():
        if overwrite or key not in env:
            env[key] = value
            applied[key] = value
        else:
            applied[key] = env[key]

    if not quiet:
        is_main_rank = env.get("RANK", env.get("LOCAL_RANK", "0")) == "0"
        if is_main_rank:
            print(
                f"[StarVLA] Loaded speed preset: {path} "
                f"({len(settings)} switches; explicit shell env overrides preserved)",
                flush=True,
            )
    return applied


def apply_speed_preset_from_env_or_argv(
    argv: Sequence[str],
    *,
    repo_root: Optional[Path] = None,
    environ: Optional[MutableMapping[str, str]] = None,
    overwrite: bool = False,
    quiet: bool = False,
) -> dict[str, str]:
    """Resolve CLI `--speed_preset` > `STARVLA_PRESET` env > None (disabled)."""
    env: Mapping[str, str] = os.environ if environ is None else environ
    found_cli, cli_val = extract_preset_from_argv(argv)
    selected = cli_val if found_cli else env.get("STARVLA_PRESET")
    return apply_speed_preset(
        selected,
        repo_root=repo_root,
        environ=os.environ if environ is None else environ,
        overwrite=overwrite,
        quiet=quiet,
    )

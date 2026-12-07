"""Optionally run SAM 3 in a dedicated conda environment."""

from __future__ import annotations

import os
import subprocess
import sys

_DISPATCH_GUARD_ENV = "_BREPS_DISPATCHED_ENV"


def maybe_dispatch_to_env(model_name: str, script_path: str) -> None:
    """If *model_name* needs a different conda env than the current one,
    re-exec this script inside that env (via ``conda run``) and never
    return -- the parent process exits with the child's return code.

    No-op when the model runs fine in the current env, or when we are
    already the re-exec'd child (guarded by an env var so this can't loop).
    """
    env_name = os.environ.get("BREPS_SAM3_ENV") if model_name == "SAM3" else None
    if env_name is None:
        return

    if os.environ.get(_DISPATCH_GUARD_ENV) == env_name:
        # Already running inside the target env (re-exec'd child).
        return

    print(
        f"[env_dispatch] --model_name {model_name} requires conda env "
        f"'{env_name}'; re-launching "
        f"there ...",
        file=sys.stderr,
    )

    child_env = os.environ.copy()
    child_env[_DISPATCH_GUARD_ENV] = env_name

    cmd = ["conda", "run", "-n", env_name, "--no-capture-output",
           "python", script_path, *sys.argv[1:]]
    try:
        result = subprocess.run(cmd, env=child_env)
    except FileNotFoundError as e:
        raise SystemExit(
            f"[env_dispatch] could not find 'conda' on PATH to launch env "
            f"'{env_name}': {e}\n"
            f"Activate '{env_name}' manually and unset BREPS_SAM3_ENV to run SAM3 in it."
        )
    raise SystemExit(result.returncode)

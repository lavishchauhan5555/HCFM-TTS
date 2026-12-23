from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"prepare", "train"}:
        raise SystemExit("Usage: cli_entrypoint.py {prepare|train} [command options]")
    command = sys.argv.pop(1)
    if command == "prepare":
        from hcfm_tts.cli import prepare_main

        prepare_main()
    else:
        from hcfm_tts.cli import train_main

        train_main()


if __name__ == "__main__":
    main()

from pathlib import Path

from app.agent_runner import build_codex_command
from app.settings import Settings


def test_codex_command_uses_global_flags_before_exec() -> None:
    settings = Settings(_env_file=None)
    command = build_codex_command(
        settings,
        Path("/tmp/schema.json"),
        Path("/tmp/output.json"),
    )

    assert command[:5] == ["codex", "-a", "never", "-c", 'model_reasoning_effort="low"']
    assert "exec" in command
    assert command.index("-a") < command.index("exec")
    assert command[command.index("exec") + 1 : command.index("exec") + 3] == [
        "--cd",
        str(Path(__file__).resolve().parents[1]),
    ]
    assert "--sandbox" in command
    assert command[command.index("--sandbox") + 1] == "read-only"

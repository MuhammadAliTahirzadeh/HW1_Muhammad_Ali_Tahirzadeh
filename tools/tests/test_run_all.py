import os

from tools.run_all import _pid_alive


def test_current_process_is_recognized_and_invalid_ids_are_rejected() -> None:
    assert _pid_alive(os.getpid())
    assert not _pid_alive(0)
    assert not _pid_alive(-1)

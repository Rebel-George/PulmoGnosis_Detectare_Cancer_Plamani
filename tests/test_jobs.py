"""Background jobs for the notebook."""

import sys
import time

import pytest

from pulmognosis import jobs


def _wait_until_finished(name, logs, timeout=30):
    end = time.time() + timeout
    while jobs.is_running(name, logs) and time.time() < end:
        time.sleep(0.2)
    assert not jobs.is_running(name, logs), "job did not finish"


def test_a_job_runs_in_the_background_writes_a_log_and_can_be_inspected(tmp_path):
    logs = tmp_path / "logs"
    command = jobs.python_command("-c", "print('fold 1 done'); print('fold 2 done'); print('AUC 0.71')")
    assert jobs.start("demo", command, logs, cwd=tmp_path)
    _wait_until_finished("demo", logs)
    text = jobs.status("demo", logs, lines=5)
    assert text.startswith("demo: not running") and "AUC 0.71" in text and "$ " in (logs / "demo.log").read_text()
    only_folds = jobs.status("demo", logs, grep="fold 2")
    assert "fold 2 done" in only_folds and "fold 1 done" not in only_folds.split("--- last line")[0]  # only matching lines are shown
    assert only_folds.endswith("AUC 0.71")  # but the very last line of the log is always shown, so progress is visible


def test_a_running_job_is_not_started_twice(tmp_path):
    logs = tmp_path / "logs"
    assert jobs.start("slow", jobs.python_command("-c", "import time; time.sleep(5)"), logs)
    try:
        assert jobs.is_running("slow", logs)
        assert not jobs.start("slow", jobs.python_command("-c", "print('second copy')"), logs)  # refused
        assert "second copy" not in (logs / "slow.log").read_text()
    finally:
        _wait_until_finished("slow", logs, timeout=30)
    assert jobs.start("slow", jobs.python_command("-c", "print('again')"), logs)  # fine once it has finished
    _wait_until_finished("slow", logs)


def test_a_failing_job_leaves_its_error_in_the_log(tmp_path):
    logs = tmp_path / "logs"
    jobs.start("bad", jobs.python_command("-c", "raise SystemExit('no cubes found')"), logs)
    _wait_until_finished("bad", logs)
    assert "no cubes found" in jobs.status("bad", logs)


def test_status_of_a_job_that_never_ran():
    assert jobs.status("never", "/nonexistent/logs").startswith("never: not running")
    assert jobs.tail("/nonexistent/file.log") == "(no log yet)"


def test_foreground_run_returns_the_exit_code_and_can_show_only_the_end(tmp_path, capsys):
    code = jobs.run(jobs.python_command("-c", "[print(i) for i in range(50)]"), tail_lines=3)
    out = capsys.readouterr().out
    assert code == 0 and out.split() == ["47", "48", "49"]
    assert jobs.run(jobs.python_command("-c", "raise SystemExit(3)")) == 3 and "exit code 3" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="zombie handling is POSIX-specific")
def test_a_finished_child_is_not_reported_as_running(tmp_path):
    logs = tmp_path / "logs"
    jobs.start("quick", jobs.python_command("-c", "pass"), logs)
    time.sleep(1.0)  # finished, not waited for: a zombie until the parent collects it
    assert not jobs.is_running("quick", logs)

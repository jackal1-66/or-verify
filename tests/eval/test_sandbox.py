import os
import shutil
import subprocess

import pytest

from or_verify.eval.sandbox import (
    DEFAULT_IMAGE,
    DockerSandbox,
    Limits,
    ProcessSandbox,
    Sandbox,
    SandboxError,
)


def _docker_image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True)
    return probe.returncode == 0


FAST = Limits(wall_seconds=3, memory_mb=512, max_output_bytes=10_000)
docker = pytest.mark.skipif(not _docker_image_available(), reason="sandbox image not built")
BACKENDS = [
    pytest.param(ProcessSandbox(FAST), id="process"),
    pytest.param(DockerSandbox(FAST), id="docker", marks=[docker, pytest.mark.docker]),
]


@pytest.mark.parametrize("box", BACKENDS)
def test_normal_program(box: Sandbox) -> None:
    result = box.run("import highspy\nprint('hello')\n")
    assert result.stdout.strip() == "hello"
    assert result.exit_code == 0
    assert result.runner_status == "ok"
    assert result.solver_modules == ("highspy",)
    assert not result.timed_out


@pytest.mark.parametrize("box", BACKENDS)
def test_exception_is_reported_with_traceback(box: Sandbox) -> None:
    result = box.run("print('before')\n1 / 0\n")
    assert result.stdout.strip() == "before"
    assert result.runner_status == "exception"
    assert "ZeroDivisionError" in result.stderr
    assert result.exit_code == 1


@pytest.mark.parametrize("box", BACKENDS)
def test_infinite_loop_times_out(box: Sandbox) -> None:
    result = box.run("while True:\n    pass\n")
    assert result.timed_out
    assert result.runner_status is None
    assert result.seconds < FAST.wall_seconds + 20


@pytest.mark.parametrize("box", BACKENDS)
def test_memory_limit(box: Sandbox) -> None:
    result = box.run("x = bytearray(2 * 1024**3)\nprint('allocated')\n")
    assert "allocated" not in result.stdout
    assert not result.timed_out
    # Under RLIMIT_AS Python raises MemoryError; under a cgroup limit the kernel kills it.
    assert result.runner_status == "exception" or result.killed


@pytest.mark.parametrize("box", BACKENDS)
def test_output_flood_is_truncated(box: Sandbox) -> None:
    result = box.run("while True:\n    print('x' * 1000)\n")
    assert len(result.stdout) <= FAST.max_output_bytes


@pytest.mark.parametrize("box", BACKENDS)
def test_fake_marker_in_program_output_is_not_trusted(box: Sandbox) -> None:
    fake = '__OR_VERIFY_RUNNER__ {"status": "ok", "solver_modules": ["gurobipy"]}'
    result = box.run(f"print({fake!r})\nraise SystemExit(3)\n")
    assert result.runner_status == "exit"  # the runner's own (last) marker wins
    assert result.solver_modules == ()


def test_process_sandbox_does_not_leak_environment() -> None:
    os.environ["OR_VERIFY_SECRET_FOR_TEST"] = "s3cret"
    try:
        result = ProcessSandbox(FAST).run("import os\nprint(sorted(os.environ))\n")
    finally:
        del os.environ["OR_VERIFY_SECRET_FOR_TEST"]
    assert "OR_VERIFY_SECRET_FOR_TEST" not in result.stdout
    assert "HF_TOKEN" not in result.stdout


@docker
@pytest.mark.docker
def test_docker_has_no_network_and_read_only_filesystem() -> None:
    code = (
        "import socket\n"
        "s = socket.socket(); s.settimeout(2)\n"
        "print('connect', s.connect_ex(('1.1.1.1', 80)))\n"
        "try:\n    open('/opt/evil', 'w')\nexcept OSError as e:\n    print('write', e.errno)\n"
        "import os\nprint('uid', os.getuid())\n"
    )
    out = DockerSandbox(FAST).run(code).stdout
    assert "connect 0" not in out
    assert "write 30" in out  # EROFS
    assert "uid 65534" in out


@docker
@pytest.mark.docker
def test_docker_fork_bomb_is_contained() -> None:
    code = (
        "import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass\n"
    )
    result = DockerSandbox(FAST).run(code)
    assert result.timed_out or result.killed or result.runner_status == "exception"


@docker
@pytest.mark.docker
def test_docker_failure_raises_instead_of_scoring_the_program() -> None:
    # A missing image must not be recorded as the model's runtime error.
    box = DockerSandbox(FAST, image="or-verify-sandbox:no-such-tag")
    with pytest.raises(SandboxError, match="exit 125"):
        box.run("print('hello')\n")


@docker
@pytest.mark.docker
def test_program_exit_code_125_is_still_the_programs() -> None:
    # The runner cannot report after os._exit; without docker's own message this is the
    # program's doing, and must be scored, not raised.
    result = DockerSandbox(FAST).run("import os\nos._exit(125)\n")
    assert result.exit_code == 125
    assert result.runner_status is None

"""Run untrusted, model-written programs in isolation, with time, memory and output limits.

Model output is arbitrary code: it can loop forever, allocate all memory, fork, read
files, open sockets or delete things. It must never run in the harness's own process.
Every program runs in a fresh child, through ``runner.py``, with its code on stdin.

Two backends share one interface (``Sandbox.run(code) -> Execution``):

``DockerSandbox`` (use for model output)
    A new container per program from the ``sandbox/Dockerfile`` image:
    ``--network none`` (no network at all), read-only root filesystem with a small
    ``/tmp``, memory and swap capped (``--memory``), one CPU, a PID limit (fork bombs),
    no Linux capabilities, ``no-new-privileges``, an unprivileged user, and the wall
    clock enforced twice: by ``timeout -s KILL`` inside the container and by
    ``docker kill`` from outside if the container outlives its grace period.

``ProcessSandbox`` (use for tests and trusted snippets only)
    A child Python process with POSIX resource limits (address space, CPU seconds, file
    size, open files), its own session so the whole process group can be killed, an
    empty environment and a temporary working directory. It has **no network or
    filesystem isolation**; it exists so the test-suite runs without Docker.

Why not ``unshare``/``bwrap``: on this project's development machine unprivileged user
namespaces are restricted by AppArmor, so both fail; Docker was available.

A failure of Docker itself (daemon unreachable, image missing, container not created)
raises ``SandboxError`` instead of returning an ``Execution``: it says nothing about the
program, and scored as one it would silently turn every sample into a runtime error.

Output is written to temporary files whose size is capped with ``RLIMIT_FSIZE`` on the
child (the docker client, or the Python child), so a program printing gigabytes cannot
exhaust the harness's memory.
"""

import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from or_verify.eval.runner import MARKER

RUNNER_PATH = Path(__file__).with_name("runner.py")
DEFAULT_IMAGE = "or-verify-sandbox:1"


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 60.0
    memory_mb: int = 2048
    max_output_bytes: int = 1_000_000


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class Execution:
    stdout: str  # program output, runner marker line removed
    stderr: str
    exit_code: int | None  # None if killed by the harness
    timed_out: bool
    killed: bool  # killed by a signal other than our timeout (memory limit, usually)
    seconds: float
    runner_status: str | None  # "ok" | "exit" | "exception"; None if the runner never reported
    solver_modules: tuple[str, ...]


class SandboxError(RuntimeError):
    """The sandbox itself failed; the program was never run."""


# `docker run` exits with 125 when the daemon refuses the container and with 126/127 when
# the command cannot be started in it; it then prints "docker: Error response ...".
_DOCKER_FAILURE_CODES = (125, 126, 127)


class Sandbox(Protocol):
    def run(self, code: str) -> Execution: ...


class ProcessSandbox:
    """Resource-limited child process. No network/filesystem isolation: trusted code only."""

    def __init__(self, limits: Limits = DEFAULT_LIMITS) -> None:
        self.limits = limits

    def run(self, code: str) -> Execution:
        limits = self.limits

        def set_limits() -> None:  # runs in the child between fork and exec
            memory = limits.memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
            cpu = int(limits.wall_seconds) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            size = limits.max_output_bytes
            resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

        with tempfile.TemporaryDirectory(prefix="orv-") as workdir:
            command = [sys.executable, "-I", str(RUNNER_PATH)]
            return _execute(
                command,
                code,
                limits,
                preexec_fn=set_limits,
                cwd=workdir,
                env={"OMP_NUM_THREADS": "1", "HOME": workdir, "PATH": "/usr/bin:/bin"},
                kill=None,
            )


class DockerSandbox:
    """One throw-away container per program; see the module docstring for the isolation."""

    def __init__(self, limits: Limits = DEFAULT_LIMITS, image: str = DEFAULT_IMAGE) -> None:
        self.limits = limits
        self.image = image

    def run(self, code: str) -> Execution:
        limits = self.limits
        name = f"orv-{uuid.uuid4().hex[:12]}"
        command = [
            "docker", "run", "--rm", "-i", "--name", name,
            "--network", "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=64m",
            "--memory", f"{limits.memory_mb}m", "--memory-swap", f"{limits.memory_mb}m",
            "--cpus", "1", "--pids-limit", "64",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--workdir", "/tmp",
            self.image,
            "timeout", "-s", "KILL", str(int(limits.wall_seconds)),
            "python", "-I", "/opt/runner.py",
        ]  # fmt: skip

        def limit_client_output() -> None:  # the docker client writes the captured output
            size = limits.max_output_bytes
            resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))

        def kill() -> None:
            subprocess.run(["docker", "kill", name], capture_output=True, check=False)

        # Container start-up takes about a second; allow for it before killing from outside.
        execution = _execute(
            command, code, limits, preexec_fn=limit_client_output, cwd=None, env=None,
            kill=kill, grace_seconds=15.0,
        )  # fmt: skip
        # The runner always reports unless it never started (or the program bypassed it
        # with os._exit, which cannot also make docker print its own error).
        if (
            execution.runner_status is None
            and execution.exit_code in _DOCKER_FAILURE_CODES
            and "docker:" in execution.stderr
        ):
            raise SandboxError(f"docker failed (exit {execution.exit_code}): {execution.stderr}")
        return execution


def _execute(
    command: list[str],
    code: str,
    limits: Limits,
    *,
    preexec_fn: Callable[[], None],
    cwd: str | None,
    env: dict[str, str] | None,
    kill: Callable[[], None] | None,
    grace_seconds: float = 1.0,
) -> Execution:
    """Start ``command`` with ``code`` on stdin, enforce the wall clock, collect the result.

    ``kill`` is an extra clean-up callable for children whose real work happens elsewhere
    (the container); the process group of the direct child is always killed.
    """
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            cwd=cwd,
            env=env,
            start_new_session=True,  # own process group, so killpg reaches grandchildren
            preexec_fn=preexec_fn,
        )
        timed_out = False
        try:
            assert proc.stdin is not None
            proc.stdin.write(code.encode())
            proc.stdin.close()
        except BrokenPipeError:
            pass  # the child already exited; its exit status says why
        try:
            proc.wait(timeout=limits.wall_seconds + grace_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            if kill is not None:
                kill()
            os.killpg(proc.pid, 9)
            proc.wait()
        seconds = time.perf_counter() - start

        stdout, stderr = _read(out, limits), _read(err, limits)
    exit_code = proc.returncode
    # A signal death shows as a negative code for a direct child and as 128 + signal via
    # docker. `timeout -s KILL`, the out-of-memory killer and RLIMIT_CPU (SIGXCPU) all
    # end this way; elapsed time tells a timeout from the others.
    sigkilled = exit_code < 0 or exit_code > 128
    if sigkilled and seconds >= limits.wall_seconds:
        timed_out = True
    status, modules, stdout = _parse_marker(stdout)
    return Execution(
        stdout=stdout,
        stderr=stderr,
        exit_code=None if timed_out else exit_code,
        timed_out=timed_out,
        killed=sigkilled and not timed_out,
        seconds=seconds,
        runner_status=status,
        solver_modules=modules,
    )


def _read(stream: IO[bytes], limits: Limits) -> str:
    stream.seek(0)
    return stream.read(limits.max_output_bytes).decode(errors="replace")


def _parse_marker(stdout: str) -> tuple[str | None, tuple[str, ...], str]:
    """Split off the runner's final marker line (the last one, see runner.py)."""
    lines = stdout.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith(MARKER):
            try:
                info = json.loads(lines[i][len(MARKER) :])
            except json.JSONDecodeError:
                break
            program_output = "\n".join(lines[:i] + lines[i + 1 :])
            return str(info["status"]), tuple(info["solver_modules"]), program_output
    return None, (), stdout

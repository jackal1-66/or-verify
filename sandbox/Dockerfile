# Image in which model-written programs run. Build from the repository root:
#   docker build --network host -f sandbox/Dockerfile -t or-verify-sandbox:1 .
# (--network host only because DNS inside the default bridge fails on some hosts; the
# build is trusted, only `docker run` executes model-written code.)
# Network, filesystem and resource limits are applied at `docker run` time
# (see src/or_verify/eval/sandbox.py), not here.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

COPY sandbox/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r /opt/requirements.txt
COPY src/or_verify/eval/runner.py /opt/runner.py

# Solvers would otherwise start one thread per host core.
ENV OMP_NUM_THREADS=1 HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER 65534:65534

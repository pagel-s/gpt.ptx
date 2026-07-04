#!/bin/bash
# Retries a Python tool invocation. This machine intermittently corrupts
# Python processes under sustained GPU+CPU load (SIGSEGV/SIGBUS/poisoned
# interpreter state in hot loops); the tools are deterministic, so a retry
# distinguishes environmental crashes from real failures. Mirrors nasm_retry.
for attempt in 1 2 3; do
  if ./.venv/bin/python "$@"; then
    exit 0
  fi
  echo "python $* failed (attempt ${attempt}/3)" >&2
  sleep 1
done
exit 1

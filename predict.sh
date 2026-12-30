#!/bin/bash
# ZAC2026 LifeMate: /data/<split> -> /result/submission.jsonl; load and predict times go to stdout.
cd /code && exec /opt/unsloth-venv/bin/python predict.py

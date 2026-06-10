#!/bin/bash
# Double-click this file in Finder, or run ./run.command in a terminal.
# It always uses the project's own venv, no matter where it's launched from.
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate
python main.py

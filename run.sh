#!/bin/bash
# Convenient entry script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/run_dajudan_2-7.sh" "$@"

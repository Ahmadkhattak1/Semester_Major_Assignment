#!/usr/bin/env sh
set -eu

# Move to the folder where this shell script is located.
cd "$(dirname "$0")"

# Use the local virtual environment if it already exists.
if [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    # Fall back to python3, then python, if no virtual environment is present.
    if command -v python3 >/dev/null 2>&1; then
        PYTHON="python3"
    else
        PYTHON="python"
    fi
fi

# Install the required packages before running the assignment script.
"$PYTHON" -m pip install -r requirements.txt

# Run the complete machine learning assignment workflow.
"$PYTHON" -u seizure_assignment.py

echo ""
echo "Project completed. Check the results folder."

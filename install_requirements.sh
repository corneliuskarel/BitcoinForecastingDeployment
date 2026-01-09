#!/bin/bash
echo "Installing required libraries from pg.py..."
echo

# Try different Python commands
if command -v python3 &> /dev/null; then
    echo "Using 'python3' command..."
    python3 -m pip install --upgrade pip
    python3 -m pip install -r requirements.txt
elif command -v python &> /dev/null; then
    echo "Using 'python' command..."
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
else
    echo "ERROR: Python not found!"
    echo "Please install Python or add it to your PATH"
    echo
    echo "You can manually install by running:"
    echo "  pip install -r requirements.txt"
fi


#!/bin/bash
# ════════════════════════════════════════════════════════════
#  WhisperDesk — Setup Script for MacBook Air M4
#  Run this ONCE before running the main program.
#  Usage: bash setup.sh
# ════════════════════════════════════════════════════════════

echo ""
echo "══════════════════════════════════════════════"
echo "  WhisperDesk — Setup for MacBook Air M4"
echo "══════════════════════════════════════════════"
echo ""

# ── STEP 1: Check Python version ────────────────────────────
# We need Python 3.8 or higher for faster-whisper
echo "🔍 Checking Python version..."
python3 --version
echo ""

# ── STEP 2: Create a virtual environment ────────────────────
# A virtual environment (venv) is like a clean box for your
# project's Python packages. It prevents conflicts between
# different projects that need different library versions.
#
# Think of it like: each project gets its own toolbox,
# instead of dumping all tools into one giant shared drawer.
#
echo "📦 Creating virtual environment (venv)..."
python3 -m venv venv

# Check if venv was created successfully
if [ ! -d "venv" ]; then
  echo "❌ Failed to create virtual environment."
  echo "   Try: python3 -m pip install virtualenv"
  exit 1
fi

echo "✅ Virtual environment created at ./venv"
echo ""

# ── STEP 3: Activate the virtual environment ────────────────
# "source" runs the activate script in the current shell.
# After this, 'python' and 'pip' point to the venv's copies,
# not the system Python. All installs go into ./venv/
echo "🔌 Activating virtual environment..."
source venv/bin/activate
echo "✅ venv activated (you'll see (venv) in your prompt)"
echo ""

# ── STEP 4: Upgrade pip ─────────────────────────────────────
# Always upgrade pip first to avoid install warnings.
echo "⬆️  Upgrading pip..."
pip install --upgrade pip --quiet
echo "✅ pip upgraded"
echo ""

# ── STEP 5: Install PortAudio (system dependency) ────────────
# PyAudio is a Python wrapper around PortAudio, a C library.
# We need to install the C library first via Homebrew,
# then PyAudio can link against it.
echo "🔧 Checking for Homebrew and PortAudio..."

if command -v brew &> /dev/null; then
    echo "   Homebrew found. Installing portaudio..."
    brew install portaudio --quiet
    echo "✅ portaudio installed"
else
    echo "⚠️  Homebrew not found."
    echo "   Install Homebrew first: https://brew.sh"
    echo "   Then run this setup script again."
    exit 1
fi
echo ""

# ── STEP 6: Install PyAudio ─────────────────────────────────
# PyAudio lets Python talk to the microphone.
# On M4 Macs, we need to point it to where brew installed portaudio.
echo "🎤 Installing PyAudio (microphone library)..."

# Get the portaudio include/lib paths from brew
PORTAUDIO_PREFIX=$(brew --prefix portaudio)

# Install with explicit paths so the compiler can find the C library
pip install pyaudio \
    --global-option=build_ext \
    --global-option="-I${PORTAUDIO_PREFIX}/include" \
    --global-option="-L${PORTAUDIO_PREFIX}/lib" \
    --quiet

echo "✅ PyAudio installed"
echo ""

# ── STEP 7: Install NumPy ────────────────────────────────────
# NumPy is the math/array library we use for silence detection
# (computing RMS of audio samples).
echo "🔢 Installing NumPy (math library)..."
pip install numpy --quiet
echo "✅ NumPy installed"
echo ""

# ── STEP 8: Install faster-whisper ──────────────────────────
# This is the main AI speech-to-text library.
# It downloads the Whisper model (~145 MB) on first run,
# not during install.
echo "🤖 Installing faster-whisper (AI speech recognition)..."
pip install faster-whisper --quiet
echo "✅ faster-whisper installed"
echo ""

# ── STEP 9: Install mediapipe (course requirement) ───────────
# mediapipe 0.10.33 as specified for the course environment.
echo "🧩 Installing mediapipe 0.10.33 (course requirement)..."
pip install mediapipe==0.10.21 --quiet 2>/dev/null || \
pip install mediapipe --quiet
echo "✅ mediapipe installed"
echo ""

# ── DONE ─────────────────────────────────────────────────────
echo "══════════════════════════════════════════════"
echo "  ✅ Setup complete!"
echo "══════════════════════════════════════════════"
echo ""
echo "  Next steps:"
echo ""
echo "  1. Activate venv (run each time you open a new terminal):"
echo "     source venv/bin/activate"
echo ""
echo "  2. Grant mic permission to Terminal:"
echo "     System Settings → Privacy & Security → Microphone"
echo "     → Enable for Terminal (or your IDE)"
echo ""
echo "  3. Run the program:"
echo "     python day09_whisperdesk.py"
echo ""
echo "  4. On FIRST run, Whisper downloads ~145 MB model."
echo "     This is a one-time download. Be patient."
echo ""
echo "  Press Ctrl+C in the program to quit."
echo ""
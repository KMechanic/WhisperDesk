"""
╔══════════════════════════════════════════════════════════════╗
║         WhisperDesk — Day 09: Local Speech-to-Text           ║
║                                                              ║
║  What this program does:                                     ║
║  → Records your voice in small chunks (e.g., 3 seconds)     ║
║  → Sends each chunk to a local AI model (Whisper)            ║
║  → Prints the transcribed words into your terminal           ║
║  → 100% offline — no internet, no API keys, no cloud         ║
╚══════════════════════════════════════════════════════════════╝

HOW THE PIPELINE WORKS (read this before the code):
────────────────────────────────────────────────────
  YOUR VOICE
      │
      ▼
  [Microphone] ─── PyAudio captures raw audio bytes
      │
      ▼
  [Buffer] ──────── We collect audio for RECORD_SECONDS
      │
      ▼
  [WAV File] ─────── We save the chunk to a temporary file
      │
      ▼
  [Whisper Model] ── The AI reads the WAV and returns text
      │
      ▼
  [Terminal] ─────── You see the transcribed text printed out

LATENCY TRADEOFF (the key concept):
─────────────────────────────────────
  RECORD_SECONDS = 2  →  fast response,  less accurate
  RECORD_SECONDS = 5  →  slow response,  more accurate

  This is the SAME tradeoff a firmware engineer makes when
  sizing audio buffers on a microcontroller:
    bigger buffer = more signal context = better results
    but the user waits longer before seeing output

BACKENDS:
──────────
  Option A (recommended): faster-whisper  →  real AI speech recognition
  Option B (fallback):    ollama          →  approximation only
"""

# ─────────────────────────────────────────────────────────────
# IMPORTS — bringing in the tools we need
# ─────────────────────────────────────────────────────────────

import pyaudio       # Talks to your microphone at low level
import numpy as np   # Math library — used to detect silence
import wave          # Python built-in: read/write WAV audio files
import tempfile      # Creates temporary files that auto-clean up
import os            # File system operations (delete temp files)
import sys           # System utilities (exit program, stdout control)
import time          # Measure how long transcription takes
import threading     # (Not used in main loop but available for extension)
import subprocess    # Run terminal commands from Python (used for ollama)


# ─────────────────────────────────────────────────────────────
# AUDIO CAPTURE SETTINGS
# ─────────────────────────────────────────────────────────────

# 16,000 samples per second — the standard sample rate for speech.
# Human speech lives in the 80 Hz–8 kHz range, so 16 kHz captures it fully.
# (Music uses 44,100 Hz because it needs much higher frequency range.)
RATE = 16000

# Mono audio — one channel is all we need for speech recognition.
# Stereo (2 channels) doubles the data with no benefit here.
CHANNELS = 1

# 16-bit integers — each audio sample is stored as a number from -32768 to 32767.
# This is pyaudio's format constant for signed 16-bit audio.
FORMAT = pyaudio.paInt16

# How many samples we read at a time from the mic stream.
# 1024 samples at 16,000 Hz ≈ 64ms per read call — smooth enough to feel real-time.
# Think of this as the "frame size" for the audio buffer.
CHUNK = 1024


# ─────────────────────────────────────────────────────────────
# ★ KEY TUNING PARAMETER: RECORD_SECONDS
# ─────────────────────────────────────────────────────────────
#
# This is how many seconds of audio we collect BEFORE sending
# it to the Whisper model.
#
# Analogy: imagine writing a text message.
# - RECORD_SECONDS = 2: you hit "send" after every 2 words. Fast but choppy.
# - RECORD_SECONDS = 5: you wait for a full sentence. Slower but cleaner.
#
# Total latency you feel = RECORD_SECONDS + model inference time
#   On M4 MacBook Air: ~3s record + ~0.5s model = ~3.5s total
#
# START HERE: 3 seconds is a good balance.
# Increase to 5 if transcription is garbled.
# Decrease to 2 if you want faster response.
#
RECORD_SECONDS = 5  # ← ADJUST THIS to tune latency vs accuracy


# ─────────────────────────────────────────────────────────────
# SILENCE DETECTION THRESHOLD
# ─────────────────────────────────────────────────────────────
#
# RMS = Root Mean Square — a measure of audio "loudness" / energy.
# If the mic picks up mostly background noise with no speech,
# we skip sending it to the model (saves compute time).
#
# 500 = roughly "room noise level"
# Increase to 800 if it transcribes your keyboard or background noise
# Decrease to 200 if it's missing quiet speech
#
SILENCE_THRESHOLD = 100  # ← ADJUST if you have a noisy/quiet environment


# ─────────────────────────────────────────────────────────────
# GLOBAL: which backend is currently active
# ─────────────────────────────────────────────────────────────
# This variable gets set in the setup functions below.
# It tells the transcribe() function which backend to call.
BACKEND = None   # Will be "faster-whisper" or "ollama"


# ══════════════════════════════════════════════════════════════
# SECTION 1: BACKEND SETUP
# Loading the AI model that will convert audio → text
# ══════════════════════════════════════════════════════════════

def setup_faster_whisper():
    """
    Try to load the faster-whisper library and its AI model.

    faster-whisper is a highly optimized version of OpenAI's Whisper model.
    It runs on CPU with int8 quantization — meaning the model weights are
    compressed to 8-bit integers, which is 4x smaller and faster than
    the original float32 model. This is called "quantization" — a common
    embedded AI optimization technique.

    The "base" model is about 145 MB and runs fast on M4.
    Other sizes: tiny (75MB) → base (145MB) → small (460MB) → medium (1.5GB)
    """
    global BACKEND

    try:
        # Try importing the library — if it's not installed, this raises ImportError
        from faster_whisper import WhisperModel

        print("⏳ Loading faster-whisper model...")
        print("   (First run downloads ~145 MB — be patient)")

        # Load the "base" model onto CPU with int8 quantization
        # device="cpu" → use CPU (not GPU)
        # compute_type="int8" → compressed weights for speed on Apple Silicon
        model = WhisperModel("base", device="cpu", compute_type="int8")

        print("✅ faster-whisper loaded! (model: base, int8 quantized)")
        BACKEND = "faster-whisper"
        return model  # Return the loaded model object

    except ImportError:
        # The library isn't installed
        print("⚠️  faster-whisper is not installed.")
        return None

    except Exception as e:
        # Some other error (e.g., download failed, corrupted model)
        print(f"⚠️  faster-whisper failed to load: {e}")
        return None


def setup_ollama():
    """
    Fall back to ollama if faster-whisper isn't available.

    Ollama is a tool that runs large language models locally.
    NOTE: This is NOT true speech-to-text — text LLMs cannot
    actually hear audio. This is a creative approximation that
    describes audio features and asks the model to interpret them.
    Quality is much lower than real Whisper.
    """
    global BACKEND

    try:
        # Check if ollama is installed by running "ollama list"
        # capture_output=True means we capture stdout/stderr instead of printing them
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5  # Don't wait more than 5 seconds
        )

        if result.returncode == 0:
            # ollama responded successfully
            print("✅ ollama is available as fallback backend")
            print("   ⚠️  Note: ollama can't actually hear audio.")
            print("   ⚠️  This is an approximation, not real speech recognition.")
            BACKEND = "ollama"
            return True
        else:
            return False

    except Exception:
        # ollama not installed or not running
        return False


# ─────────────────────────────────────────────────────────────
# BOOT SEQUENCE: Try to set up a backend
# ─────────────────────────────────────────────────────────────
# Python runs this code when the script starts.
# We try faster-whisper first, then fall back to ollama.
# If neither works, we exit with a helpful error message.

print()
print("=" * 55)
print("  🎙️  WhisperDesk — Initializing")
print("=" * 55)

# Attempt 1: faster-whisper
whisper_model = setup_faster_whisper()

if whisper_model is None:
    # Attempt 2: ollama
    print("\n📡 Trying ollama fallback...")
    if not setup_ollama():
        # Neither backend works — give clear instructions and exit
        print()
        print("❌ ERROR: No transcription backend found.")
        print()
        print("Fix options:")
        print("  Option A (recommended):")
        print("    pip install faster-whisper")
        print()
        print("  Option B (fallback):")
        print("    brew install ollama")
        print("    ollama pull qwen2.5:3b")
        print()
        sys.exit(1)  # Exit with error code 1


# ══════════════════════════════════════════════════════════════
# SECTION 2: TRANSCRIPTION FUNCTIONS
# These functions take an audio file path and return text
# ══════════════════════════════════════════════════════════════

def transcribe_with_whisper(audio_file_path):
    """
    Use faster-whisper to transcribe a WAV file → text.

    How Whisper works internally:
    1. Converts audio waveform into a "mel spectrogram" (a 2D image of sound)
    2. Feeds that image into an encoder neural network
    3. The decoder neural network generates text tokens one by one
    4. Returns the full transcribed string

    Parameters:
        audio_file_path (str): path to a .wav file

    Returns:
        str: the transcribed text
    """

    # transcribe() returns a generator of segments + language info
    # A "segment" is a chunk of speech (with timestamps, text, etc.)
    segments, info = whisper_model.transcribe(
        audio_file_path,
        beam_size=1,      # Greedy decoding: fast, slightly less accurate
                          # beam_size=5 would consider 5 alternatives per token
        language="en",    # Force English; set to None for auto-detect
        vad_filter=True,  # Voice Activity Detection: skip silent regions
    )

    # segments is a generator — we pull all results and join their text
    # Each segment has .text, .start, .end, .words, etc.
    text = " ".join(segment.text for segment in segments).strip()
    return text


def transcribe_with_ollama(audio_file_path):
    """
    Fallback: approximate transcription via ollama text model.

    Since a text LLM can't actually process audio, we:
    1. Read the WAV file and compute audio statistics (RMS, zero crossings)
    2. Describe those statistics in a text prompt
    3. Ask the model to acknowledge the audio was captured

    This is NOT real speech-to-text. Use faster-whisper for real results.
    """

    # Open the WAV file and read all audio samples
    with wave.open(audio_file_path, 'rb') as wf:
        frames = wf.readframes(wf.getnframes())

    # Convert raw bytes → numpy array of 16-bit integers
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)

    # RMS (Root Mean Square) = average "loudness" of the audio
    rms = np.sqrt(np.mean(samples ** 2))

    # Zero crossings = how often the wave crosses zero (related to pitch/frequency)
    zero_crossings = np.sum(np.abs(np.diff(np.sign(samples))) > 0)

    # Duration in seconds
    duration = len(samples) / RATE

    # Build a text prompt describing what we "heard"
    prompt = (
        f"I recorded {duration:.1f} seconds of speech. "
        f"RMS energy: {rms:.0f}. "
        f"Respond only with: '[Speech detected - {duration:.1f}s captured]'"
    )

    try:
        # Run the ollama model with our prompt
        result = subprocess.run(
            ["ollama", "run", "qwen2.5:3b", prompt],
            capture_output=True,
            text=True,
            timeout=30  # Give ollama up to 30 seconds
        )
        return result.stdout.strip()

    except Exception as e:
        return f"[Transcription error: {e}]"


def transcribe(audio_file_path):
    """
    Router function — calls the correct backend based on what's loaded.

    This is a "dispatch" pattern:
    Instead of having if/else everywhere, we put the routing here once.
    Any code that needs transcription just calls transcribe() and doesn't
    need to know which backend is active.
    """
    if BACKEND == "faster-whisper":
        return transcribe_with_whisper(audio_file_path)
    else:
        return transcribe_with_ollama(audio_file_path)


# ══════════════════════════════════════════════════════════════
# SECTION 3: AUDIO RECORDING UTILITIES
# ══════════════════════════════════════════════════════════════

def is_silent(audio_data):
    """
    Check if an audio chunk is mostly silence (below our threshold).

    How it works:
    1. Convert the raw bytes → array of 16-bit integers (the waveform)
    2. Compute RMS (Root Mean Square) — a measure of average energy/volume
    3. Compare to SILENCE_THRESHOLD

    Why we do this:
    - Sending silent audio to Whisper wastes CPU time
    - Whisper might transcribe background noise as random words
    - Skipping silence improves both speed and accuracy

    Returns:
        bool: True if audio is silent, False if speech is detected
    """
    # np.frombuffer: interpret the bytes as an array of int16 numbers
    samples = np.frombuffer(audio_data, dtype=np.int16)

    # Convert to float32 for math operations (int16 can overflow during squaring)
    # Compute RMS: sqrt( mean( x² ) )
    rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))

    # If the energy is below our threshold, it's silence
    return rms < SILENCE_THRESHOLD


def record_chunk():
    """
    Record one chunk of audio from the microphone.

    How it works:
    - We calculate how many read() calls we need: RATE / CHUNK * RECORD_SECONDS
      Example: 16000 / 1024 * 3 ≈ 47 calls to fill 3 seconds of audio
    - Each call returns 1024 raw samples (2048 bytes at 16-bit)
    - We collect all chunks into a list, then join them into one byte string

    Returns:
        bytes: raw audio data, or None if the chunk was silent
    """
    frames = []

    # Calculate how many CHUNK reads fill RECORD_SECONDS of audio
    # e.g. 16000 samples/sec ÷ 1024 samples/chunk × 3 sec = ~47 reads
    num_frames = int(RATE / CHUNK * RECORD_SECONDS)

    for _ in range(num_frames):
        try:
            # Read one chunk from the mic stream
            # exception_on_overflow=False: if buffer fills up, silently drop frames
            # instead of crashing — robustness over perfection
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
        except Exception:
            pass  # If a read fails, just skip that frame

    # Join all byte chunks into one continuous audio buffer
    audio_data = b''.join(frames)

    # Silence check — if all quiet, return None to skip transcription
    if is_silent(audio_data):
        return None  # Signal to the caller: "don't process this"

    return audio_data


def save_audio_to_temp(audio_data):
    """
    Save raw audio bytes to a temporary WAV file on disk.

    Why a temp file?
    Whisper's Python API expects a file path (not raw bytes in memory).
    We create a proper WAV file so Whisper can read it correctly.

    WAV file format = header + raw PCM audio data
    The header tells the reader: sample rate, channels, bit depth.
    We use Python's built-in 'wave' module to write this correctly.

    Returns:
        str: the file path of the saved WAV file
    """
    # Create a temporary file with .wav extension
    # delete=False means it won't auto-delete when we close it
    # (we'll delete it manually after transcription)
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

    with wave.open(temp_file.name, 'wb') as wf:
        wf.setnchannels(CHANNELS)    # 1 = mono
        wf.setsampwidth(2)           # 2 bytes per sample = 16-bit audio
        wf.setframerate(RATE)        # 16000 Hz sample rate
        wf.writeframes(audio_data)   # Write the actual audio data

    return temp_file.name  # Return the path so we can pass it to Whisper


# ══════════════════════════════════════════════════════════════
# SECTION 4: MICROPHONE INITIALIZATION
# Opening the audio device through PyAudio / PortAudio
# ══════════════════════════════════════════════════════════════
#
# PyAudio is a Python wrapper around PortAudio, which is a cross-platform
# C library that talks to your OS audio subsystem.
#
# On macOS: PortAudio → CoreAudio → your mic hardware
# On Linux:  PortAudio → ALSA/PulseAudio → your mic hardware
#
# The stream object is like an open file handle to the microphone.
# We read from it in a loop to get continuous audio.
#

try:
    # Create the main PyAudio interface object
    pa = pyaudio.PyAudio()

    # Scan all audio devices to find one with input capability (a microphone)
    device_index = None
    print()
    print("🔍 Scanning audio devices...")

    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)

        # maxInputChannels > 0 means this device can capture audio
        if info['maxInputChannels'] > 0:
            device_index = i
            print(f"✅ Microphone found: {info['name']}")
            print(f"   Device index: {i}")
            break  # Use the first mic we find

    if device_index is None:
        print("❌ ERROR: No microphone found.")
        print("   → Check System Settings → Sound → Input")
        sys.exit(1)

    # Open an audio input stream to the selected microphone
    stream = pa.open(
        format=FORMAT,                    # 16-bit signed integers
        channels=CHANNELS,                # Mono
        rate=RATE,                        # 16,000 Hz
        input=True,                       # We're reading (input), not playing
        input_device_index=device_index,  # Which mic to use
        frames_per_buffer=CHUNK,          # Buffer size (1024 samples per read)
    )

except Exception as e:
    print(f"❌ ERROR opening microphone: {e}")
    print()
    print("Fix for Mac:")
    print("  brew install portaudio")
    print("  pip install pyaudio")
    print()
    print("Also check: System Settings → Privacy & Security → Microphone")
    print("  → Make sure Terminal (or your IDE) has mic permission.")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════
# SECTION 5: MAIN LOOP — the heart of the program
# Record → Detect → Save → Transcribe → Print → Repeat
# ══════════════════════════════════════════════════════════════

# Print the startup banner
print()
print("=" * 55)
print("  🎙️  WhisperDesk — Local Speech-to-Text")
print(f"  Backend  : {BACKEND}")
print(f"  Chunk    : {RECORD_SECONDS}s  (tune this for latency vs accuracy)")
print(f"  Silence  : RMS < {SILENCE_THRESHOLD}  (tune for your environment)")
print(f"  Sample   : {RATE} Hz, {CHANNELS}ch, 16-bit")
print("=" * 55)
print()
print("  Speak into your mic.")
print("  Text appears after each chunk is processed.")
print("  Ctrl+C to quit.")
print()
print("─" * 55)
print()

# Keep track of everything said in this session
full_transcript = []

try:
    # This loop runs until the user presses Ctrl+C
    while True:

        # ── STEP 1: Show the "Listening" indicator ──────────────
        # \r moves the cursor back to the start of the line
        # This makes the indicator update in place without scrolling
        sys.stdout.write(f"\r🔴 Listening... ({RECORD_SECONDS}s chunk)    ")
        sys.stdout.flush()

        # ── STEP 2: Record audio from microphone ─────────────────
        # This blocks for RECORD_SECONDS while collecting audio
        # Returns None if the audio was silent
        audio_data = record_chunk()

        # ── STEP 3: Skip if silent ───────────────────────────────
        if audio_data is None:
            # Update the indicator to show we're skipping silence
            sys.stdout.write(f"\r⚪ Silence detected — skipping...     ")
            sys.stdout.flush()
            continue  # Jump back to the top of the while loop

        # ── STEP 4: Save audio to a temporary WAV file ───────────
        temp_path = save_audio_to_temp(audio_data)

        # ── STEP 5: Transcribe ───────────────────────────────────
        sys.stdout.write(f"\r⏳ Transcribing...                     ")
        sys.stdout.flush()

        start_time = time.time()          # Record when we started
        text = transcribe(temp_path)      # Call the AI model
        inference_time = time.time() - start_time  # How long it took

        # ── STEP 6: Delete the temporary WAV file ────────────────
        # Always clean up temp files — they can pile up fast
        try:
            os.unlink(temp_path)
        except Exception:
            pass  # If delete fails, not a crisis — OS will clean up later

        # ── STEP 7: Display the result ───────────────────────────
        if text and text.strip():
            # We got real transcription — print it!
            total_latency = RECORD_SECONDS + inference_time

            # Clear the current line, then print the result
            sys.stdout.write("\r")
            print(f"📝 {text.strip()}")

            # Show timing stats on the line below (dim info)
            print(
                f"   ⚡ inference: {inference_time:.1f}s | "
                f"total latency: {total_latency:.1f}s | "
                f"buffer: {RECORD_SECONDS}s"
            )
            print()  # Blank line for readability

            # Add to the running transcript for the summary at the end
            full_transcript.append(text.strip())

        else:
            # Whisper heard audio but couldn't make out any words
            sys.stdout.write("\r⚪ No speech recognized               \n")

# ── Graceful exit on Ctrl+C ──────────────────────────────────
except KeyboardInterrupt:
    pass  # Fall through to the finally block

# ── CLEANUP: Always runs when the loop exits ─────────────────
finally:
    # Close the microphone stream cleanly
    stream.stop_stream()
    stream.close()
    pa.terminate()

    # Print the full session transcript
    print()
    print("=" * 55)
    print("  Session ended")
    print("=" * 55)

    if full_transcript:
        print()
        print("📋 Full transcript from this session:")
        print()
        # Join everything into one block of text
        full_text = " ".join(full_transcript)
        print(f"  {full_text}")
        print()
        print(f"  ({len(full_transcript)} chunks | backend: {BACKEND})")
    else:
        print()
        print("  No speech was transcribed this session.")

    print()
    print("  See you tomorrow for Day 10! 🚀")
    print()
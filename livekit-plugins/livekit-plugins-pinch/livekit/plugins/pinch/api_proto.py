from __future__ import annotations

from typing import Literal

# Real API types from Pipecat implementation
# Voice types supported by Pinch API
VoiceType = Literal["male", "female", "custom"]

# Language code type - see Pinch documentation for supported languages
Language = str

# Audio sample rates used by Pinch
PINCH_INPUT_SAMPLE_RATE = 16000   # Pinch expects 16kHz input
PINCH_OUTPUT_SAMPLE_RATE = 48000  # Pinch outputs 48kHz audio

# Participant identity for Pinch translation agent
PINCH_TRANSLATION_AGENT_IDENTITY = "translation-agent"

# Data message types for LiveKit communication
class DataMessageTypes:
    """Data message types sent via LiveKit data channels"""
    ORIGINAL_TRANSCRIPT = "original_transcript"
    TRANSLATED_TRANSCRIPT = "translated_transcript"
    SESSION_STARTED = "session_started"
    SESSION_ENDED = "session_ended"

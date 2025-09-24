from __future__ import annotations

import os
from typing import Optional

from livekit.agents import NotGivenOr

from .api_proto import (
    Language,
    VoiceType,
)
from .log import logger
from .realtime_api import RealtimeModel, RealtimeSession


class TranslationSession:
    """A Pinch real-time voice translation session

    This class provides a high-level interface for real-time voice translation using Pinch.
    It manages the creation of translation sessions and handles the connection to the
    Pinch service through LiveKit rooms.

    The session flow works as follows:
    1. Create a Pinch session via HTTP API which returns LiveKit room credentials
    2. Connect to the LiveKit room as a client participant
    3. Send audio to Pinch via LiveKit audio tracks (16kHz mono)
    4. Receive translated audio back via LiveKit audio tracks (48kHz)
    5. Receive transcripts via LiveKit data channels

    Example usage:
        async with TranslationSession(
            api_key="your-pinch-api-key",
            source_language="en",
            target_language="es"
        ) as session:
            model = await session.start(agent_session, room)
            # Audio translation happens automatically when you push audio to the model
    """

    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = None,
        api_url: NotGivenOr[str] = None,
        source_language: Language = "en-US",
        target_language: Language = "es-ES",
        voice_type: VoiceType = "female",
        enable_audio_output: bool = True,
        enable_video_output: bool = False,
    ) -> None:
        """Initialize the translation session.

        Args:
            api_key: Pinch API key. If None, will attempt to read from PINCH_API_KEY env var.
            api_url: Custom API URL for Pinch service. Defaults to production URL.
            source_language: Source language for translation (e.g., "en", "es", "fr").
            target_language: Target language for translation (e.g., "en", "es", "fr").
            voice_type: Voice type for translated audio ("male", "female", "custom").
            enable_audio_output: Enable audio output from translation. Defaults to True.
            enable_video_output: Enable video output (future feature). Defaults to False.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """
        # Validate required parameters
        if source_language == target_language:
            raise ValueError("source_language and target_language must be different")
        if enable_video_output:
            raise ValueError("Video output is not yet supported")

        # Get API key
        pinch_api_key = api_key or os.environ.get("PINCH_API_KEY")
        if not pinch_api_key:
            raise ValueError(
                "API key is required for Pinch API either via api_key or PINCH_API_KEY environment variable"
            )

        self._api_key = pinch_api_key
        self._api_url = api_url
        self._source_language = source_language
        self._target_language = target_language
        self._voice_type = voice_type
        self._enable_audio_output = enable_audio_output
        self._enable_video_output = enable_video_output

        # Session state
        self._realtime_model: Optional[RealtimeModel] = None
        self._realtime_session: Optional[RealtimeSession] = None

    async def start(
        self,
        agent_session: "AgentSession",
        room: "rtc.Room",
    ) -> RealtimeModel:
        """Start the translation session.

        This creates a new Pinch translation session and connects to the LiveKit room
        that Pinch provides for real-time translation.

        Args:
            agent_session: The LiveKit agent session
            room: The LiveKit room for audio communication

        Returns:
            The RealtimeModel instance for translation

        Raises:
            Exception: If session creation or connection fails
        """
        try:
            logger.info("Starting Pinch translation session")

            # Create the realtime model
            self._realtime_model = RealtimeModel(
                api_key=self._api_key,
                api_url=self._api_url,
                source_language=self._source_language,
                target_language=self._target_language,
                voice_type=self._voice_type,
                enable_audio_output=self._enable_audio_output,
                enable_video_output=self._enable_video_output,
            )

            # Create the realtime session (it starts its main task internally)
            self._realtime_session = self._realtime_model.session()

            logger.info("Pinch translation session started successfully")
            return self._realtime_model

        except Exception as e:
            logger.error(f"Failed to start Pinch translation session: {e}")
            await self.aclose()
            raise

    
    @property
    def realtime_model(self) -> RealtimeModel:
        """Get the underlying realtime model.

        Returns:
            The RealtimeModel instance

        Raises:
            RuntimeError: If the session hasn't been started
        """
        if not self._realtime_model:
            raise RuntimeError("Translation session not started. Call start() first.")
        return self._realtime_model

    @property
    def is_active(self) -> bool:
        """Check if the translation session is active.

        Returns:
            True if the session is running and connected
        """
        return self._realtime_session is not None

    async def aclose(self) -> None:
        """Close the translation session and clean up resources."""
        try:
            logger.info("Closing Pinch translation session")

            # Close realtime session
            if self._realtime_session:
                await self._realtime_session.aclose()
                self._realtime_session = None

            # Close realtime model
            if self._realtime_model:
                await self._realtime_model.aclose()
                self._realtime_model = None

            logger.info("Pinch translation session closed")

        except Exception as e:
            logger.error(f"Error closing translation session: {e}")
            raise

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.aclose()

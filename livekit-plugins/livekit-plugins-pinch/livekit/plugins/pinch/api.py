import asyncio
import os
from typing import Any, Dict, Literal, Optional

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    NotGivenOr,
)

from .log import logger


class PinchException(Exception):
    """Exception for Pinch API errors"""


# Real API base URL from Pipecat implementation
DEFAULT_API_URL = os.getenv("PINCH_API_BASE_URL", "https://api.startpinch.com/api/beta1")


class PinchSessionRequest:
    """Request model for creating a new Pinch translation session.

    Parameters:
        source_language (str): Source language code (e.g., "en-US", "es-ES", "fr-FR")
        target_language (str): Target language code (e.g., "en-US", "es-ES", "fr-FR")
        voice_type (Literal["male", "female", "custom"]): Voice type for translation output
        voice_id (Optional[str]): Voice ID for custom voices (required when voice_type="custom")
        enable_audio_output (bool): Enable audio output from translation (default: True)
        enable_video_output (bool): Enable video output (future feature, default: False)
    """

    def __init__(
        self,
        source_language: str = "en-US",
        target_language: str = "es-ES",
        voice_type: Literal["male", "female", "custom"] = "female",
        voice_id: Optional[str] = None,
        enable_audio_output: bool = True,
        enable_video_output: bool = False,
    ):
        """Initialize the session request."""
        self.source_language = source_language
        self.target_language = target_language
        self.voice_type = voice_type
        self.voice_id = voice_id
        self.enable_audio_output = enable_audio_output
        self.enable_video_output = enable_video_output

        # Validate custom voice requirements
        if voice_type == "custom" and not voice_id:
            raise ValueError("voice_id is required when voice_type is 'custom'")
        if enable_video_output:
            raise ValueError("Video output is not yet supported")


class PinchSession:
    """Response model for a Pinch translation session.

    Parameters:
        session_id (str): Unique identifier for the translation session (room_name)
        room_name (str): LiveKit room name
        livekit_url (str): LiveKit server URL
        access_token (str): LiveKit access token
        websocket_url (Optional[str]): WebSocket URL (if available)
    """

    def __init__(
        self,
        session_id: str,
        room_name: str,
        livekit_url: str,
        access_token: str,
        websocket_url: Optional[str] = None,
    ):
        """Initialize the session response."""
        self.session_id = session_id
        self.room_name = room_name
        self.livekit_url = livekit_url
        self.access_token = access_token
        self.websocket_url = websocket_url


class PinchAPI:
    """API client for Pinch real-time voice translation service"""

    def __init__(
        self,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> None:
        # Resolve API key, treating NOT_GIVEN sentinel correctly
        pinch_api_key = os.getenv("PINCH_API_KEY") if api_key is NOT_GIVEN else api_key
        if pinch_api_key is None:
            raise PinchException("PINCH_API_KEY must be set")
        self._api_key = pinch_api_key

        # Resolve API URL, treating NOT_GIVEN sentinel correctly and falling back to default
        self._api_url = DEFAULT_API_URL if (api_url is NOT_GIVEN or api_url is None) else api_url
        self._conn_options = conn_options
        self._session = session or aiohttp.ClientSession()

    async def create_session(self, request_data: PinchSessionRequest) -> PinchSession:
        """Create a new translation session.

        Args:
            request_data: Session configuration parameters.

        Returns:
            Session information, including LiveKit connection details.

        Raises:
            PinchException: If the API response is invalid or missing required fields.
        """
        # Build request payload matching Pipecat implementation
        params = {
            "sourceLanguage": request_data.source_language,
            "targetLanguage": request_data.target_language,
            "voiceType": request_data.voice_type,
        }

        if request_data.voice_type == "custom" and request_data.voice_id:
            params["voiceId"] = request_data.voice_id

        if not request_data.enable_audio_output:
            params["enableAudioOutput"] = False

        if request_data.enable_video_output:
            params["enableVideoOutput"] = True

        session_info = await self._post("/session", params)

        if not session_info:
            raise PinchException("Empty response from Pinch API")

        # Map response fields to our model - matches Pipecat implementation
        # Pinch API returns: url, token, room_name
        session_data = {
            "session_id": session_info.get("room_name"),  # Use room_name as session_id
            "room_name": session_info.get("room_name"),
            "livekit_url": session_info.get("url"),
            "access_token": session_info.get("token"),
            "websocket_url": None,
        }

        # Validate required fields (matching Pipecat validation)
        if not session_data.get("room_name"):
            raise PinchException("Missing room_name in API response")
        if not session_data.get("livekit_url"):
            raise PinchException("Missing url in API response")
        if not session_data.get("access_token"):
            raise PinchException("Missing token in API response")

        return PinchSession(**session_data)

    async def end_session(self, session_id: str) -> None:
        """End a translation session.

        Args:
            session_id: The session ID to end.

        Raises:
            APIConnectionError: If the request fails after all retries
        """
        params = {"session_id": session_id}
        await self._post("/session/end", params, expect_data=False)

    async def _post(self, endpoint: str, payload: Dict[str, Any], expect_data: bool = True) -> Any:
        """Make a POST request to the Pinch API with retry logic.

        Args:
            endpoint: API endpoint path (without leading slash)
            payload: JSON payload for the request
            expect_data: Whether to expect JSON data in response (default: True)

        Returns:
            Response data as a dictionary or raw text if expect_data is False

        Raises:
            APIConnectionError: If the request fails after all retries
        """
        for i in range(self._conn_options.max_retry):
            try:
                async with self._session.post(
                    f"{self._api_url}{endpoint}",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=aiohttp.ClientTimeout(sock_connect=self._conn_options.timeout),
                ) as response:
                    if not response.ok:
                        text = await response.text()
                        raise APIStatusError(
                            "Server returned an error", status_code=response.status, body=text
                        )
                    if expect_data:
                        return await response.json()  # type: ignore
                    return await response.text()
            except Exception as e:
                if isinstance(e, APIConnectionError):
                    logger.warning("failed to call pinch api", extra={"error": str(e)})
                else:
                    logger.exception("failed to call pinch api")

                if i < self._conn_options.max_retry - 1:
                    await asyncio.sleep(self._conn_options.retry_interval)

        raise APIConnectionError("Failed to call Pinch API after all retries")

from __future__ import annotations

import asyncio
import json
import time
import weakref
from typing import Literal

import aiohttp
import numpy as np
from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.utils import audio as audio_utils

from .api import PinchAPI, PinchSessionRequest
from .api_proto import (
    Language,
    VoiceType,
    PINCH_INPUT_SAMPLE_RATE,
    PINCH_OUTPUT_SAMPLE_RATE,
    PINCH_TRANSLATION_AGENT_IDENTITY,
    DataMessageTypes,
)
from .log import logger


class RealtimeModel(llm.RealtimeModel):
    """Pinch real-time voice translation model using LiveKit room sessions"""

    def __init__(
        self,
        *,
        source_language: Language = "en-US",
        target_language: Language = "es-ES",
        voice_type: VoiceType = "female",
        enable_audio_output: bool = True,
        enable_video_output: bool = False,
    ) -> None:
        """
        Initializes a Pinch RealtimeModel for real-time voice translation.

        Environment Requirements:
        - Set the `PINCH_API_KEY` environment variable

        Args:
            source_language (Language): Source language for translation (e.g., "en", "es", "fr").
            target_language (Language): Target language for translation (e.g., "en", "es", "fr").
            voice_type (VoiceType): Voice type for translated audio ("male", "female", "custom").
            enable_audio_output (bool): Enable audio output from translation. Defaults to True.
            enable_video_output (bool): Enable video output (future feature). Defaults to False.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """
        # Validate required parameters
        if source_language == target_language:
            raise ValueError("source_language and target_language must be different")
        if enable_video_output:
            raise ValueError("Video output is not yet supported")

        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,  # Server handles turn detection
                user_transcription=True,
                auto_tool_reply_generation=False,
                audio_output=True,
                manual_function_calls=False,
            )
        )

        self._source_language = source_language
        self._target_language = target_language
        self._voice_type = voice_type
        self._enable_audio_output = enable_audio_output
        self._enable_video_output = enable_video_output

        self._sessions = weakref.WeakSet[RealtimeSession]()
        self._http_session: aiohttp.ClientSession | None = None

    def _get_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()
        return self._http_session

    def session(self) -> RealtimeSession:
        """Create a new realtime session"""
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        """Close the model"""
        if self._http_session:
            await self._http_session.close()
            self._http_session = None

    @property
    def source_language(self) -> Language:
        return self._source_language

    @property
    def target_language(self) -> Language:
        return self._target_language

    @property
    def voice_type(self) -> VoiceType:
        return self._voice_type


class RealtimeSession(llm.RealtimeSession):
    """Pinch real-time voice translation session using LiveKit rooms"""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._chat_ctx = llm.ChatContext.empty()

        # Audio stream setup
        self._bstream = audio_utils.AudioByteStream(
            PINCH_INPUT_SAMPLE_RATE,
            1,  # Mono audio
            samples_per_channel=PINCH_INPUT_SAMPLE_RATE // 20,  # 50ms chunks
        )

        # Session management
        self._main_atask = asyncio.create_task(self._main_task(), name="pinch-realtime-session")
        self._livekit_room: rtc.Room | None = None
        self._audio_source: rtc.AudioSource | None = None
        self._audio_track: rtc.LocalAudioTrack | None = None

        # Connection state
        self._session_lock = asyncio.Lock()
        self._connected = False
        self._pinch_session_active = False
        self._track_subscribed_fut = asyncio.Future[None]()

    async def _main_task(self) -> None:
        """Main task for managing the real-time connection"""
        try:
            # Create Pinch session
            session_request = PinchSessionRequest(
                source_language=self._model.source_language,
                target_language=self._model.target_language,
                voice_type=self._model.voice_type,
                enable_audio_output=self._model._enable_audio_output,
                enable_video_output=self._model._enable_video_output,
            )

            api = PinchAPI(
                session=self._model._get_http_session(),
            )

            pinch_session = await api.create_session(session_request)
            logger.info(f"Created Pinch session: {pinch_session.session_id}")

            # Connect to LiveKit room
            await self._connect_to_livekit_room(pinch_session)

            # Keep session alive
            while self._connected and self._livekit_room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
                await asyncio.sleep(1)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Pinch session error: {e}")
            self._emit_error(e, recoverable=False)
        finally:
            await self._cleanup()

    async def _connect_to_livekit_room(self, pinch_session) -> None:
        """Connect to the LiveKit room created by Pinch"""
        self._livekit_room = rtc.Room()

        @self._livekit_room.on("participant_connected")
        def on_participant_connected(participant: rtc.RemoteParticipant):
            if participant.identity == PINCH_TRANSLATION_AGENT_IDENTITY:
                logger.info("Pinch translation agent connected")
                self._pinch_session_active = True

        @self._livekit_room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            if participant.identity == PINCH_TRANSLATION_AGENT_IDENTITY:
                logger.info("Pinch translation agent disconnected")
                self._pinch_session_active = False

        @self._livekit_room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ):
            if track.kind == rtc.TrackKind.KIND_AUDIO and participant.identity == PINCH_TRANSLATION_AGENT_IDENTITY:
                # Handle translated audio
                audio_stream = rtc.AudioStream(track)
                asyncio.create_task(self._handle_translated_audio(audio_stream))

        @self._livekit_room.on("data_received")
        def on_data_received(data_packet: rtc.DataPacket):
            try:
                message_str = data_packet.data.decode("utf-8")
                message = json.loads(message_str)
                asyncio.create_task(self._handle_data_message(message))
            except Exception as e:
                logger.error(f"Error processing data message: {e}")

        # Connect to LiveKit room
        await self._livekit_room.connect(
            pinch_session.livekit_url,
            pinch_session.access_token,
            rtc.RoomOptions(auto_subscribe=True, dynacast=True),
        )

        # Set up audio source for sending user audio to Pinch
        self._audio_source = rtc.AudioSource(PINCH_INPUT_SAMPLE_RATE, 1)
        self._audio_track = rtc.LocalAudioTrack.create_audio_track(
            "user-audio", self._audio_source
        )
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE

        # Publish the track and wait for subscription
        publication = await self._livekit_room.local_participant.publish_track(self._audio_track, options)
        if not publication:
            raise RuntimeError("Failed to publish audio to Pinch")

        # Wait for the track to be subscribed
        await publication.wait_for_subscription()

        # Set the subscription future
        if not self._track_subscribed_fut.done():
            self._track_subscribed_fut.set_result(None)
        self._connected = True

    async def _handle_translated_audio(self, stream: rtc.AudioStream):
        """Handle translated audio from Pinch by creating a continuous generation"""
        try:
            # Create a continuous generation for the translation audio
            if not hasattr(self, '_translation_generation_created'):
                # Create channels for the generation
                message_ch = utils.aio.Chan[llm.MessageGeneration]()
                function_ch = utils.aio.Chan[llm.FunctionCall]()

                # Create the MessageGeneration for translation
                text_ch = utils.aio.Chan[str]()
                audio_ch = utils.aio.Chan[rtc.AudioFrame]()
                modalities_future = asyncio.Future[list[Literal["text", "audio"]]]()

                translation_generation = llm.MessageGeneration(
                    message_id=utils.shortuuid("translation_"),
                    text_stream=text_ch,
                    audio_stream=audio_ch,
                    modalities=modalities_future
                )

                # Set modalities for audio-only translation
                modalities_future.set_result(["audio"])

                # Store references
                self._translation_message_ch = message_ch
                self._translation_function_ch = function_ch
                self._translation_generation = translation_generation
                self._translation_audio_ch = audio_ch
                self._translation_text_ch = text_ch
                self._translation_generation_created = True

                # Emit generation created event
                from livekit.agents.llm.realtime import GenerationCreatedEvent
                generation_event = GenerationCreatedEvent(
                    message_stream=message_ch,
                    function_stream=function_ch,
                    user_initiated=False
                )
                self.emit("generation_created", generation_event)

                # Send the translation generation to the message channel
                message_ch.send_nowait(translation_generation)

            # Stream audio frames to the generation's audio channel
            async for frame_event in stream:
                audio_frame = frame_event.frame
                if audio_frame.data:
                    # Send to the generation's audio channel
                    self._translation_audio_ch.send_nowait(audio_frame)

        except Exception as e:
            logger.debug(f"Error handling translated audio: {type(e).__name__}: {e}")
            # Clean up on error
            if hasattr(self, '_translation_audio_ch'):
                self._translation_audio_ch.close()
            if hasattr(self, '_translation_text_ch'):
                self._translation_text_ch.close()
            if hasattr(self, '_translation_message_ch'):
                self._translation_message_ch.close()
            if hasattr(self, '_translation_function_ch'):
                self._translation_function_ch.close()

    async def _handle_data_message(self, message: dict) -> None:
        """Handle data messages from Pinch"""
        msg_type = message.get("type")

        if msg_type == DataMessageTypes.ORIGINAL_TRANSCRIPT:
            text = message.get("text", "")
            is_final = message.get("is_final", True)
            self._handle_original_transcript(text, is_final)

        elif msg_type == DataMessageTypes.TRANSLATED_TRANSCRIPT:
            text = message.get("text", "")
            is_final = message.get("is_final", True)
            self._handle_translated_transcript(text, is_final)

        elif msg_type == DataMessageTypes.SESSION_STARTED:
            self._pinch_session_active = True
            logger.info("Pinch session started")

        elif msg_type == DataMessageTypes.SESSION_ENDED:
            self._pinch_session_active = False
            logger.info("Pinch session ended")

    def _handle_original_transcript(self, text: str, is_final: bool):
        """Handle original transcript"""
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=utils.shortuuid("original_"),
                transcript=text,
                is_final=is_final,
            ),
        )
        # Add to chat context
        self._chat_ctx.add_message(role="user", content=text)

    def _handle_translated_transcript(self, text: str, is_final: bool):
        """Handle translated transcript"""
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=utils.shortuuid("translated_"),
                transcript=text,
                is_final=is_final,
            ),
        )
        # Add translation to chat context
        self._chat_ctx.add_message(role="assistant", content=text)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        """Push audio frame to Pinch for translation"""
        if (not self._connected or
            not self._audio_source or
            not self._livekit_room or
            self._livekit_room.connection_state != rtc.ConnectionState.CONN_CONNECTED or
            not self._audio_track):
            return

        # Schedule audio capture asynchronously to avoid blocking
        asyncio.create_task(self._capture_audio_frame(frame))

    async def _capture_audio_frame(self, frame: rtc.AudioFrame) -> None:
        """Capture audio frame after ensuring track is subscribed"""
        try:
            # Wait for track to be subscribed before capturing frames
            await self._track_subscribed_fut

            # Check if audio is already in the correct format (16kHz mono)
            if (frame.sample_rate == PINCH_INPUT_SAMPLE_RATE and
                frame.num_channels == 1):
                # Audio is already in correct format, send directly
                await self._audio_source.capture_frame(frame)
            else:
                # Resample audio to correct format
                for f in self._resample_audio(frame):
                    # Process in chunks for LiveKit
                    for nf in self._bstream.write(f.data.tobytes()):
                        audio_frame = rtc.AudioFrame(
                            data=nf.data.tobytes(),
                            sample_rate=PINCH_INPUT_SAMPLE_RATE,
                            num_channels=1,
                            samples_per_channel=len(nf.data.tobytes()) // 2,
                        )
                        # Send via LiveKit audio track
                        await self._audio_source.capture_frame(audio_frame)
        except Exception as e:
            # Log error but don't crash - audio might still work
            logger.debug(f"Error sending audio to Pinch (may still work): {e}")

    def _resample_audio(self, frame: rtc.AudioFrame):
        """Resample audio to 16kHz mono if needed"""
        # Check if resampling is needed
        if frame.sample_rate == PINCH_INPUT_SAMPLE_RATE and frame.num_channels == 1:
            # Already in correct format
            yield frame
            return

        # Convert audio data to numpy array
        audio_data = np.frombuffer(frame.data, dtype=np.int16)

        # Reshape if stereo (assume interleaved)
        if frame.num_channels == 2:
            audio_data = audio_data.reshape(-1, 2)
            # Convert to mono by averaging channels
            audio_data = audio_data.mean(axis=1).astype(np.int16)
        elif frame.num_channels > 2:
            # For more than 2 channels, just take the first channel
            audio_data = audio_data.reshape(-1, frame.num_channels)[:, 0]

        # Resample if sample rate is different
        if frame.sample_rate != PINCH_INPUT_SAMPLE_RATE:
            # Simple linear interpolation resampling
            # Calculate new length
            new_length = int(len(audio_data) * PINCH_INPUT_SAMPLE_RATE / frame.sample_rate)
            if new_length > 0:
                # Create index array for resampling
                indices = np.linspace(0, len(audio_data) - 1, new_length)
                audio_data = np.interp(indices, np.arange(len(audio_data)), audio_data).astype(np.int16)

        # Yield the resampled frame
        yield rtc.AudioFrame(
            data=audio_data.tobytes(),
            sample_rate=PINCH_INPUT_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=len(audio_data)
        )

    async def _cleanup(self) -> None:
        """Clean up resources"""
        try:
            if self._livekit_room and self._livekit_room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
                await self._livekit_room.disconnect()
            self._connected = False
            self._pinch_session_active = False
        except Exception as e:
            logger.debug(f"Error during cleanup: {e}")

    async def aclose(self) -> None:
        """Close the session"""
        if self._main_atask:
            self._main_atask.cancel()
            try:
                await self._main_atask
            except asyncio.CancelledError:
                pass

        # Clean up translation generation
        if hasattr(self, '_translation_audio_ch'):
            self._translation_audio_ch.close()
        if hasattr(self, '_translation_text_ch'):
            self._translation_text_ch.close()
        if hasattr(self, '_translation_message_ch'):
            self._translation_message_ch.close()
        if hasattr(self, '_translation_function_ch'):
            self._translation_function_ch.close()

        await self._cleanup()

    # Required interface methods (simplified for translation)
    async def update_instructions(self, instructions: str) -> None:
        """Not used for translation"""
        pass

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """Update chat context"""
        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[llm.FunctionTool | llm.RawFunctionTool]) -> None:
        """Not used for translation"""
        pass

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return llm.ToolContext.empty()

    def generate_reply(self, *, instructions=None):
        """Not used for translation - audio is processed automatically"""
        fut = asyncio.Future()
        fut.set_exception(llm.RealtimeError("generate_reply not supported for translation"))
        return fut

    def start_user_activity(self) -> None:
        """Not needed - server handles activity detection"""
        pass

    def interrupt(self) -> None:
        """Not needed for translation"""
        pass

    def truncate(self, *, message_id: str, modalities, audio_end_ms: int, audio_transcript=None) -> None:
        """Not supported"""
        pass

    def commit_audio(self) -> None:
        """Not needed"""
        pass

    def clear_audio(self) -> None:
        """Not needed"""
        pass

    def push_video(self, frame: rtc.VideoFrame) -> None:
        """Not yet supported for translation"""
        pass

    def update_options(self, *, tool_choice=None) -> None:
        """Not implemented yet"""
        pass

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        """Emit an error event"""
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )

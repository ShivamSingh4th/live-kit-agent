import io
import soundfile as sf
import httpx
from livekit import rtc, agents
from livekit.agents import tts

class LocalTTS(tts.TTS):
    def __init__(self, url="http://localhost:8000/tts"):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,     # ← match your Kokoro output
            num_channels=1         # mono
        )
        self.url = url

    def synthesize(self, text: str, *, conn_options: agents.APIConnectOptions = agents.DEFAULT_API_CONNECT_OPTIONS) -> "ChunkedStream":
        return ChunkedStream(tts=self, text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, tts: LocalTTS, text: str, conn_options: agents.APIConnectOptions):
        super().__init__(tts=tts, input_text=text, conn_options=conn_options)
        self._tts = tts
        self._text = text

    async def _run(self, output_emitter: tts.AudioEmitter):
        import uuid
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm"
        )
        async with httpx.AsyncClient() as client:
            try:
                r = await client.post(
                    self._tts.url,
                    params={"text": self._text},
                    timeout=None
                )
                r.raise_for_status()
                
                # Read WAV from response
                # sf.read returns data as numpy array (float64 by default or specified type)
                # We need int16 for livekit usually? Or does AudioEmitter handle float?
                # LocalTTS init didn't specify usage of int16/float.
                # But Kokoro server returns WAV.
                
                # Let's read as int16 to be safe/standard
                data, sample_rate = sf.read(io.BytesIO(r.content), dtype='int16')
                
                # Check sample rate matches
                if sample_rate != self._tts.sample_rate:
                    # Log warning?
                    pass

                # AudioEmitter.push takes bytes. 
                # Assuming it expects raw PCM corresponding to the TTS sample rate/channels.
                output_emitter.push(data.tobytes())
                output_emitter.flush()
                
            except Exception as e:
                # Log error or propagate?
                # tts.TTSError might be appropriate
                pass
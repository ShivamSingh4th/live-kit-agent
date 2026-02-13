from fastapi import FastAPI, Response, HTTPException
from kokoro_onnx import Kokoro
import soundfile as sf
import io
import os
import sys

# Import functions from kokoro_tts
from kokoro_tts import (
    chunk_text,
    process_chunk_sequential
)

app = FastAPI()

# Initialize Kokoro
# Assuming models are in current directory
model_path = "kokoro-v1.0.onnx"
voices_path = "voices-v1.0.bin"

if not os.path.exists(model_path) or not os.path.exists(voices_path):
    print(f"Error: Model files not found. Expected {model_path} and {voices_path}")
    # We continue, but it might fail later

kokoro = Kokoro(model_path, voices_path)

@app.post("/tts")
async def tts(text: str, voice: str = "af_sarah", lang: str = "en-us", speed: float = 1.0):
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        # Language validation
        supported_languages = set(kokoro.get_languages())
        if lang not in supported_languages:
             raise HTTPException(status_code=400, detail=f"Unsupported language: {lang}. Supported: {', '.join(sorted(supported_languages))}")
             
        # Voice validation
        supported_voices = set(kokoro.get_voices())
        # Check for blending vs single voice
        if ',' in voice:
             # Basic check for blended voices
             voices = voice.split(',')
             for v_entry in voices:
                 v_name = v_entry.split(':')[0] if ':' in v_entry else v_entry
                 if v_name not in supported_voices:
                     raise HTTPException(status_code=400, detail=f"Unsupported voice in blend: {v_name}")
        elif voice not in supported_voices:
             raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}. Supported: {', '.join(sorted(supported_voices))}")

        # Use helper from kokoro_tts to chunk text
        chunks = chunk_text(text, initial_chunk_size=1000)
        
        all_samples = []
        sample_rate = None
        
        for chunk in chunks:
             # Process chunk
             samples, sr = process_chunk_sequential(chunk, kokoro, voice, speed, lang)
             if samples is not None:
                 if sample_rate is None:
                     sample_rate = sr
                 all_samples.extend(samples)
        
        if not all_samples:
            raise HTTPException(status_code=500, detail="Failed to generate audio")
            
        # Convert to WAV
        buffer = io.BytesIO()
        sf.write(buffer, all_samples, sample_rate, format='WAV')
        buffer.seek(0)
        
        return Response(content=buffer.read(), media_type="audio/wav")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("index:app", host="0.0.0.0", port=8000, reload=True)

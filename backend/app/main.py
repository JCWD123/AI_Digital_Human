from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uuid
import os
from .tasks import batch_tts

app = FastAPI()

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建静态文件目录并挂载静态文件服务
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

class TTSRequest(BaseModel):
    text: str

class TTSResponse(BaseModel):
    audio_url: str
    subtitles: List[dict]

@app.post("/tts", response_model=TTSResponse)
async def synthesize_tts(req: TTSRequest):
    try:
        from .tts.inference import TTSEngine
        
        # 初始化TTS引擎（实际应用中应该在启动时初始化）
        if not hasattr(app.state, 'tts_engine'):
            app.state.tts_engine = TTSEngine()
        
        audio_id = str(uuid.uuid4())
        audio_filename = f"{audio_id}.wav"
        audio_path = f"static/{audio_filename}"

        # 使用自定义TTS引擎生成音频
        # 目前使用虚拟音频，后续可以替换为真实的模型推理
        audio_path, duration = app.state.tts_engine.create_dummy_audio(
            req.text, audio_path
        )
        
        # 获取字幕对齐信息
        alignment_info = app.state.tts_engine.get_alignment_info(req.text)

        return TTSResponse(
            audio_url=f"http://localhost:8000/static/{audio_filename}", 
            subtitles=alignment_info
        )
    
    except Exception as e:
        # 如果TTS失败，回退到简单的提示音
        import math
        import struct
        
        audio_id = str(uuid.uuid4())
        audio_filename = f"{audio_id}.wav"
        audio_path = f"static/{audio_filename}"

        # 创建一个简单的提示音
        sample_rate = 22050
        duration = 1  # 1秒
        num_samples = sample_rate * duration
        
        # 创建WAV文件头
        wav_header = bytearray()
        wav_header.extend(b'RIFF')
        wav_header.extend((36 + num_samples * 2).to_bytes(4, 'little'))
        wav_header.extend(b'WAVE')
        wav_header.extend(b'fmt ')
        wav_header.extend((16).to_bytes(4, 'little'))
        wav_header.extend((1).to_bytes(2, 'little'))  # PCM
        wav_header.extend((1).to_bytes(2, 'little'))  # 单声道
        wav_header.extend(sample_rate.to_bytes(4, 'little'))
        wav_header.extend((sample_rate * 2).to_bytes(4, 'little'))
        wav_header.extend((2).to_bytes(2, 'little'))
        wav_header.extend((16).to_bytes(2, 'little'))
        wav_header.extend(b'data')
        wav_header.extend((num_samples * 2).to_bytes(4, 'little'))
        
        with open(audio_path, "wb") as f:
            f.write(wav_header)
            
            # 生成简单的蜂鸣声
            for i in range(num_samples):
                time = i / sample_rate
                sample_value = int(0.3 * 32767 * math.sin(2 * math.pi * 800 * time))
                f.write(struct.pack('<h', sample_value))

        return TTSResponse(
            audio_url=f"http://localhost:8000/static/{audio_filename}", 
            subtitles=[{"word": f"TTS错误: {str(e)}", "start": 0.0, "end": 1.0}]
        )

@app.post("/batch")
async def batch_render(scripts: List[TTSRequest]):
    task = batch_tts.delay([s.dict() for s in scripts])
    return {"task_id": task.id}

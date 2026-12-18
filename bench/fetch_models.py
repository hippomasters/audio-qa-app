from huggingface_hub import snapshot_download
from pathlib import Path
import time,traceback
models=['CohereLabs/cohere-transcribe-2.0','nvidia/Nemotron-3-Diarization','Systran/faster-whisper-large-v3','pyannote/speaker-diarization-community-1']
for m in models:
    for attempt in range(12):
        try:
            print(m,'attempt',attempt+1,flush=True)
            path=snapshot_download(m, token=(Path.home()/'.config/audio-qa/hf_token').read_text().strip() if m.startswith('pyannote/') else False, allow_patterns=['*.json','*.jinja','*.safetensors','*.yaml','*.bin','*.npz','*.txt','*.model'],max_workers=2)
            print('COMPLETE',m,path,flush=True)
            break
        except Exception as e:
            print('ERROR',m,type(e).__name__,flush=True)
            time.sleep(10)
    else: raise RuntimeError('Download retries exhausted: '+m)

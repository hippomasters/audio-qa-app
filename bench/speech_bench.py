"""Isolated CUDA latency measurements; see bench/README.md."""
import argparse
import ctypes
import json
import os
import subprocess
import threading
import time
from pathlib import Path

MODELS = {
    'cohere': 'CohereLabs/cohere-transcribe-2.0',
    'nemotron': 'nvidia/Nemotron-3-Diarization',
    'whisper': 'Systran/faster-whisper-large-v3',
    'pyannote': 'pyannote/speaker-diarization-community-1',
}
PATTERNS = ['*.json','*.jinja','*.safetensors','*.yaml','*.bin','*.npz','*.txt','*.model']

class Memory(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]

class Monitor:
    def __init__(self):
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle = ctypes.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)))
        self.stop = threading.Event()
        self.peak = self.read()
        self.thread = threading.Thread(target=self.loop, daemon=True)
    @staticmethod
    def check(rc):
        if rc: raise RuntimeError(f'NVML returned {rc}')
    def read(self):
        m = Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(m)))
        return m.used / 2**20
    def loop(self):
        while not self.stop.wait(.02): self.peak = max(self.peak, self.read())
    def __enter__(self):
        self.thread.start()
        return self
    def __exit__(self, *args):
        self.peak = max(self.peak, self.read())
        self.stop.set()
        self.thread.join()
        self.check(self.lib.nvmlShutdown())

def load(name, torch):
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODELS[name], local_files_only=True, allow_patterns=PATTERNS)
    print('MODEL_PATH', path, flush=True)
    if name == 'whisper':
        from faster_whisper import WhisperModel
        model = WhisperModel(path, device='cuda', compute_type='float16', cpu_threads=4)
        def infer(audio):
            segments, info = model.transcribe(audio, language='en', beam_size=5, word_timestamps=True, vad_filter=False)
            out = [{'start': s.start, 'end': s.end, 'text': s.text,
                    'words': [{'start':w.start,'end':w.end,'word':w.word} for w in (s.words or [])]} for s in segments]
            return out
        return infer
    if name == 'pyannote':
        from pyannote.audio import Pipeline
        model = Pipeline.from_pretrained(path).to(torch.device('cuda'))
        def infer(audio):
            result = model({'waveform': torch.from_numpy(audio)[None], 'sample_rate':16000})
            return [{'start':s.start,'end':s.end,'speaker':speaker} for s, _, speaker in result.speaker_diarization.itertracks(yield_label=True)]
        return infer
    from transformers import AutoModelForAudioFrameClassification, AutoModelForSpeechSeq2Seq, AutoProcessor
    processor = AutoProcessor.from_pretrained(path)
    if name == 'cohere':
        model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16, device_map='cuda', use_kernels=False).eval()
        def infer(audio):
            out = []
            # Fixed non-overlapping 30 s input chunks keep batch size 1 on the 8 GiB GPU.
            for start in range(0, len(audio), 30*16000):
                batch = processor.apply_transcription_request(audio[start:start+30*16000], language='en', transcript_mode='verbatim').to(model.device,dtype=model.dtype)
                output = model.generate(**batch, return_alignment_logits=True)
                texts = processor.decode(output.sequences, skip_special_tokens=True)
                aligned = processor.align_word_timestamps(texts, output.alignment_logits, batch['attention_mask'], language='en',audio_chunk_index=batch['audio_chunk_index'])
                out.append({'offset': start/16000,'text':texts,'alignment':aligned})
                del output,batch
            return out
        return infer
    model = AutoModelForAudioFrameClassification.from_pretrained(path, device_map='cuda', use_kernels=False).eval()
    def infer(audio):
        inputs = processor(audio,sampling_rate=16000).to(model.device,dtype=model.dtype)
        logits = model(**inputs).logits
        return processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
    return infer

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit-seconds',type=float)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    import numpy as np
    ffmpeg=Path.home()/'.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg'
    cmd=[str(ffmpeg),'-v','error','-i',str(a.audio)]
    if a.limit_seconds: cmd+=['-t',str(a.limit_seconds)]
    cmd+=['-f','f32le','-ac','1','-ar','16000','pipe:1']
    audio=np.frombuffer(subprocess.check_output(cmd),dtype=np.float32).copy()
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.init()
    torch.cuda.synchronize()
    duration=len(audio)/16000
    torch.cuda.reset_peak_memory_stats()
    with Monitor() as mem:
        begin=time.perf_counter()
        infer=load(a.model,torch)
        torch.cuda.synchronize()
        load_s=time.perf_counter()-begin
    load_peak=mem.peak
    for mode in ['cold','warm']:
        torch.cuda.reset_peak_memory_stats()
        with Monitor() as mem:
            torch.cuda.synchronize()
            begin=time.perf_counter()
            with torch.inference_mode(): result=infer(audio)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-begin
        if not result: raise RuntimeError('Empty output')
        r={'audio':str(a.audio),'model':a.model,'mode':mode,'audio_s':duration,'load_s':load_s if mode=='cold' else 0.,'processing_s':elapsed,'rtf':elapsed/duration,'load_peak_device_MiB':load_peak if mode=='cold' else None,'peak_device_MiB':mem.peak,'torch_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'output_items':len(result)}
        stem=a.model+'-'+a.audio.stem+'-'+mode
        (a.output/(stem+'.json')).write_text(json.dumps(r,indent=2)+'\n')
        (a.output/(stem+'-output.json')).write_text(json.dumps(result,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
        print('RESULT '+json.dumps(r),flush=True)
if __name__=='__main__': main()

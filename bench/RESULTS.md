# Measured results

Laptop: RTX 4070 Laptop GPU (8188 MiB), i7-13700HX, driver 620.85.02. Fans at max (`omen-fanmax`).
All numbers are measured, single run per row (cold = first inference in the process, warm = second). Definitions: `bench/README.md`.
Raw logs: `bench/logs/full-*.log`, `bench/logs/full/*.json`. Run date 2026-12-15.

| Group | Model | Audio | Audio s | Load s | Cold proc s | Cold RTF | Warm proc s | Warm RTF | Load peak VRAM MiB | Infer peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| Speech stack (decided) | Cohere Transcribe 2.0 (ASR, BF16) | Test.mp3 | 759.2 | 6.85 | 19.91 | 0.0262 | 19.01 | 0.0250 | 4646 | 4802 |
| Speech stack (decided) | Cohere Transcribe 2.0 (ASR, BF16) | AMI IS1009a | 838.8 | 2.69 | 14.86 | 0.0177 | 15.09 | 0.0180 | 4646 | 4802 |
| Speech stack (decided) | Nemotron-3-Diarization (FP32) | Test.mp3 | 759.2 | 1.83 | 1.25 | 0.0016 | 1.08 | 0.0014 | 1032 | 1054 |
| Speech stack (decided) | Nemotron-3-Diarization (FP32) | AMI IS1009a | 838.8 | 1.69 | 1.45 | 0.0017 | 1.21 | 0.0014 | 1032 | 1054 |
| Baseline | faster-whisper large-v3 (ASR, FP16) | Test.mp3 | 759.2 | 2.64 | 62.90 | 0.0828 | 63.01 | 0.0830 | 3482 | 4524 |
| Baseline | faster-whisper large-v3 (ASR, FP16) | AMI IS1009a | 838.8 | 2.73 | 85.49 | 0.1019 | 91.67 | 0.1093 | 3482 | 5516 |
| Baseline | pyannote community-1 | Test.mp3 | 759.2 | 3.09 | 20.25 | 0.0267 | 20.02 | 0.0264 | 560 | 2720 |
| Baseline | pyannote community-1 | AMI IS1009a | 838.8 | 2.61 | 22.39 | 0.0267 | 22.15 | 0.0264 | 560 | 2720 |

VRAM = total GPU 0 memory in use (NVML, 20 ms samples), including CUDA context and desktop. Not model-only.
RTF = processing s / audio s.
ASR and diarization are timed separately; no combined pipeline run was measured.

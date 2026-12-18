"""Write eval/data/audio/<meeting>.wav from the cached AMI parquet export (offline).

The parquet rows carry no meeting id. A row matches a meeting when its first and last
speech time agree with the reference (first speech within 1 s, last within 2 s).
Run:  python eval/prepare_audio.py   (needs pyarrow and soundfile)
"""
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MEETINGS = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]


def main() -> None:
    refs = {m: json.loads((DATA / m / "reference.json").read_text()) for m in MEETINGS}
    out_dir = DATA / "audio"
    out_dir.mkdir(exist_ok=True)
    found: set[str] = set()
    for pfile in sorted((DATA / "raw" / "hf_ami_ihm_test").glob("*.parquet")):
        for batch in pq.ParquetFile(pfile).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            if not row["timestamps_start"]:
                continue
            first, last = min(row["timestamps_start"]), max(row["timestamps_end"])
            for m, ref in refs.items():
                if m in found:
                    continue
                if abs(first - ref["segments"][0]["start"]) < 1.0 and abs(last - ref["duration"]) < 2.0:
                    data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
                    if data.ndim > 1:
                        raise SystemExit(f"{m}: expected mono audio, got shape {data.shape}")
                    sf.write(out_dir / f"{m}.wav", data, sr, subtype="PCM_16")
                    print(f"{m}: {pfile.name}, {len(data) / sr:.2f} s at {sr} Hz")
                    found.add(m)
    missing = set(MEETINGS) - found
    if missing:
        raise SystemExit(f"no audio match for: {sorted(missing)}")


if __name__ == "__main__":
    main()

import pyarrow.parquet as pq,io,soundfile as sf,json,hashlib
from pathlib import Path
r=json.loads(Path('eval/data/IS1009a/reference.json').read_text());print('REFERENCE',r['segments'][0]['start'],r['duration'])
existing,sr=sf.read('bench/audio/IS1009a.wav',dtype='int16');print('AUDIO',existing.shape,sr,hashlib.sha256(Path('bench/audio/IS1009a.wav').read_bytes()).hexdigest())
for p in Path('eval/data/raw/hf_ami_ihm_test').glob('*.parquet'):
 for i,b in enumerate(pq.ParquetFile(p).iter_batches(batch_size=1)):
  row=b.to_pylist()[0];start=min(row['timestamps_start']);end=max(row['timestamps_end'])
  if abs(start-r['segments'][0]['start'])<1 and abs(end-r['duration'])<2:
   data,rate=sf.read(io.BytesIO(row['audio']['bytes']),dtype='int16');print('MATCH',p,i,start,end,data.shape,rate,'PCM_EQUAL',bool((data==existing).all()))

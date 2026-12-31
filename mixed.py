from weight_codec import quantize
import struct,json,hashlib,array
from pathlib import Path
OUT=Path('results')
def mixed(seed):
    buf=(OUT/f'baseline_{seed}.bin').read_bytes()
    pos=4+struct.unpack_from('<I',buf)[0]
    rows=json.loads(buf[4:pos])
    parts=[]
    for row in rows:
        k,dtype,shape,mode,n=row
        raw=buf[pos:pos+n]
        pos+=n
        if len(shape)>=2:
            raw=quantize(array.array('f',raw).tolist(),4 if k in ['8.weight','12.weight'] else 8)
            row[3:]=['int',len(raw)]
        parts.append(raw)
    meta=json.dumps(rows,separators=(',',':')).encode()
    result=struct.pack('<I',len(meta))+meta+b''.join(parts)
    print(seed,len(result),hashlib.sha256(result).hexdigest())
    path=OUT/f'mixed_{seed}.bin'
    path.write_bytes(result)
    return path

if __name__=='__main__':
    import study as s,pandas as pd
    splits=s.data()
    rows=[]
    for seed in s.SEEDS:
        path=mixed(seed)
        for split in ['val','test']:
            metrics=s.evaluate_file(path,s.DataLoader(s.Tiles(splits[split]),batch_size=256))
            rows.append(dict(seed=seed,split=split,bytes=path.stat().st_size,**metrics))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'mixed.csv',index=False)
    print(frame)

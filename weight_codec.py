"""Pure Python storage for compressed weights. Include architecture, buffers
and uncompressed tensors separately when measuring whole model checkpoints."""
from array import array
import math
import struct


def quantize(values, bits):
    """Symmetric per-tensor quantization, packed least significant bits first."""
    if bits not in (2, 4, 8):
        raise ValueError('choose 2, 4 or 8 bits')
    limit = (1 << (bits - 1)) - 1
    scale = (max(map(abs, values), default=0) or 1.) / limit
    payload = bytearray((len(values)*bits+7)//8)
    for i, x in enumerate(values):
        code = round(x/scale) + limit
        payload[i*bits//8] |= code << (i*bits%8)
    return struct.pack('<BId', bits, len(values), scale) + payload


def dequantize(blob):
    bits, count, scale = struct.unpack_from('<BId', blob)
    limit = (1 << (bits-1)) - 1
    return array('f', ((((blob[13+i*bits//8] >> (i*bits%8)) & (2*limit+1))
                         - limit)*scale for i in range(count)))


def sparse(values):
    """One mask bit per position and one float32 per surviving weight."""
    mask = bytearray((len(values)+7)//8)
    kept = array('f')
    for i,x in enumerate(values):
        if x:
            mask[i//8] |= 1 << (i%8)
            kept.append(x)
    return struct.pack('<I',len(values)) + mask + kept.tobytes()


def restore(blob):
    n, = struct.unpack_from('<I',blob)
    kept = iter(array('f',blob[4+(n+7)//8:]))
    return array('f',(next(kept) if blob[4+i//8] & (1 << (i%8)) else 0.
                      for i in range(n)))


if __name__ == '__main__':
    import random
    rng = random.Random(146)
    for n in range(101):
        for xs in [array('f',[0]*n), array('f',(rng.uniform(-1,1) if i%3 else 0 for i in range(n)))]:
            assert restore(sparse(xs)) == xs
            for bits in (2,4,8):
                blob = quantize(xs,bits)
                out = dequantize(blob)
                assert len(out)==n and len(blob)==13+math.ceil(n*bits/8)
                bound = max(map(abs,xs),default=0)/(2**bits-2)
                assert all(abs(x-y)<=bound+1e-7 for x,y in zip(xs,out))
    print('202 sparse and 606 quantized round trips passed')

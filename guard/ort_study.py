"""V2 ONNX inference, static quantization and serial batch-one CPU benchmark."""
import csv
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort

OUT = Path('artifacts/study')
MODELS = ['yolo11n', 'yolo11s', 'yolo11n-int8', 'yolo11s-int8']
SIZE = 512
cv2.setNumThreads(1)


def rows(split):
    with open(f'data/v2/{split}.csv', encoding='utf8') as f:
        return list(csv.DictReader(f))


def load(row):
    raw = Path(row['image']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(row['image'])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), 1)


def prepare(im):
    h,w = im.shape[:2]
    r = SIZE/max(h,w)
    a,b = round(w*r), round(h*r)
    x,y = (SIZE-a)//2, (SIZE-b)//2
    canvas = np.full((SIZE,SIZE,3),114,np.uint8)
    canvas[y:y+b,x:x+a] = cv2.resize(im,(a,b))
    return np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)[None],np.float32)/255, (x,y,a,b)


def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(OUT/(name+'.onnx')),opts,providers=['CPUExecutionProvider'])


def quantize():
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    candidates = rows('train')
    assert all(r['split']=='train' for r in candidates)
    chosen = random.Random(341).sample(candidates,48)
    (OUT/'quantization-inputs.json').write_text(json.dumps([r['sha256'] for r in chosen]))
    class Reader(CalibrationDataReader):
        def __init__(self):
            self.stream = iter(chosen)

        def get_next(self):
            row = next(self.stream,None)
            return None if row is None else {'images':prepare(load(row))[0]}

    for name in MODELS[:2]:
        path = OUT/(name+'-int8.onnx')
        quantize_static(str(OUT/(name+'.onnx')),str(path),Reader(),
                        quant_format=QuantFormat.QDQ,per_channel=True,
                        activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,
                        op_types_to_quantize=['Conv'])
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        assert any(n.op_type=='QuantizeLinear' for n in graph.graph.node)
        assert any(t.data_type==onnx.TensorProto.INT8 for t in graph.graph.initializer)
        print('Verified QDQ',path,flush=True)


def benchmark():
    # Interleave by round to reduce warmup and temperature bias.
    images = [prepare(load(r))[0] for r in random.Random(341).sample(rows('val'),40)]
    sessions = {name:session(name) for name in MODELS}
    timings = {name:[] for name in MODELS}
    for n in range(50):
        order = MODELS.copy()
        random.Random(341+n).shuffle(order)
        for name in order:
            args = {'images':images[n%40]}
            begin = perf_counter_ns()
            raw = sessions[name].run(None,args)[0]
            ms = (perf_counter_ns()-begin)/1e6
            assert raw.shape==(1,15,5376) and np.isfinite(raw).all()
            if n>=10:
                timings[name].append(ms)
    result = {k:dict(ms=v,p50=float(np.median(v)),p95=float(np.percentile(v,95)),
                     bytes=(OUT/(k+'.onnx')).stat().st_size) for k,v in timings.items()}
    (OUT/'latency.json').write_text(json.dumps(result,indent=2))
    for k,v in result.items():
        print(k,v['p50'],v['p95'])


if __name__=='__main__':
    quantize()
    benchmark()

"""Create two attributed, silent classroom excerpts. See docs/VIDEO.md."""
import shutil
import subprocess
import sys
from pathlib import Path
import imageio_ffmpeg
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard.session import Video
from guard.recording import Recording

torch.set_num_threads(4)
folder = Path('artifacts/demos')
folder.mkdir(exist_ok=True)
for name, start, length in [('cim',7,11),('handling',83,9)]:
    path = folder/(name+'.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-ss',str(start),
                    '-i','tmp/cim.webm','-t',str(length),'-an','-vf','fps=12','-c:v','libx264',
                    '-pix_fmt','yuv420p','-metadata','artist=oxcell Lacuna',
                    '-metadata','comment=CIM Basic Surgical Instruments | CC BY 3.0 | Wikimedia Commons | silent excerpt',
                    str(path)],check=True)
    stream = Video(str(path), 'artifacts/models/yolo11s-v2-seed17-mixed-best.pt')
    rec = Recording(stream.fps,stream.frame_count)
    try:
        while (item:=stream.read((.055,.055,.94,.95))) is not None:
            rec.write(*item,stream.index)
        rec.finish()
        assert rec.frames==length*12
        shutil.copyfile(rec.path,folder/(name+'-review.mp4'))
        print(name,rec.frames,stream.engine.initial,stream.engine.current,flush=True)
    finally:
        stream.close()
        rec.discard()

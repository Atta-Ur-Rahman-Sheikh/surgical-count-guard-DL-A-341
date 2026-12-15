"""Build a standalone public Streamlit release. Never copy the whole workspace."""
from pathlib import Path
import hashlib
import shutil
import json

dest = Path('tmp/streamlit-release')
dest.mkdir(exist_ok=True, parents=True)
modules = '__init__ data demo frontend inspect_image inventory ort_study photo_count predictions recording scene session table_tracks video_ui'
paths = ['app.py','.streamlit/config.toml','annotations/classes.json',
         'artifacts/study/yolo11s.onnx','artifacts/study/frozen/protocol.json',
         'artifacts/models/yolo11s-v2-seed17-mixed-best.pt',
         'artifacts/models/yolo11n-v2-seed17-mixed-best.pt']
paths += ['guard/'+n+'.py' for n in modules.split()]
paths += ['frontend/'+n for n in '300.woff2 400.woff2 500.woff2 600.woff2 700.woff2 mono.woff2 archivo-OFL.txt martianmono-OFL.txt console.css console.html console.js scissors.svg shell.css'.split()]
paths += ['artifacts/demos/'+n+'.mp4' for n in ('cim','handling','cim-review','handling-review','revised-1','revised-2','revised-3')]
paths += ['artifacts/study/video-reference.json','artifacts/study/video-timeline.csv']
for name in paths:
    target=dest/name
    target.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(name,target)

def change(name, before, after):
    path=dest/name
    s=path.read_text(encoding="utf-8-sig")
    assert before in s, before
    path.write_text(s.replace(before,after), encoding='utf8')

change('app.py','import tempfile','''import os
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR="/tmp/countguard-yolo")
import tempfile''')
change('app.py','["Upload", "Local webcam", "Confidence check", "Demos"]','["Upload", "Confidence check", "Demos"]')
change('app.py','console()\nwith st.container','''console()
st.caption("Classroom demo · Use simulated images and videos only. Files are processed on this server. Live webcam mode is available in the local app.")
with st.container''')
change('frontend/console.html','Track a recording or webcam feed','Track an uploaded recording')
change('frontend/shell.css','1fr 1.25fr 1.6fr 1fr!important','1fr 1.6fr 1fr!important')
(dest/'requirements.txt').write_text("""--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.8.0+cpu
torchvision==0.23.0+cpu
streamlit==1.68.0
ultralytics==8.4.239
lap==0.5.14
opencv-python>=4.10
imageio-ffmpeg==0.6.0
onnxruntime==1.24.4
numpy>=1.26
pandas>=2.2
scipy>=1.11
pillow>=10
""")
(dest/'packages.txt').write_text('libgl1\nlibglib2.0-0\n')
(dest/'.gitignore').write_text('__pycache__/\n*.pyc\n.streamlit/secrets.toml\n')
(dest/'README.md').write_text("""# Count Guard
Public Streamlit deployment for a simulated classroom demonstration. Run app.py with Python 3.12. No clinical use. Keep trained models private. See the main project branch for the full study and dataset attribution.

Two silent video excerpts from [CIM Basic Surgical Instruments](https://commons.wikimedia.org/wiki/File:CIM_Basic_Surgical_Instruments.webm) by oxcell Lacuna, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), were resampled to 12 fps, with separate annotated versions. The recorded examples use the original pipeline. Uploading an excerpt uses the revised pipeline.
""",encoding='utf8')
protocol = json.loads((dest/'artifacts/study/frozen/protocol.json').read_text())
hashes={name:hashlib.sha256((dest/name).read_bytes()).hexdigest() for name in paths}
assert hashes['artifacts/study/yolo11s.onnx']==protocol['models']['yolo11s']
assert hashes['artifacts/models/yolo11s-v2-seed17-mixed-best.pt']=='349974de0e1adad9022e94c42d52e2a6219d6ff8e6593ff6ca73b9a8643fccae'
allowed=set(paths+['.gitignore','packages.txt','README.md','requirements.txt'])
for file in dest.rglob('*'):
    rel=file.relative_to(dest)
    if file.is_file() and rel.parts[0]!='.git' and '__pycache__' not in rel.parts:
        assert rel.as_posix() in allowed, rel
print(len(allowed),'release files')

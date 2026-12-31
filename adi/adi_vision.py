import os, torch, math
from collections import Counter
import numpy as np
import cv2
from ultralytics import YOLO
import easyocr

IMG = r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg"
img = cv2.imread(IMG)
assert img is not None, "no image"

# 1) YOLO detect
model = YOLO("yolov8n.pt")
res = model(IMG, verbose=False)[0]
names = res.names
detected = []
for box in res.boxes:
    cls=int(box.cls[0]); conf=float(box.conf[0])
    detected.append((names[cls], conf))
counts = Counter([n for n,c in detected])

# 2) EasyOCR
reader = easyocr.Reader(['en'], gpu=False, verbose=False)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
try:
    ocr = reader.readtext(gray, detail=0)
    texts = [t.strip() for t in ocr if isinstance(t,str) and t.strip()]
except Exception as e:
    texts = []
    print('OCR error:', e)

# 3) ADI WSP fusion (programmed, no training)
D=256
torch.manual_seed(0)
def hv(): return torch.sign(torch.randn(D))
concepts = {
    'person': hv(),
    'vehicle': hv(),
    'object': hv(),
    'text': hv(),
}
class_map = {'person':'person','bus':'vehicle','car':'vehicle','truck':'vehicle','bicycle':'vehicle','motorcycle':'vehicle','train':'vehicle'}
def bind(a,b): return a*b
def bundle(vecs):
    if not vecs: return torch.zeros(D)
    v=torch.stack(vecs).sum(0); return torch.sign(v)+(v==0).float()
scene_vecs=[]
for name,c in detected:
    ctype=class_map.get(name,'object')
    scene_vecs.append(bind(concepts[ctype], hv()))
scene = bundle(scene_vecs)
if texts:
    scene = bundle([scene, concepts['text']])

parts=[]
people = counts.get('person',0)
if people == 0:
    parts.append("I do not see any people.")
elif people == 1:
    parts.append("I see 1 person.")
else:
    parts.append(f"I see {people} people.")
others=[(n,c) for n,c in counts.items() if n!='person']
others.sort(key=lambda x:-x[1])
if others:
    obj_parts=[f"{c} {n}" + ("s" if c>1 else "") for n,c in others[:4]]
    parts.append("I also see " + ", ".join(obj_parts) + ".")
else:
    parts.append("I do not see other notable objects.")
if texts:
    parts.append("I can read text: " + ", ".join(texts[:5]) + ".")
else:
    parts.append("I do not see readable text.")

def sim(a,b): return float((a*b).mean())
activations = {k:round(sim(scene,v),3) for k,v in concepts.items()}
top = sorted(activations.items(), key=lambda x:-x[1])[:4]

print("== DETECTIONS ==")
for n,c in counts.most_common():
    print(f" {n}: {c}")
print("OCR:", texts[:8])
print("\n== ADI (WSP fusion) OUTPUT ==")
print(" ".join(parts))
print("\n== ADI CONCEPT ACTIVATIONS (top) ==")
print(top)

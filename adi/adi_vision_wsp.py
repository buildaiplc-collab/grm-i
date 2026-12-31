import torch, numpy as np, cv2
from collections import Counter
from ultralytics import YOLO
import easyocr

IMG = r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg"
img = cv2.imread(IMG)

# 1) YOLO detect
model = YOLO("yolov8n.pt")
res = model(IMG, verbose=False)[0]
names = res.names
detected = [(names[int(b.cls[0])], float(b.conf[0])) for b in res.boxes]
counts = Counter([n for n,c in detected])

# 2) EasyOCR
reader = easyocr.Reader(['en'], gpu=False, verbose=False)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
try:
    texts=[t.strip() for t in reader.readtext(gray, detail=0) if isinstance(t,str) and t.strip()]
except Exception:
    texts=[]

# 3) WSP: directly program weights (no training)
# feature vector: [person_count, vehicle_count, other_object_count, text_count, total_objects]
people=counts.get('person',0)
vehicles=sum(counts.get(k,0) for k in ['bus','car','truck','bicycle','motorcycle','train'])
others_total=sum(counts.values())-people-vehicles
text_count=len(texts)
x=torch.tensor([[people, vehicles, others_total, text_count, sum(counts.values())]], dtype=torch.float32)

# WSP-programmed concept weight matrix [concepts x features]
# concepts: person_present, multi_person, vehicle_present, text_present, scene_nonempty
W=torch.tensor([
    [1.0, 0.0, 0.0, 0.0, 0.0],  # person_present
    [1.0,-1.0, 0.0, 0.0, 0.0],  # multi_person (>1)
    [0.0, 1.0, 0.0, 0.0, 0.0],  # vehicle_present
    [0.0, 0.0, 0.0, 1.0, 0.0],  # text_present
    [0.0, 0.0, 0.0, 0.0, 1.0],  # scene_nonempty
], dtype=torch.float32)
b=torch.tensor([-0.5, -1.5, -0.5, -0.5, -0.5], dtype=torch.float32)  # thresholds

# WSP forward (no learning)
activations = torch.sigmoid(x @ W.T + b)[0]
labels=['person_present','multi_person','vehicle_present','text_present','scene_nonempty']
acts={labels[i]:round(float(activations[i]),3) for i in range(len(labels))}

# language generation driven by WSP activations
parts=[]
if acts['person_present']>0.5:
    parts.append(f"I see {people} people." if acts['multi_person']>0.5 else "I see 1 person.")
else:
    parts.append("I do not see any people.")
if acts['vehicle_present']>0.5:
    veh=[f"{counts[k]} {k}{'s' if counts[k]>1 else ''}" for k in ['bus','car','truck','bicycle','motorcycle','train'] if counts.get(k,0)>0]
    parts.append("I also see " + ", ".join(veh) + ".")
other_misc=[f"{c} {n}{'s' if c>1 else ''}" for n,c in counts.items() if n!='person' and n not in ['bus','car','truck','bicycle','motorcycle','train']]
if other_misc:
    parts.append("Other objects: " + ", ".join(other_misc) + ".")
if acts['text_present']>0.5:
    parts.append("I can read text: " + ", ".join(texts[:5]) + ".")
else:
    parts.append("I do not see readable text.")

print("== DETECTIONS ==")
for n,c in counts.most_common(): print(f" {n}: {c}")
print("OCR:", texts[:8])
print("\n== WSP WEIGHTS (programmed) ==")
print("W=\n", W.numpy())
print("b=", b.numpy())
print("features [person,vehicle,other,text,total]=", x.numpy().tolist()[0])
print("\n== ADI CONCEPT ACTIVATIONS (WSP) ==")
print(acts)
print("\n== ADI OUTPUT ==")
print(" ".join(parts))

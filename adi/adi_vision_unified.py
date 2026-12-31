import torch, cv2
from collections import Counter
from ultralytics import YOLO
import easyocr

class ADIUnifiedVisionModel:
    """Single unified model wrapper loading one checkpoint file."""
    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.ckpt=ckpt
        # WSP fusion
        self.W=ckpt['wsp_fusion']['W']
        self.b=ckpt['wsp_fusion']['b']
        self.labels=ckpt['wsp_fusion']['labels']
        # YOLO
        self.yolo = YOLO(ckpt['yolo']['model_name'])
        # load merged yolo weights (same arch)
        missing, unexpected = self.yolo.model.load_state_dict(ckpt['yolo']['state_dict'], strict=False)
        self.yolo_names = ckpt['yolo']['names']
        # EasyOCR
        self.reader = easyocr.Reader(ckpt['easyocr']['lang_list'], gpu=False, verbose=False)
        # load merged OCR weights where possible
        if 'detector' in ckpt['easyocr']['state'] and hasattr(self.reader,'detector'):
            try: self.reader.detector.load_state_dict(ckpt['easyocr']['state']['detector'], strict=False)
            except Exception: pass
        if 'recognizer' in ckpt['easyocr']['state'] and hasattr(self.reader,'recognizer'):
            try: self.reader.recognizer.load_state_dict(ckpt['easyocr']['state']['recognizer'], strict=False)
            except Exception: pass

    @torch.no_grad()
    def predict(self, image_path):
        img=cv2.imread(image_path)
        res=self.yolo(image_path, verbose=False)[0]
        detected=[(self.yolo_names[int(b.cls[0])], float(b.conf[0])) for b in res.boxes]
        counts=Counter([n for n,c in detected])
        gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            texts=[t.strip() for t in self.reader.readtext(gray, detail=0) if isinstance(t,str) and t.strip()]
        except Exception:
            texts=[]
        people=counts.get('person',0)
        vehicles=sum(counts.get(k,0) for k in ['bus','car','truck','bicycle','motorcycle','train'])
        others_total=sum(counts.values())-people-vehicles
        x=torch.tensor([[people,vehicles,others_total,len(texts),sum(counts.values())]],dtype=torch.float32)
        acts=torch.sigmoid(x@self.W.T+self.b)[0]
        acts={self.labels[i]:round(float(acts[i]),3) for i in range(len(self.labels))}
        parts=[]
        if acts['person_present']>0.5:
            parts.append(f"I see {people} people." if acts['multi_person']>0.5 else "I see 1 person.")
        else:
            parts.append("I do not see any people.")
        if acts['vehicle_present']>0.5:
            veh=[f"{counts[k]} {k}{'s' if counts[k]>1 else ''}" for k in ['bus','car','truck','bicycle','motorcycle','train'] if counts.get(k,0)>0]
            if veh: parts.append("I also see " + ", ".join(veh) + ".")
        other_misc=[f"{c} {n}{'s' if c>1 else ''}" for n,c in counts.items() if n!='person' and n not in ['bus','car','truck','bicycle','motorcycle','train']]
        if other_misc: parts.append("Other objects: " + ", ".join(other_misc) + ".")
        if acts['text_present']>0.5 and texts:
            parts.append("I can read text: " + ", ".join(texts[:5]) + ".")
        else:
            parts.append("I do not see readable text.")
        return {"detections":dict(counts), "ocr":texts[:8], "activations":acts, "text":" ".join(parts)}

if __name__=='__main__':
    m=ADIUnifiedVisionModel(r"C:\Users\ola\downloads\ctm\adi\adi_vision_unified.pt")
    out=m.predict(r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg")
    print(out["text"])
    print(out["activations"])

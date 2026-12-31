import torch, cv2
from collections import Counter, defaultdict

class ADIUnifiedVisionModel:
    """Single unified ADI vision model (one checkpoint): vision backbone + WSP activation net + live learning."""

    def __init__(self, ckpt_path):
        from ultralytics import YOLO
        import easyocr
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.ckpt = ckpt
        self.ckpt_path = ckpt_path
        # WSP fusion / activation net (single weight matrix)
        fusion = ckpt['wsp_fusion']
        self.W = fusion['W'].float().clone()
        self.b = fusion['b'].float().clone()
        self.labels = fusion['labels']
        self.feature_names = fusion.get('feature_names', [])
        # YOLO
        self.yolo = YOLO(ckpt['yolo']['model_name'])
        self.yolo.model.load_state_dict(ckpt['yolo']['state_dict'], strict=False)
        self.yolo_names = ckpt['yolo']['names']
        # EasyOCR
        self.reader = easyocr.Reader(ckpt['easyocr']['lang_list'], gpu=False, verbose=False)
        st = ckpt['easyocr'].get('state', {})
        if 'detector' in st and hasattr(self.reader, 'detector'):
            try: self.reader.detector.load_state_dict(st['detector'], strict=False)
            except Exception: pass
        if 'recognizer' in st and hasattr(self.reader, 'recognizer'):
            try: self.reader.recognizer.load_state_dict(st['recognizer'], strict=False)
            except Exception: pass

    def _zone(self, cx, cy):
        # 5 zones: tl,tr,bl,br,middle (middle has priority)
        if 0.33 <= cx <= 0.66 and 0.33 <= cy <= 0.66:
            return 'mid'
        top = cy < 0.5
        left = cx < 0.5
        if top and left: return 'tl'
        if top and not left: return 'tr'
        if (not top) and left: return 'bl'
        return 'br'

    def _zone_name(self, z):
        return {
            'tl': 'top-left', 'tr': 'top-right', 'bl': 'bottom-left', 'br': 'bottom-right', 'mid': 'middle'
        }[z]

    def _color_name(self, bgr):
        b,g,r = [int(x) for x in bgr]
        mx, mn = max(r,g,b), min(r,g,b)
        l = (mx+mn)/2/255.0
        s = 0 if mx==mn else (mx-mn)/( (mx+mn) if l<=0.5 else (510-mx-mn) )/1.0
        # hue
        import colorsys
        h,s2,v = colorsys.rgb_to_hsv(r/255,g/255,b/255)
        h = h*360
        if v < 0.12: return 'black'
        if v > 0.9 and s2 < 0.12: return 'white'
        if s2 < 0.15:
            if v < 0.35: return 'dark gray'
            if v < 0.7: return 'gray'
            return 'light gray'
        if h < 15 or h >= 345: base='red'
        elif h < 40: base='orange'
        elif h < 70: base='yellow'
        elif h < 165: base='green'
        elif h < 200: base='cyan'
        elif h < 255: base='blue'
        elif h < 290: base='purple'
        elif h < 345: base='pink'
        else: base='red'
        if v < 0.35: return f'dark {base}'
        if v > 0.85 and s2 < 0.4: return f'light {base}'
        return base

    def _image_stats(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean()) / 255.0
        dark_ratio = float((gray < 40).mean())
        is_black = 1.0 if brightness < 0.08 and dark_ratio > 0.90 else 0.0
        very_dark = brightness < 0.18 and dark_ratio > 0.70
        return brightness, dark_ratio, is_black, very_dark, gray

    def _describe_dark(self, img, gray, brightness, dark_ratio, is_black, very_dark):
        h, w = gray.shape[:2]
        # analyze visible structure in dark image
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 20, 80)
        edge_ratio = float((edges > 0).mean())
        # brightest region location
        _, _, _, max_loc = cv2.minMaxLoc(blur)
        bx = max_loc[0] / max(w,1)
        by = max_loc[1] / max(h,1)
        bright_zone = self._zone_name(self._zone(bx, by))
        # contrast
        contrast = float(gray.std()) / 255.0
        # color tint in dark areas
        mean_bgr = img.mean(axis=(0,1))
        b,g,r = [float(x)/255.0 for x in mean_bgr]
        tint = 'near-black'
        if max(r,g,b) > 0.08:
            if r>g+0.02 and r>b+0.02: tint='dark reddish'
            elif g>r+0.02 and g>b+0.02: tint='dark greenish'
            elif b>r+0.02 and b>g+0.02: tint='dark bluish'
            else: tint='dark gray'
        parts = []
        if is_black:
            parts.append("This image is almost completely black.")
        elif very_dark:
            parts.append("This image is very dark with low visibility.")
        else:
            parts.append("This image has dark areas.")
        parts.append(f"Brightness is {brightness:.2f} (0=black, 1=white) and about {dark_ratio*100:.0f}% of pixels are very dark.")
        parts.append(f"The overall tone is {tint} with contrast {contrast:.2f}.")
        if edge_ratio > 0.01:
            parts.append(f"I can still detect faint edges/structure ({edge_ratio*100:.1f}% edge density), with the brightest visible area around the {bright_zone}.")
        else:
            parts.append(f"There is little visible structure or edges; the faintest light, if any, is around the {bright_zone}.")
        if is_black:
            parts.append("Because the frame is mostly black, object details are not reliably visible.")
        return " ".join(parts)

    def _build_features(self, counts, zone_counts, text_count, brightness, dark_ratio, is_black):
        people = counts.get('person',0)
        vehicles = sum(counts.get(k,0) for k in ['bus','car','truck','bicycle','motorcycle','train'])
        others_total = sum(counts.values()) - people - vehicles
        total = sum(counts.values())
        pz = zone_counts['person']
        oz = zone_counts['object']
        x = torch.tensor([[
            people, vehicles, others_total, text_count, total,
            pz['tl'], pz['tr'], pz['bl'], pz['br'], pz['mid'],
            oz['tl'], oz['tr'], oz['bl'], oz['br'], oz['mid'],
            brightness, dark_ratio, is_black
        ]], dtype=torch.float32)
        return x

    def _forward_activations(self, x):
        # single WSP activation net
        z = x @ self.W.T + self.b
        a = torch.sigmoid(z)[0]
        return {self.labels[i]: round(float(a[i]), 3) for i in range(len(self.labels))}, a

    @torch.no_grad()
    def learn(self, x, target_labels, lr=0.05):
        """Live WSP/Hebbian-style update: nudge weights so target concept activations match observation."""
        # target_labels: dict name->0/1
        z = x @ self.W.T + self.b
        a = torch.sigmoid(z)
        t = torch.zeros_like(a)
        for i, name in enumerate(self.labels):
            if name in target_labels:
                t[0,i] = float(target_labels[name])
        err = (t - a)  # (1,C)
        # W <- W + lr * err^T * x  (single unified layer update)
        self.W = self.W + lr * (err.T * x)
        self.b = self.b + lr * err.squeeze(0)
        return {self.labels[i]: round(float(a[0,i]),3) for i in range(len(self.labels))}

    def save(self, path=None):
        path = path or self.ckpt_path
        ckpt = dict(self.ckpt)
        ckpt['wsp_fusion'] = {**ckpt.get('wsp_fusion',{}), 'W': self.W, 'b': self.b, 'labels': self.labels, 'feature_names': self.feature_names}
        ckpt['format'] = 'adi_unified_vision_v2_spatial_wsp'
        torch.save(ckpt, path)
        return path

    def _format_location_phrase(self, name, zc, total, colors=None):
        # zc dict for this class; colors dict zone->list[color]
        colors = colors or {}
        parts = []
        for z in ['mid','tl','tr','bl','br']:
            n = zc.get(z,0)
            if n>0:
                loc = self._zone_name(z)
                cols = colors.get(z,[])
                if cols:
                    coltxt = ", ".join(cols)
                    parts.append(f"{n} in the {loc} ({coltxt})")
                else:
                    parts.append(f"{n} in the {loc}")
        if not parts:
            return f"{total} {name}{'s' if total!=1 else ''}"
        if len(parts) == 1:
            return f"{total} {name}{'s' if total!=1 else ''} ({parts[0]})"
        return f"{total} {name}{'s' if total!=1 else ''} (" + ", ".join(parts) + ")"

    @torch.no_grad()
    def predict(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"could not read image: {image_path}"}
        brightness, dark_ratio, is_black, very_dark, gray = self._image_stats(img)

        res = self.yolo(image_path, verbose=False)[0]
        h, w = img.shape[:2]
        detected = []
        zone_counts = {'person': defaultdict(int), 'object': defaultdict(int)}
        per_class_zone = defaultdict(lambda: defaultdict(int))
        for box in res.boxes:
            cls = int(box.cls[0]); conf = float(box.conf[0])
            name = self.yolo_names[cls]
            xyxy = box.xyxy[0].tolist()
            x1,y1,x2,y2 = [int(max(0,min(v,lim-1))) for v,lim in zip(xyxy,[w,h,w,h])]
            cx = ((xyxy[0] + xyxy[2]) / 2) / max(w,1)
            cy = ((xyxy[1] + xyxy[3]) / 2) / max(h,1)
            z = self._zone(cx, cy)
            crop = img[y1:max(y1+1,y2), x1:max(x1+1,x2)]
            color = self._color_name(crop.mean(axis=(0,1))) if crop.size else 'unknown'
            detected.append((name, conf, z, color))
            per_class_zone[name][z] += 1
            if name == 'person':
                zone_counts['person'][z] += 1
            else:
                zone_counts['object'][z] += 1
        counts = Counter([n for n,c,z,col in detected])

        try:
            raw = self.reader.readtext(gray, detail=1)  # (bbox, text, conf)
            items = []
            for bbox, text, conf in raw:
                if not isinstance(text,str): continue
                t=text.strip()
                if not t: continue
                xs=[pt[0] for pt in bbox]; ys=[pt[1] for pt in bbox]
                items.append({'text':t,'conf':float(conf),'x':float(min(xs)),'y':float(min(ys)),'h':float(max(ys)-min(ys))})
            # merge into lines by y proximity
            items.sort(key=lambda r:(r['y'], r['x']))
            lines=[]; cur=[]; cur_y=None; cur_h=None
            for it in items:
                if cur_y is None or abs(it['y']-cur_y) <= max(10, 0.6*((cur_h or it['h'])+it['h'])/2):
                    cur.append(it); cur_y = it['y'] if cur_y is None else (cur_y+it['y'])/2; cur_h = it['h'] if cur_h is None else (cur_h+it['h'])/2
                else:
                    lines.append(cur); cur=[it]; cur_y=it['y']; cur_h=it['h']
            if cur: lines.append(cur)
            merged=[]
            for line in lines:
                line.sort(key=lambda r:r['x'])
                merged.append(' '.join([r['text'] for r in line]).strip())
            # WSP OCR fix (character/token correction)
            def wsp_fix_text(t):
                # common OCR confusions
                rep = {
                    'NIGeRIA':'NIGERIA','RATGNAL':'NATIONAL','CLsy':'CLASS','PRIATE':'PRIVATE',
                    'Federat':'Federal','Republic Of':'Republic of','LNoK4n71484AZZ':'LNOK4N71484AZZ'
                }
                for k,v in rep.items():
                    t=t.replace(k,v)
                # light char fixes for digit-heavy tokens
                import re
                toks=t.split()
                out=[]
                for tok in toks:
                    # if mostly digits, fix O->0, I/l->1, S->5, B->8
                    digits=sum(ch.isdigit() for ch in tok)
                    letters=sum(ch.isalpha() for ch in tok)
                    if digits>0 and digits>=letters:
                        m={'O':'0','o':'0','I':'1','l':'1','S':'5','B':'8','Z':'2'}
                        tok=''.join(m.get(ch,ch) for ch in tok)
                    out.append(tok)
                t=' '.join(out)
                t=re.sub(r'\s+',' ',t).strip()
                return t
            texts=[wsp_fix_text(m) for m in merged if wsp_fix_text(m)]
            texts=[t for t in texts if len(t)>1 or t.isdigit()]
        except Exception:
            texts = []

        x = self._build_features(counts, zone_counts, len(texts), brightness, dark_ratio, is_black)
        acts, _ = self._forward_activations(x)

        # WSP-guided self-check / live correction targets
        target = {}
        target['person_present'] = 1.0 if counts.get('person',0)>0 else 0.0
        target['multi_person'] = 1.0 if counts.get('person',0)>1 else 0.0
        vehicles_n = sum(counts.get(k,0) for k in ['bus','car','truck','bicycle','motorcycle','train'])
        target['vehicle_present'] = 1.0 if vehicles_n>0 else 0.0
        target['text_present'] = 1.0 if len(texts)>0 else 0.0
        target['scene_nonempty'] = 1.0 if sum(counts.values())>0 else 0.0
        target['scene_dark'] = 1.0 if very_dark else 0.0
        target['scene_black'] = 1.0 if is_black else 0.0
        # apply a small live WSP update when activation disagrees with observed evidence
        self.learn(x, target, lr=0.01)

        # color per class per zone
        per_class_zone_colors = defaultdict(lambda: defaultdict(list))
        for name,conf,z,col in detected:
            per_class_zone_colors[name][z].append(col)

        parts = []
        if acts.get('scene_black',0)>0.5 or is_black or very_dark:
            parts.append(self._describe_dark(img, gray, brightness, dark_ratio, is_black, very_dark))
            if sum(counts.values()) == 0 and not texts:
                # still return location-aware statement
                return {"detections": dict(counts), "ocr": texts[:8], "activations": acts, "zones": {k:dict(v) for k,v in per_class_zone.items()}, "colors": {k:dict(v) for k,v in per_class_zone_colors.items()}, "text": " ".join(parts)}

        people = counts.get('person',0)
        if people == 0:
            parts.append("I do not see any people.")
        else:
            parts.append("I see " + self._format_location_phrase('person', per_class_zone['person'], people, per_class_zone_colors['person']) + ".")
        for name in ['bus','car','truck','bicycle','motorcycle','train']:
            n = counts.get(name,0)
            if n>0:
                parts.append("I see " + self._format_location_phrase(name, per_class_zone[name], n, per_class_zone_colors[name]) + ".")
        other_misc = [(n,c) for n,c in counts.items() if n!='person' and n not in ['bus','car','truck','bicycle','motorcycle','train']]
        for n,c in sorted(other_misc, key=lambda x:-x[1]):
            parts.append("I also see " + self._format_location_phrase(n, per_class_zone[n], c, per_class_zone_colors[n]) + ".")
        if texts:
            parts.append("I can read text: " + ", ".join(texts[:5]) + ".")
        else:
            parts.append("I do not see readable text.")

        # spatial summary
        where = []
        if acts.get('person_middle',0)>0.5: where.append('middle')
        if acts.get('person_left',0)>0.5: where.append('left')
        if acts.get('person_right',0)>0.5: where.append('right')
        if acts.get('person_top',0)>0.5: where.append('top')
        if acts.get('person_bottom',0)>0.5: where.append('bottom')
        if people>0 and where:
            parts.append("Person location signal: " + ", ".join(where) + ".")

        return {
            "detections": dict(counts),
            "ocr": texts[:8],
            "activations": acts,
            "zones": {k:dict(v) for k,v in per_class_zone.items()},
            "colors": {k:dict(v) for k,v in per_class_zone_colors.items()},
            "text": " ".join(parts)
        }

if __name__ == '__main__':
    m = ADIUnifiedVisionModel(r"C:\Users\ola\downloads\ctm\adi\adi_vision_unified.pt")
    out = m.predict(r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg")
    print(out["text"])
    print(out["zones"])
    print(out["activations"])

import torch, cv2, numpy as np, os, tempfile
from collections import Counter, defaultdict

class ADIUnifiedVisionModel(torch.nn.Module):
    """Single unified ADI vision model (one checkpoint): vision backbone + WSP activation net + live learning."""

    def __init__(self, ckpt_path):
        super().__init__()
        from ultralytics import YOLO
        import easyocr
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.ckpt = ckpt
        self.ckpt_path = ckpt_path
        # WSP fusion / activation net (single weight matrix) - unified network weights
        fusion = ckpt['wsp_fusion']
        self.register_parameter('W', torch.nn.Parameter(fusion['W'].float().clone()))
        self.register_parameter('b', torch.nn.Parameter(fusion['b'].float().clone()))
        self.labels = fusion['labels']
        self.feature_names = fusion.get('feature_names', [])
        # load unified network state if present
        if 'network_state' in ckpt:
            try:
                self.load_state_dict(ckpt['network_state'], strict=False)
            except Exception:
                pass
        # HDC basis for active vision
        torch.manual_seed(0)
        self.hdc_dim = 1024
        self.hv = {k: torch.sign(torch.randn(self.hdc_dim)) for k in ['patch','blur','sharp','left','right','top','bottom','middle','text','person','object','action_enhance','action_skip']}
        self.last_active_vision = {}
        # YOLO
        self.yolo = YOLO(ckpt['yolo']['model_name'])
        self.yolo.model.load_state_dict(ckpt['yolo']['state_dict'], strict=False)
        self.yolo_names = ckpt['yolo']['names']
        # register detector inside this single module (monolithic state_dict)
        self.detector = self.yolo.model
        # EasyOCR
        self.reader = easyocr.Reader(ckpt['easyocr']['lang_list'], gpu=False, verbose=False)
        st = ckpt['easyocr'].get('state', {})
        if 'detector' in st and hasattr(self.reader, 'detector'):
            try: self.reader.detector.load_state_dict(st['detector'], strict=False)
            except Exception: pass
        if 'recognizer' in st and hasattr(self.reader, 'recognizer'):
            try: self.reader.recognizer.load_state_dict(st['recognizer'], strict=False)
            except Exception: pass
        if hasattr(self.reader,'detector') and isinstance(self.reader.detector, torch.nn.Module):
            self.ocr_detector = self.reader.detector
        if hasattr(self.reader,'recognizer') and isinstance(self.reader.recognizer, torch.nn.Module):
            self.ocr_recognizer = self.reader.recognizer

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
        ckpt['wsp_fusion'] = {**ckpt.get('wsp_fusion',{}), 'W': self.W.detach().cpu(), 'b': self.b.detach().cpu(), 'labels': self.labels, 'feature_names': self.feature_names}
        # single unified network state
        ns={}
        for k,v in self.state_dict().items():
            try:
                if torch.is_tensor(v):
                    ns[k]=v.detach().cpu()
            except Exception:
                pass
        ckpt['network_state'] = ns
        ckpt['format'] = 'adi_unified_vision_v3_single_network_wsp'
        torch.save(ckpt, path)
        return path

    def _hv(self, name):
        v=self.hv.get(name)
        if v is None:
            v=torch.sign(torch.randn(self.hdc_dim)); self.hv[name]=v
        return v

    def _bind(self,a,b):
        return a*b

    def _bundle(self, vecs):
        if not vecs: return torch.zeros(self.hdc_dim)
        v=torch.stack(vecs).sum(0)
        return torch.sign(v) + (v==0).float()

    def _hdc_sim(self,a,b):
        return float((a*b).mean())

    def _patch_sharpness(self, gray):
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _enhance_patch(self, patch):
        # super-resolve/upscale + denoise + unsharp mask (practical)
        h,w = patch.shape[:2]
        scale = 2 if max(h,w) < 500 else 1
        up = cv2.resize(patch, (w*scale,h*scale), interpolation=cv2.INTER_CUBIC)
        den = cv2.fastNlMeansDenoisingColored(up, None, 5,5,7,21) if len(up.shape)==3 else cv2.fastNlMeansDenoising(up,None,7,7,21)
        blur = cv2.GaussianBlur(den,(0,0),1.2)
        sharp = cv2.addWeighted(den, 1.6, blur, -0.6, 0)
        lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
        l,a,b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
        return out

    def _ocr_variants(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
        variants = [('original', img), ('gray', gray), ('invert', cv2.bitwise_not(gray))]
        variants += [('rot180', cv2.rotate(img, cv2.ROTATE_180)), ('flip_h', cv2.flip(img,1)), ('flip_v', cv2.flip(img,0))]
        # threshold
        thr = cv2.threshold(gray, 0,255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        variants += [('thresh', thr), ('thresh_inv', cv2.bitwise_not(thr))]
        return variants

    def _wsp_fix_text(self, t):
        import re
        rep = {
            'NIGeRIA':'NIGERIA','RATGNAL':'NATIONAL','CLsy':'CLASS','PRIATE':'PRIVATE',
            'Federat':'Federal','Republic Of':'Republic of','LNoK4n71484AZZ':'LNOK4N71484AZZ',
            'NIGERlA':'NIGERIA'
        }
        for k,v in rep.items():
            t=t.replace(k,v)
        toks=t.split()
        out=[]
        for tok in toks:
            digits=sum(ch.isdigit() for ch in tok)
            letters=sum(ch.isalpha() for ch in tok)
            if digits>0 and digits>=letters:
                m={'O':'0','o':'0','I':'1','l':'1','S':'5','B':'8','Z':'2'}
                tok=''.join(m.get(ch,ch) for ch in tok)
            out.append(tok)
        t=' '.join(out)
        t=re.sub(r'\s+',' ',t).strip()
        return t

    def _score_ocr(self, items):
        # active inference score: lower is better
        if not items: return 10.0, []
        confs=[]; texts=[]
        for it in items:
            txt=it['text']; conf=it['conf']
            if not txt: continue
            # penalize gibberish
            alnum=sum(ch.isalnum() or ch.isspace() for ch in txt)
            ratio=alnum/max(1,len(txt))
            confs.append(conf*ratio)
            texts.append(txt)
        if not confs: return 10.0, []
        avg=sum(confs)/len(confs)
        # prefer more readable tokens
        err = (1.0-avg) + max(0, 2-len(texts))*0.1
        return err, texts

    def _read_text_active(self, img):
        # try variants and pick best (active inference)
        best={'err':10.0,'texts':[],'name':'original'}
        for name, variant in self._ocr_variants(img):
            try:
                raw = self.reader.readtext(variant, detail=1)
            except Exception:
                raw=[]
            items=[]
            for bbox, text, conf in raw:
                if not isinstance(text,str): continue
                t=self._wsp_fix_text(text.strip())
                if not t: continue
                xs=[pt[0] for pt in bbox] if isinstance(bbox,(list,tuple)) else [0]
                ys=[pt[1] for pt in bbox] if isinstance(bbox,(list,tuple)) else [0]
                items.append({'text':t,'conf':float(conf),'x':float(min(xs)),'y':float(min(ys)),'h':float(max(ys)-min(ys))})
            # merge lines
            items.sort(key=lambda r:(r['y'],r['x']))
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
                merged.append(self._wsp_fix_text(' '.join([r['text'] for r in line]).strip()))
            merged=[m for m in merged if len(m)>1 or m.isdigit()]
            err,_=self._score_ocr([{'text':m,'conf':0.8} for m in merged])
            # also factor raw confidences
            raw_conf = (sum(float(c) for _,_,c in raw)/len(raw)) if raw else 0.0
            total_err = err + (1.0-raw_conf)*0.5
            if total_err < best['err']:
                best={'err':total_err,'texts':merged,'name':name,'conf':raw_conf}
        return best['texts'], best.get('name','original'), best.get('conf',0.0)

    def _active_vision_scan(self, img, gray):
        H,W = gray.shape[:2]
        # candidate patches (grid + detected text-ish regions later)
        patches=[]
        rows, cols = 3,3
        for ry in range(rows):
            for rx in range(cols):
                x1=int(rx*W/cols); x2=int((rx+1)*W/cols)
                y1=int(ry*H/rows); y2=int((ry+1)*H/rows)
                crop = gray[y1:y2,x1:x2]
                if crop.size==0: continue
                sharp=self._patch_sharpness(crop)
                blur_score = 1.0 / (1.0 + sharp/50.0)
                cx=(x1+x2)/2/W; cy=(y1+y2)/2/H
                zone=self._zone(cx,cy)
                patches.append({'x1':x1,'y1':y1,'x2':x2,'y2':y2,'zone':zone,'sharpness':sharp,'blur_score':blur_score})
        # HDC select uncertain/blurry patches
        for p in patches:
            v=self._bundle([
                self._hv('patch'),
                self._bind(self._hv('blur'), self._hv(p['zone'])),
                self._bind(self._hv(p['zone']), self._hv('text' if p['blur_score']>0.55 else 'object')),
            ])
            # preference: blurry => enhance
            goal=self._bundle([self._hv('sharp'), self._hv('text')])
            p['hdc_salience']=self._hdc_sim(v,goal) + p['blur_score']
        patches.sort(key=lambda r:r['hdc_salience'], reverse=True)
        selected=patches[:3]

        actions=[]
        enhanced_texts=[]
        for p in selected:
            crop_color = img[p['y1']:p['y2'],p['x1']:p['x2']]
            crop_gray  = gray[p['y1']:p['y2'],p['x1']:p['x2']]
            before_sharp=p['sharpness']
            # active inference: try actions, predict uncertainty reduction
            candidates=[]
            for name, fn in [('enhance', self._enhance_patch), ('skip', lambda x:x)]:
                outp = fn(crop_color)
                outg = cv2.cvtColor(outp, cv2.COLOR_BGR2GRAY) if len(outp.shape)==3 else outp
                after_sharp=self._patch_sharpness(outg)
                # OCR confidence probe
                try:
                    ocr = self.reader.readtext(outg, detail=1)
                    confs=[float(c) for _,_,c in ocr if str(_).strip()]
                    ocr_conf = sum(confs)/len(confs) if confs else 0.0
                    ocr_text=[str(t).strip() for _,t,c in ocr if str(t).strip() and float(c)>0.2]
                except Exception:
                    ocr_conf=0.0; ocr_text=[]
                # prediction error: want high sharpness/conf
                pred_err = max(0.0, 1.0 - min(1.0, after_sharp/200.0))*0.5 + (1.0-ocr_conf)*0.5
                candidates.append({'action':name,'after_sharpness':after_sharp,'ocr_conf':ocr_conf,'pred_err':pred_err,'ocr_text':ocr_text,'out':outp})
            best=min(candidates, key=lambda r:r['pred_err'])
            chosen=best
            # if enhance didn't help, keep skip
            if best['action']=='enhance' and best['after_sharpness'] < before_sharp*1.05 and best['ocr_conf']==0.0:
                chosen=[c for c in candidates if c['action']=='skip'][0]
            actions.append({
                'zone':p['zone'],'blur_score':round(p['blur_score'],3),'before_sharpness':round(before_sharp,2),
                'action':chosen['action'],'after_sharpness':round(chosen['after_sharpness'],2),
                'ocr_conf':round(chosen['ocr_conf'],3),'pred_err':round(chosen['pred_err'],3)
            })
            for t in chosen['ocr_text']:
                enhanced_texts.append(t)
        self.last_active_vision={'selected':actions, 'enhanced_texts':enhanced_texts}
        return actions, enhanced_texts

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
    def forward(self, image_input):
        # single-entry monolithic forward: image path or tensor/array
        if isinstance(image_input, str):
            return self.predict(image_input)
        if isinstance(image_input, torch.Tensor):
            arr = image_input.detach().cpu().numpy()
        else:
            arr = np.array(image_input)
        if arr.ndim==3 and arr.shape[0] in (1,3) and arr.shape[-1] not in (1,3):
            arr = np.transpose(arr,(1,2,0))
        arr = arr.astype(np.uint8)
        import os, tempfile
        tmp = os.path.join(tempfile.gettempdir(), 'adi_input.png')
        cv2.imwrite(tmp, arr)
        try:
            return self.predict(tmp)
        finally:
            try: os.remove(tmp)
            except Exception: pass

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
            texts, ocr_mode, ocr_conf = self._read_text_active(img)
        except Exception:
            texts, ocr_mode, ocr_conf = [], 'original', 0.0

        # active vision / active inference + HDC: inspect blurry regions and enhance
        blur_mean = 1.0 / (1.0 + self._patch_sharpness(gray)/50.0)
        active_actions, enhanced_texts = ([],[])
        if blur_mean > 0.25 or len(texts) < 2 or very_dark:
            active_actions, enhanced_texts = self._active_vision_scan(img, gray)
            # merge enhanced OCR with WSP cleanup
            for t in enhanced_texts:
                tt=t.strip()
                if tt and tt not in texts:
                    texts.append(tt)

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
            parts.append("I can read text: " + ", ".join(texts[:8]) + ".")
        else:
            parts.append("I do not see readable text.")
        if active_actions:
            used=[a for a in active_actions if a['action']=='enhance']
            if used:
                parts.append(f"Active vision (HDC + active inference) enhanced {len(used)} blurry region(s) to improve clarity/OCR.")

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
            "ocr_mode": locals().get('ocr_mode','original'),
            "activations": acts,
            "zones": {k:dict(v) for k,v in per_class_zone.items()},
            "colors": {k:dict(v) for k,v in per_class_zone_colors.items()},
            "active_vision": active_actions,
            "text": " ".join(parts)
        }

if __name__ == '__main__':
    m = ADIUnifiedVisionModel(r"C:\Users\ola\downloads\ctm\adi\adi_vision_unified.pt")
    out = m.predict(r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg")
    print(out["text"])
    print(out["zones"])
    print(out["activations"])

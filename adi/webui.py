import json, base64, os, tempfile, traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "adi_vision_unified.pt"

HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ADI Vision</title>
  <style>
    body{font-family:system-ui,-apple-system,sans-serif;background:#0b0f14;color:#f5f7fa;margin:0;padding:32px;}
    .wrap{max-width:1100px;margin:0 auto;}
    h1{margin:0 0 8px;font-size:40px} p{color:#b7c8d8}
    .card{background:#121922;border:1px solid #263243;border-radius:16px;padding:20px;margin-top:18px;}
    .row{display:grid;grid-template-columns:1fr 1fr;gap:20px;}
    img{max-width:100%;border-radius:12px;border:1px solid #263243;background:#000;display:block}
    pre{white-space:pre-wrap;word-break:break-word;background:#0b0f14;padding:14px;border-radius:10px;color:#d9e7f5}
    button{background:#7cf7c5;color:#072016;border:0;padding:12px 18px;border-radius:10px;font-weight:700;cursor:pointer;font-size:16px}
    button:disabled{opacity:.6;cursor:wait}
    input{color:#d9e7f5}
    .muted{color:#9bb0c6;font-size:14px}
    .tag{display:inline-block;padding:6px 10px;border-radius:999px;background:#163126;color:#7cf7c5;font-weight:700;margin:4px 6px 0 0;font-size:13px}
  </style>
</head>
<body>
<div class="wrap">
  <h1>ADI Vision</h1>
  <p>Send an image and see what ADI detects, where it is (5 zones), its color, and the language description.</p>
  <div class="card">
    <input id="file" type="file" accept="image/*" />
    <button id="go">Analyze image</button>
    <span id="status" class="muted"></span>
  </div>
  <div class="row">
    <div class="card">
      <h3>Image</h3>
      <img id="preview" alt="preview" />
    </div>
    <div class="card">
      <h3>ADI output</h3>
      <div id="tags"></div>
      <pre id="out">Waiting for image...</pre>
    </div>
  </div>
</div>
<script>
const file = document.getElementById('file');
const go = document.getElementById('go');
const out = document.getElementById('out');
const preview = document.getElementById('preview');
const status = document.getElementById('status');
const tags = document.getElementById('tags');
let dataUrl = null;
file.onchange = () => {
  const f = file.files[0]; if(!f) return;
  const r = new FileReader();
  r.onload = e => { dataUrl = e.target.result; preview.src = dataUrl; };
  r.readAsDataURL(f);
};
go.onclick = async () => {
  if(!dataUrl){ out.textContent = 'Pick an image first.'; return; }
  go.disabled = true; status.textContent = 'Analyzing (token stream)...'; out.textContent=''; tags.innerHTML='';
  try{
    const res = await fetch('/api/predict_stream', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({image: dataUrl})});
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let full = '';
    while(true){
      const {value, done} = await reader.read();
      if(done) break;
      const chunk = dec.decode(value, {stream:true});
      full += chunk;
      const parts = full.split('\n\n===JSON===\n');
      out.textContent = parts[0];
    }
    const parts = full.split('\n\n===JSON===\n');
    if(parts.length > 1){
      const j = JSON.parse(parts[1]);
      out.textContent = parts[0] + "\n\n" + JSON.stringify({detections:j.detections, zones:j.zones, colors:j.colors, ocr:j.ocr, activations:j.activations}, null, 2);
      (j.detections ? Object.entries(j.detections) : []).forEach(([k,v])=>{
        const s=document.createElement('span'); s.className='tag'; s.textContent=`${k}: ${v}`; tags.appendChild(s);
      });
    }
  }catch(e){ out.textContent = String(e); }
  go.disabled=false; status.textContent='';
};
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    model = None

    def _send(self, code, body, content_type='text/html; charset=utf-8'):
        body = body if isinstance(body, (bytes, bytearray)) else body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/' or self.path.startswith('/index'):
            return self._send(200, HTML)
        self._send(404, 'not found', 'text/plain')

    def do_POST(self):
        if self.path not in ('/api/predict', '/api/predict_stream'):
            return self._send(404, 'not found', 'text/plain')
        try:
            n = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(n)
            payload = json.loads(raw.decode('utf-8'))
            data_url = payload.get('image','')
            if ',' not in data_url:
                return self._send(400, json.dumps({'error':'invalid image data'}), 'application/json')
            header, b64 = data_url.split(',',1)
            img_bytes = base64.b64decode(b64)
            suffix = '.png'
            if 'jpeg' in header or 'jpg' in header: suffix='.jpg'
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(img_bytes)
                tmp = f.name
            try:
                out = Handler.model.predict(tmp)
            finally:
                try: os.remove(tmp)
                except Exception: pass

            if self.path == '/api/predict_stream':
                # stream tokens
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                text = out.get('text','')
                # token stream (word-ish)
                import re, time
                toks = re.findall(r'\S+\s*', text)
                for t in toks:
                    self.wfile.write(t.encode('utf-8'))
                    self.wfile.flush()
                    time.sleep(0.02)
                self.wfile.write(("\n\n===JSON===\n" + json.dumps(out, ensure_ascii=False)).encode('utf-8'))
                self.wfile.flush()
                return

            return self._send(200, json.dumps(out, ensure_ascii=False), 'application/json')
        except Exception as e:
            traceback.print_exc()
            return self._send(500, json.dumps({'error': str(e)}), 'application/json')

    def log_message(self, fmt, *args):
        print(fmt % args)


def main():
    try:
        from adi.adi_vision_unified import ADIUnifiedVisionModel
    except Exception:
        from adi_vision_unified import ADIUnifiedVisionModel
    print('Loading ADI model...')
    Handler.model = ADIUnifiedVisionModel(str(CKPT))
    port = int(os.environ.get('PORT', '8000'))
    server = HTTPServer(('127.0.0.1', port), Handler)
    print(f'ADI webui running at http://127.0.0.1:{port}')
    server.serve_forever()

if __name__ == '__main__':
    main()

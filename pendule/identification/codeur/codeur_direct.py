#!/usr/bin/env python3
"""Affichage en direct du codeur dans le navigateur (02/11).
Lit le programme test_codeur (ESP32, 50 Hz) sur le port série et sert une page sur http://localhost:8791
(cadran + courbe ; référence = position au lancement, bouton « Zéro » pour la redéfinir).
Usage : $PENDULE_RL/banc/venv/bin/python codeur_direct.py [port]"""
import sys, json, threading, time, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import serial

PORT_SERIE = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
PAS_TOUR = 2400
PORT_WEB = int(__import__("os").environ.get("PORT_WEB", "8791"))
etat = {"pas": 0, "tr_min": 0.0, "a": 0, "b": 0, "t": 0.0}
ref = {"pas": None}
verrou = threading.Lock()
ser = serial.Serial(PORT_SERIE, 115200, timeout=0.1)


def lecture():
    tampon = b""
    while True:
        tampon += ser.read(4096)
        *lignes, tampon = tampon.split(b"\n")
        for l in lignes:
            p = l.decode(errors="replace").strip().split(",")
            if len(p) != 5 or not p[0].lstrip("-").isdigit():
                continue
            with verrou:
                etat.update(pas=int(p[0]), tr_min=float(p[2]), a=int(p[3]), b=int(p[4]), t=time.time())
                if ref["pas"] is None:
                    ref["pas"] = int(p[0])          # référence = position au lancement


PAGE = r"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Codeur en direct</title>
<style>body{font-family:system-ui,sans-serif;margin:0;background:#f6f7f9;color:#222}
main{max-width:1000px;margin:auto;padding:16px;display:grid;grid-template-columns:420px 1fr;gap:16px}
.card{background:#fff;border:1px solid #dde2e8;border-radius:12px;padding:14px}
.big{font-size:3.2em;font-weight:700;font-variant-numeric:tabular-nums}.lab{color:#666;font-size:.9em}
button{font-size:1em;padding:8px 16px;border-radius:8px;border:1px solid #1769aa;background:#1769aa;color:#fff;cursor:pointer}
.val{font-variant-numeric:tabular-nums;font-size:1.2em}#etat{font-size:.85em;color:#888}</style></head><body>
<main>
<div class="card">
<svg id="cadran" viewBox="-210 -210 420 420" width="390" height="390">
 <circle r="190" fill="#fff" stroke="#888" stroke-width="2"/>
 <g id="graduations"></g>
 <line x1="0" y1="0" x2="0" y2="-200" stroke="#d32f2f" stroke-width="3" stroke-dasharray="8 5"/>
 <text x="6" y="-176" fill="#d32f2f" font-size="13" font-weight="700">référence</text>
 <path id="arc" fill="rgba(23,105,170,.15)" stroke="none"/>
 <line id="aiguille" x1="0" y1="0" x2="0" y2="-180" stroke="#1769aa" stroke-width="6" stroke-linecap="round"/>
 <circle r="9" fill="#1769aa"/>
</svg>
</div>
<div>
 <div class="card"><div class="lab">angle depuis la référence</div><div class="big" id="angle">—</div>
 <div class="val">angle sur un tour : <b id="mod">—</b> · tours : <b id="tours">—</b></div>
 <div class="val">vitesse : <b id="vit">—</b> tr/min · pas : <b id="pas">—</b> · A <b id="A">—</b> B <b id="B">—</b></div>
 <p><button onclick="fetch('/zero',{method:'POST'})">Zéro ici (nouvelle référence)</button></p>
 <div id="etat">connexion…</div></div>
 <div class="card"><div class="lab">angle (°) sur les 15 dernières secondes</div><canvas id="courbe" width="540" height="230"></canvas></div>
</div>
</main>
<script>
const g=document.getElementById('graduations');
for(let d=0;d<360;d+=10){const r1=d%90==0?160:(d%30==0?170:180),a=d*Math.PI/180;
 g.insertAdjacentHTML('beforeend',`<line x1="${r1*Math.sin(a)}" y1="${-r1*Math.cos(a)}" x2="${190*Math.sin(a)}" y2="${-190*Math.cos(a)}" stroke="#999" stroke-width="${d%30==0?2:1}"/>`);
 if(d%30==0){const lab=d>180?d-360:d;g.insertAdjacentHTML('beforeend',`<text x="${140*Math.sin(a)}" y="${-140*Math.cos(a)+5}" text-anchor="middle" font-size="14" fill="#555">${lab}°</text>`);}}
const hist=[];const cv=document.getElementById('courbe'),cx=cv.getContext('2d');
function trace(){const W=cv.width,H=cv.height,now=performance.now()/1000;cx.clearRect(0,0,W,H);
 while(hist.length&&now-hist[0][0]>15)hist.shift();if(!hist.length)return;
 let lo=Math.min(-10,...hist.map(h=>h[1])),hi=Math.max(10,...hist.map(h=>h[1]));const m=(hi-lo)*.1;lo-=m;hi+=m;
 const X=t=>W-(now-t)/15*W,Y=v=>H-(v-lo)/(hi-lo)*H;
 cx.strokeStyle='#d32f2f';cx.setLineDash([6,4]);cx.beginPath();cx.moveTo(0,Y(0));cx.lineTo(W,Y(0));cx.stroke();cx.setLineDash([]);
 cx.fillStyle='#888';cx.font='12px system-ui';cx.fillText(hi.toFixed(0)+'°',4,12);cx.fillText(lo.toFixed(0)+'°',4,H-4);
 cx.strokeStyle='#1769aa';cx.lineWidth=2;cx.beginPath();hist.forEach((h,i)=>i?cx.lineTo(X(h[0]),Y(h[1])):cx.moveTo(X(h[0]),Y(h[1])));cx.stroke();}
const es=new EventSource('/flux');
es.onmessage=e=>{const d=JSON.parse(e.data);const ang=d.angle;
 document.getElementById('angle').textContent=(ang>=0?'+':'')+ang.toFixed(2)+' °';
 let m=((ang%360)+540)%360-180;document.getElementById('mod').textContent=(m>=0?'+':'')+m.toFixed(1)+' °';
 document.getElementById('tours').textContent=(ang/360).toFixed(3);
 document.getElementById('vit').textContent=d.tr_min.toFixed(1);document.getElementById('pas').textContent=d.pas;
 document.getElementById('A').textContent=d.a;document.getElementById('B').textContent=d.b;
 document.getElementById('aiguille').setAttribute('transform',`rotate(${ang})`);
 const a=Math.max(-359.9,Math.min(359.9,ang))*Math.PI/180,r=120,large=Math.abs(ang)%360>180?1:0,sw=ang>=0?1:0;
 document.getElementById('arc').setAttribute('d',Math.abs(ang)<0.05?'':`M0 0 L0 ${-r} A${r} ${r} 0 ${large} ${sw} ${r*Math.sin(a)} ${-r*Math.cos(a)} Z`);
 document.getElementById('etat').textContent=d.age<0.5?'codeur en direct (50 Hz)':'⚠ plus de données depuis '+d.age.toFixed(1)+' s';
 hist.push([performance.now()/1000,ang]);trace();};
es.onerror=()=>document.getElementById('etat').textContent='⚠ serveur arrêté ?';
</script></body></html>"""


class Gestion(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/flux":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    with verrou:
                        r = ref["pas"] if ref["pas"] is not None else etat["pas"]
                        d = dict(pas=etat["pas"] - r, angle=(etat["pas"] - r) * 360 / PAS_TOUR, tr_min=etat["tr_min"],
                                 a=etat["a"], b=etat["b"], age=time.time() - etat["t"] if etat["t"] else 99)
                    self.wfile.write(f"data: {json.dumps(d)}\n\n".encode()); self.wfile.flush()
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                return
        else:
            b = PAGE.encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        if self.path == "/zero":
            with verrou:
                ref["pas"] = etat["pas"]
        self.send_response(204); self.end_headers()


if __name__ == "__main__":
    threading.Thread(target=lecture, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT_WEB), Gestion)
    print(f"codeur en direct : http://localhost:{PORT_WEB}  (Ctrl-C pour arrêter)")
    if "--sans-navigateur" not in sys.argv:
        webbrowser.open(f"http://localhost:{PORT_WEB}")
    srv.serve_forever()

"""Run the exact pickle-backed website: python app.py"""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json, os, pickle, math
import pandas as pd
ROOT=Path(__file__).resolve().parent
with (ROOT/"artifacts/exchange_rate_model.pkl").open("rb") as f:
    MODEL=pickle.load(f)  # Only load the trusted, locally trained file.
FEATURES=MODEL["features"]
def predict(data):
    cur=data["currency"]
    if cur not in MODEL["currencies"]: raise ValueError("Select a supported currency.")
    vals={k:float(data[k]) for k in FEATURES if k!="currency"}
    rate=float(data["rate_lkr"])
    if not all(math.isfinite(v) for v in [rate,*vals.values()]): raise ValueError("Use finite numbers.")
    if rate<=0 or rate>1000000 or vals["month"] not in range(1,13) or vals["day_of_week"] not in range(5) or vals["vol7"]<0 or vals["vol30"]<0: raise ValueError("Check rate, weekday and volatility.")
    if any(abs(vals[k])>1000 for k in vals): raise ValueError("Values outside the supported range.")
    row=pd.DataFrame([{**vals,"currency":cur}],columns=FEATURES)
    model=MODEL["models"]["Extra Trees"]
    ret=float(model.predict(row)[0]); linear=float(MODEL["models"]["Linear Regression"].predict(row)[0])
    changes=[]
    for name in FEATURES[1:]:
        perturbed=row.copy()
        perturbed[name]=MODEL["medians"][cur][name]
        delta=(ret-float(model.predict(perturbed)[0]))*rate/100
        changes.append({"feature":name,"delta":delta})
    return {"extra":rate*(1+ret/100),"linear":rate*(1+linear/100),"persistence":rate,"return":ret,"effects":changes}
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(ROOT/"web"),**kwargs)
    def do_GET(self):
        if self.path == "/api/status":
            body=json.dumps({"status":"ok","model":"Extra Trees","pickle_loaded":True}).encode()
            self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body);return
        if self.path == "/results.json":
            data=(ROOT/"artifacts"/self.path[1:]).read_bytes()
            self.send_response(200); self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(data);return
        super().do_GET()
    def do_POST(self):
        if self.path!="/api/predict": self.send_error(404);return
        try:
            n=int(self.headers.get("Content-Length","0"))
            if n<1 or n>20000: raise ValueError("Invalid request.")
            out=predict(json.loads(self.rfile.read(n)));status=200
        except (ValueError,KeyError,TypeError,OverflowError) as e:
            out={"error":str(e)};status=400
        self.send_response(status);self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(json.dumps(out).encode())
if __name__=="__main__":
    port=int(os.environ.get("PORT","8000"))
    print(f"Pickle-backed dashboard: http://localhost:{port}",flush=True)
    ThreadingHTTPServer(("0.0.0.0",port),Handler).serve_forever()

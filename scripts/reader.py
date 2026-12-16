"""Build a self-contained, offline reader from public JSON artifacts."""

import json
from pathlib import Path

from transformers import AutoTokenizer

root = Path("results")
header, *steps = [
    json.loads(s) for s in (root / "trace.jsonl").read_text().splitlines()
]
metrics = header["metrics"]
tok = AutoTokenizer.from_pretrained(
    Path(".weights", metrics["revision"]), trust_remote_code=False
)


def decode(ids):
    return [
        None if token == metrics["mask"] else tok.decode([token])
        for token in ids[metrics["prompt_tokens"] :]
    ]


states = [[None] * metrics["requested"]] + [decode(s["canvas"]) for s in steps]
policies = [
    r
    for r in json.loads((root / "raw/pilot/table.json").read_text())
    if r["task"] == "qa"
]
data = json.dumps(dict(states=states, m=metrics, policies=policies)).replace(
    "<", "\\u003c"
)
page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DiffusionServe · experiment reader</title>
<style>body{margin:auto;padding:5vw;max-width:960px;font:16px/1.55 system-ui;color:#152d38;background:#f7faf9}h1{font-size:clamp(32px,6vw,58px);letter-spacing:-.055em;margin:14px 0}h2{margin:0 0 12px}small,b{color:#00776b}small{font-weight:700;letter-spacing:.1em}section{border-top:1px solid #aec9c6;margin-top:32px;padding-top:24px}#cells{display:flex;flex-wrap:wrap;gap:5px;margin:20px 0}span{background:#d2efe8;border-radius:4px;padding:6px 8px;font:14px monospace;white-space:pre-wrap}span.mask{background:#e5ebee;color:#637783}input{width:100%;accent-color:#00776b}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #dae4e4;padding:6px 0}td:first-child,th:first-child{text-align:left}tr.best{background:#cff0e6}meter{width:40%}p{max-width:75ch}</style>
<small>DIFFUSIONSERVE &nbsp; / &nbsp; RTX 5050 LAPTOP &nbsp; / &nbsp; BF16</small>
<h1>Inside one diffusion run</h1>
<p>Replay the committed token IDs for the prompt “Return only JSON with key x and value 2.” Special tokens stay visible even after EOS. This is a recorded trace from the Python 3.11 wheel check.</p>
<section><h2 id="count"></h2><input aria-label="Denoising step" id="step" type="range" min="0" value="6"><div id="cells"></div></section>
<section><h2>Memory at admission</h2><p id="observed"></p><p>Estimated incremental components in MiB. The peak is measured separately. Reservations and weights overlap and should not be added together.</p><div id="memory"></div></section>
<section><h2>QA calibration</h2><p>Each policy saw two questions and three timing repeats. Green marks a latency and accuracy Pareto optimum. All seven policies missed both held-out QA answers.</p><table><thead><tr><th>Policy</th><th>Mean ms</th><th>Accuracy</th><th>Peak MiB</th></tr></thead><tbody id="policies"></tbody></table></section>
<script>const {states,m,policies}=DATA;
const $=i=>document.getElementById(i),mb=x=>(x/1048576).toFixed(1);
$('step').max=states.length-1;
function show(){const i=$('step').value,t=states[i];$('count').textContent='Step '+i+' of '+(states.length-1)+' · '+t.filter(v=>v!==null).length+' / '+t.length+' committed';$('cells').replaceChildren(...t.map(v=>{let item=document.createElement('span');item.textContent=v===null?'[MASK]':v.replaceAll('\\n','↵');if(v===null)item.className='mask';return item}))}
$('step').oninput=show;show();
$('observed').textContent='Resident weights '+mb(m.weights)+' MiB · observed peak '+mb(m.peak)+' MiB · reserved peak '+mb(m.reserved_peak)+' MiB';
for(const [k,v] of Object.entries(m.estimate)){const line=document.createElement('div'),bar=document.createElement('meter');bar.max=Math.max(...Object.values(m.estimate));bar.value=v;line.append(bar,' '+k+' '+mb(v));$('memory').append(line)}
for(const p of policies.sort((a,b)=>a.ms-b.ms)){const tr=$('policies').insertRow();if(!policies.some(q=>q.ms<=p.ms&&q.quality>=p.quality&&(q.ms<p.ms||q.quality>p.quality)))tr.className='best';for(const v of [p.name,p.ms.toFixed(1),p.quality*100+'%',mb(p.peak)])tr.insertCell().textContent=v}
</script></html>"""
(root / "reader.html").write_text(
    page.replace("=DATA;", "=" + data + ";"), encoding="utf8"
)

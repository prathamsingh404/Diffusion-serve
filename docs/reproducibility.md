# Reproducing the evidence
Start with the Windows or CPU setup in the [README](../README.md). Work in the repository root. The dLLM runner additionally needs Git and access to commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed. It reads only the pinned sampler, scheduler and Qwen2 objects. Local model directories must correspond to the revision in their name. Re-run fetch to verify file hashes.

Use a fresh checkout when regenerating the fixed filenames under results. For ordinary comparisons write to a new runs directory. Keep the machine on external power, record other GPU activity and rerun doctor. For example, after installing all extras and downloading weights, use PowerShell.

```powershell
git clone https://github.com/ZHZisZZ/dllm.git .upstream/dllm
python scripts/reference.py mdlm .weights/a284e895a6248256baf2f60502e54aba61b24c1a
python scripts/reference.py bd3lm .weights/4bcf3a00ba6ec28d9cf9c3ebc4a5a5dc01c6023c
python scripts/reference.py mdlm .weights/a284e895a6248256baf2f60502e54aba61b24c1a --untied
python scripts/verify.py
python scripts/diagnostics.py
python scripts/http_smoke.py runs/http.json
python scripts/queue_bench.py runs/queue
python scripts/code_eval.py runs/code
diffserve profile-memory --config configs/experiments/memory.yaml --run-dir runs/memory
diffserve calibrate --config configs/experiments/calibration.yaml --run-dir runs/pilot
foreach ($name in 'ar','coder','block','baseline','transfer','ablation') {
    diffserve benchmark --config "configs/experiments/$name.yaml" --run-dir "runs/$name"
}
diffserve report --run-dir runs/pilot
```

The AR run downloads Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 on first use. HumanEval and the guest runtime download to .weights. The optional code runner resumes existing task files. Keep its directory specific to one configuration. Reference scripts write tracked diagnostics. Use the following commands to rebuild the committed figures and HTML from the shipped raw tree.

```powershell
python -c "from diffusionserve.report import build; build('results')"
python scripts/reader.py
```

The reader needs only the pinned tokenizer to build. The generated HTML works offline. The historical raw directory name for baseline.yaml is tasks. The report builder expects that release tree. Repeated timings are noisy. Reproduction criteria are identical greedy histories in the primary environment, no unaccounted failures and traceable statistics. Exact milliseconds are not required.

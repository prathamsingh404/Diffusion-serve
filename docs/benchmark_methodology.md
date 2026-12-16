# Pre-experiment analysis plan
Use one laptop, one resident model at a time. Fixed seed 42. Warm up before wall timing. Compare identical prompts, limits and scorer. Alternate or randomize order. Collect at least three timing replicates per stable cell, counting unique prompts once for quality. Report descriptive results only below 100 independent prompts per group. Use paired resampling over prompts for larger sets. Avoid claims of noninferiority. Fixed empirical tolerance 0.05 absolute task success loss, require completed outputs. Calibration picks the fastest measured eligible mean, with reference fallback on missing coverage. No test-driven threshold changes.

|Hypothesis|Baseline → intervention|Measure and null|Major confounder|
|---|---|---|---|
|H1|fixed or analytical → empirical budget|no decrease in unsafe admissions at comparable acceptance on unseen shapes|fragmentation and display use|
|H2|reference → calibrated schedule|no lower mean latency at tolerance on held-out tasks|EOS and output length|
|H3|dense → selective or chunked|no decrease in peak allocated bytes on matched shapes, check token agreement separately|allocator and reduction order|
|H4|sequential → compatible batches|no gain in requests/s with p95 within 10%|arrival pattern and padding|
|H5|matched AR → diffusion|no workload with lower completion time at tolerance|training data and tokenizer|
|H6|fresh → stale prefix|no decrease in quality, record first changed argmax even without score loss|floating point drift|
|H7|local → transferred calibration|no increase in violation frequency across tasks, lengths or models|small groups|

For H1/H3 require unchanged generation settings. A software limit violation is not an actual OOM. A successful code parse is not functional correctness. Never execute generated programs in the host interpreter.

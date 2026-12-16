# Experiment registry

The YAML records are replay metadata. Execute the indicated command with the matching inputs. See [reproduction instructions](reproducibility.md) for setup. All CUDA measurements are exploratory. The config field points to an executable sweep when applicable.

|ID|Question|Evidence and caveat|
|---|---|---|
|[E00_environment_validation](../configs/registry/E00_environment_validation.yaml)|Does the wheel execute on SM120?|[Data](../results/hardware.json) · FP16 and BF16 probes. Forced Flash failed.|
|[E01_reference_model_correctness](../configs/registry/E01_reference_model_correctness.yaml)|Do committed positions match upstream?|[Data](../results/checks.json) · Initial uncached BD3 mismatch. Upstream cache paths pass.|
|[E02_memory_scaling](../configs/registry/E02_memory_scaling.yaml)|How does allocation scale?|[Data](../results/raw/memory) · 117 attempts including 12 rejections.|
|[E03_memory_prediction](../configs/registry/E03_memory_prediction.yaml)|How large are held-out forecast errors?|[Data](../results/raw/memory) · Hold out sequence lengths 256 and 1024.|
|[E04_admission_control](../configs/registry/E04_admission_control.yaml)|How many successful shapes would be denied?|[Data](../results/raw/memory) · Offline budget replay. No physical OOM.|
|[E05_confidence_decoding](../configs/registry/E05_confidence_decoding.yaml)|How do seven policies compare?|[Data](../results/raw/pilot) · Four test prompts. No strict successes.|
|[E06_quality_calibration](../configs/registry/E06_quality_calibration.yaml)|Does the chosen policy meet the floor?|[Data](../results/raw/pilot) · Separate calibration and test rows. Floor missed.|
|[E07_logits_memory_optimization](../configs/registry/E07_logits_memory_optimization.yaml)|Does selective projection save peak allocation?|[Data](../results/raw/ablation) · Two context lengths. Also see head.json.|
|[E08_cache_accuracy](../configs/registry/E08_cache_accuracy.yaml)|Can prefix reuse change outputs?|[Data](../results/raw/ablation) · Two approximate intervals. Also see raw/block.|
|[E09_request_batching](../configs/registry/E09_request_batching.yaml)|How do bursts affect completion?|[Data](../results/raw/queue) · 30 trials. Deadlines counted.|
|[E10_autoregressive_comparison](../configs/registry/E10_autoregressive_comparison.yaml)|How do matched AR controls compare?|[Data](../results/raw/coder) · Also raw/ar. Different session timing.|
|[E11_cross_workload_generalization](../configs/registry/E11_cross_workload_generalization.yaml)|Does rank transfer to another length or model?|[Data](../results/raw/transfer) · Also raw/block. No strict success.|
|[E12_final_ablation](../configs/registry/E12_final_ablation.yaml)|How do trace and reduction modes change cost?|[Data](../results/raw/ablation) · Three repeats, two prompts. See also tasks and code-final.|

Additional checks include [the Coder code sample](../results/raw/code-final), [earlier interrupted controls](../results/raw/code), [head profiler](../results/profile.txt), [HTTP lifecycle](../results/http.json), [block transfer](../results/raw/block), [mixed tasks](../results/raw/tasks), [uncorrected upstream outputs](../results/reference-mdlm.json) and [the full schedule](../results/reference-mdlm-full.json).

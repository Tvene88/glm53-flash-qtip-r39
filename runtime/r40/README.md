# APEX-FOLD R4.0 standalone runtime

This loader serves the R4.0 mixed-precision archive on a single CUDA device. The reference run used Windows 11, an RTX 5090 with 32 GB VRAM, a 16.25 GiB GPU expert pool, and 128 GiB system RAM. Its software stack was Python 3.14, PyTorch 2.11.0.dev20260124+cu128, CUDA 12.8, NumPy 2.4.1, SciPy 1.16.2, and Transformers 5.15.0. Install a CUDA-enabled PyTorch build that supports Blackwell and provides NVRTC, plus NumPy, SciPy, Transformers, and Jinja2. The runtime compiles its CUDA kernels at first startup.

Use a local copy of the R4.0 checkpoint or download the `r40-889` Hugging Face revision when available. The snapshot contains `fold_manifest.json`, 42 pairs of layer headers and slabs, `merged_routers_bf16.pt`, `r34_vocab_keep.json`, and `GLM53-backbone-r34h/`. The slabs are ready for memory mapping. Use `SHA256SUMS` to verify the downloaded model files.

Run these commands from the GitHub checkout root.

```powershell
python runtime/r40/serve_r40.py --model-dir .\models-r40 --check
python runtime/r40/serve_r40.py --model-dir .\models-r40 --port 8088
```

The first command checks the archive structure, fixed W16 expert order, router digest, and required backbone files without starting CUDA. `--backbone-dir` and `--vocab-keep` can point to separate local copies. The server uses the measured profile in `profile.json`, including a 524,288-token combined input and generation limit and MTP disabled. It listens on `127.0.0.1`.

After startup, run a short OpenAI-compatible smoke request from another terminal.

```powershell
Invoke-RestMethod http://127.0.0.1:8088/health
$request = @{
    model = 'glm-5.3-flash-apex-fold'
    messages = @(@{role = 'user'; content = 'Reply with the word ready.'})
    max_tokens = 16
    enable_thinking = $false
} | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8088/v1/chat/completions -Method Post -ContentType 'application/json' -Body $request
```

The health response should show `status: ok`. The completion response should contain text in `choices[0].message.content`. The startup and throughput measurements in the release notes use the native engine. Prompt intake and end-to-end request latency vary with occupied context, cache reuse, and client settings.

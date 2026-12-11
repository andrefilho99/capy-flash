# Capy/NInfer prefill scheduler audit (v0.17.0)

**Scope:** source/documentation audit only; no GPU use and no production edits. Checkout: `ValerioDolci/capy-flash` tag `v0.17.0`, commit `a26d0ce5bd826db2fc8000b09576c361dabce467`.

## Finding: serialization is deliberate, decode fairness is already bounded

- `docs/serving/execution.md:3-7,15-18` documents one Engine worker and one request's prefill at a time; a request joins the compact decode batch only after its prefill completes. The docs cite ~31 s for a 120k Flash-Next prompt on the documented pair (not directly comparable to this Qwen4 workload).
- `src/runtime/engine/scheduler.h:242-259` permits only one staged `prefill_lane_`; while it is runnable, decode gets a round after each prompt unit and additional rounds according to `decode_owed` / `--decode-share`.
- `src/runtime/engine/engine_core.h:1547-1568,1732-1746,2510-2543` binds the lane at admission, executes one `advance_prefill()` unit per iteration, clears ownership at completion, and measures decode-share debt from unit durations. Chunk size controls scheduling granularity, not number of parallel prefills.
- `scheduler.h:254-257` gives prefill a turn after a decode unless decode is owed more service. With no decode work, prefill proceeds continuously. No evidence justifies changing this policy to parallelize four prompt prefills.

## Smallest safe fairness patch

**No source patch is justified by this audit.** Start with a configuration-only A/B of `--prefill-chunk` on the exact Qwen4 run. It's a documented positive multiple of 128 (CLI default 1024, `docs/cli.md:200`); the 27B profile uses 2048 (`docs/serving/capy-flash.md:48`). Smaller chunks create more boundaries, reduce the longest non-preemptive unit, and can improve responsiveness of existing decode / visibility of progress, at the cost of per-unit overhead and potentially lower aggregate prefill throughput. They do not concurrently prefill queued prompts or guarantee FIFO prompt-to-prompt fairness.

If measurements later establish a **prompt-to-prompt fairness** issue, do not merely rotate `prefill_lane_` or add another lane: current `ProgramImpl::advance_prefill` holds mutable per-request continuation state (`src/models/qwen3_5/program/prefill.cpp:1118-1134` onward), and scheduler admits only one staged owner. A safe interleaving design needs explicit proof/tests for continuation, KV row publication, state images and TP2 peer binding. The source audit does not establish that lane switching mid-prefill is safe.

## Existing knobs and instrumentation

- `--prefill-chunk N`: primary low-risk granularity knob; multiple of 128, default 1024 (`docs/cli.md:200`; validation in `src/serve/serve_options.cpp:1586`). Test a controlled ladder, e.g. 1024 → 512 → 256, not a live production change during an active run.
- `--decode-share F`: gives existing decoding requests `F` times each prompt unit's time, with at least one decode round/unit; default 0 (`docs/serving/options.md:20`). This explicitly trades prompt progress for decode service; it does not fix serial prompt TTFT.
- `request_done.timings_seconds` already logs `prepare`, `ttft`, `vision`, `prefill`, `decode`, `total` (`docs/serving/request-log.md:58-69`). Use computed/uncached prompt tokens and fresh prompts in the A/B.
- `/stats` live data shows `waiting`, `prefilling`, `unit` duration, prefill rates and per-request `prefill_progress` (`docs/serving/endpoints.md:40-48,68-72`). This is enough to distinguish queueing from active prefill.
- TP2 subcomponent timing: `NINFER_QWEN4_PLE_TIMING=1` emits per-prefill PLE gather/prefetch durations (`docs/capy-flash/diagnostics.md:65`; implementation `src/models/qwen3_5/execution/text_forward_context.cpp:64-88`). It is narrow, not full TP2 transfer timing. `NINFER_TP_EXCHANGE_PREFETCH_KIB` controls decode mailbox L2 prefetch (`src/models/qwen3_5/program/tp2/program_impl_tp2.inc:272-276`), not prefill instrumentation.
- `NINFER_TP_HOST_EXCHANGE` controls eager/prefill exchange transport; `auto` enables host staging without P2P and `1` forces it (`docs/capy-flash/diagnostics.md:96`). Avoid changing it in the first A/B because it changes transport and the diagnostic docs flag timing/precision implications.

## TP2 implications for the reported host

`docs/maintainer/tensor-parallel.md:258-269` says eager calls (every prefill) choose pinned-host `HostExchange` without P2P (or with `--elastic`) and `PeerLanes` with P2P. For 2x5060 Ti without P2P, host-staged exchange is expected. First compare stock settings against only a smaller prefill chunk. If prefill remains slow, correlate `request_done` prefill seconds and `/stats` progress with PLE timings and existing transport telemetry before proposing instrumentation or transport changes.

## Verification / state

- Read-only source audit; no CUDA/GPU tools used.
- No source files changed; this report is the only created file.
- Pinned checkout is detached at v0.17.0; no production changes.
- Unit/build tests were not run: no source patch was justified, and tests would not establish performance on the target GPU workload.

# Regression tests on A10G, run 2 (2026-12-07)

Kit `mamba-state/gpu-kit-test` at c959b21; instance i-0f5755c0c65f50055, Spot g5.xlarge.

- `test_scheduler.py`: the new `test_spec_decode_padding_skipped_for_fresh_one_token_prompt` fails on base and passes with the fix.
  The other three failures (`test_async_scheduling_pp_allows_rescheduling_with_output_placeholders`, `test_max_loras_counts_running_request_awaiting_output`, `test_diffusion_read_deferral_keeps_a_longer_pp_wait`) fail on both sides.
- The e2e test could not run: with `VLLM_BATCH_INVARIANT=1` the engine refuses Qwen3.5 (`VLLM batch_invariant mode is not supported for GDN_ATTN.`); no Mamba or GDN backend supports batch invariance.
- Run 1 (not kept, session ended mid-run) showed the earlier `check_logprobs_close` top-5 version passing on base, so that version did not guard the bug.

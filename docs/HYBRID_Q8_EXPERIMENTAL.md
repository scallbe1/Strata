# Experimental hybrid Q8 tensor split (four Ampere cards)

The ordinary Strata native service is unchanged. The split engine uses all four GPUs for each layer and retains a host copy of routed Q8 experts; cold experts come from host RAM. No Q8 checkpoint conversion is required by the packed reader. The packed path requires its original dense GGUF, expert pack, BF16 token GGUF and scaled E4M3FN PLE GGUF, plus a split-engine routing profile matching the model.

Opt in through the run config (not the production service): `"split_engine": "on"`, `"split_hybrid": true`, and for 262144 context `"split_hybrid_long_context": true`. Supply an absolute `FNX_EXPERT_PROFILE` path in the environment. The executable must contain the packed and/or long-context capability markers. The launcher keeps the original fallback configuration. Long context uses one lane, int8 KV, and conservative 4096 x 2 prefill. It reserves additional VRAM for the FP16-equivalent pool; actual free memory is checked after loading weights.

## Before deploying

- Build the four-card sm_86 CUDA executable from this branch, in a separate test location.
- Check the exact native pack and sidecar formats, PIN/memory-lock limits, and routing-profile compatibility.
- Compare deterministic token IDs/logits to the native engine before measuring speed.
- Use a short prompt, then 8K, 64K, 128K, and finally 262K. Record both TTFT and decode speed, memory, host RAM, and GPU errors. Stop on any allocation failure or mismatch.
- Only migrate the production service after those checks pass. No 262K real-model run, CUDA validation, or speedup is claimed by the host unit tests.

# 121: The GPU synapse passes become the default

*2026-12-08. Owner: "make the GPU path the default, now that we have it moving faster".*

`fused.FusedDrive` uses the GPU (`fused_gpu.py`, note 120) whenever a CUDA GPU is usable; `SYN_GPU=0` keeps the CPU
path, and if the GPU state cannot be created (e.g. not enough GPU memory) it warns and stays on the CPU. Exact mode
(`LITTLEBRAIN_FAST=0`) never uses it: the reference brain stays bit-identical; all tests pass.

Seconds per decision, today's brain: 0.66 (20-step look), 0.47 with the opt-in 12-step look (`LOOK_STEPS=12`);
capped 1M brain 2.17. Since the speed work began (1.48 s): ~2.2× faster by default, ~3.2× with the shorter look.

Not settled by the multi-seed rule (AGENTS.md): GPU runs are not repeatable (the GPU sums in a varying order), single
runs matched the CPU's range on key-door and the sleep test (note 120). The owner chose the default on speed.

Where a decision's time goes now (profile, 3 decisions): channel gathering ~30% (Python loops over the pooled
pathways), cell input sums / rate updates / homeostasis ~25%, the fused passes' Python setup ~15%, GPU work and
transfers ~15% (about 100 small parameter uploads per step).

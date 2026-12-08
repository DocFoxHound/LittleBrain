# 122: Speed: vectorised channel gathering and bundled GPU uploads

*2026-12-08. Owner: "do steps 2-5" of the list after note 121 (2 channels, 3 uploads, 4 cell work, 5 opt-in checks).*

## Step 2: channel gathering vectorised (fast mode only; exact mode keeps the loop)
Of 314 pooled pathways, 281 are on the coarse 8×8 map with a handful of kernels, 19 involve finer maps and 14 are
broadcast signals. Per phase a plan (rebuilt when the ablated pathways change) turns the coarse pathways and signals
into: every group pooled per tile in one bincount, each pathway's sources averaged by one small matrix, each kernel
applied to all its pathways in one product, and everything scattered to the destinations in one bincount; the fine
pathways keep the per-pathway code. Same channels as the loop to 7e-7 (summation order); 2.75 → 0.82 ms (inhibitory
phase) and 2.21 → 1.20 ms (excitatory phase) per call.

## Step 3: GPU uploads bundled
The GPU passes sent each per-bank setting as its own array (~100 small transfers per step); now one array per number
type, the per-cell inputs together, the branch gates whole. GPU vs CPU still within 2e-6 per step.

Today's brain: 0.66 → **0.60 s** per decision (default 20-step look).

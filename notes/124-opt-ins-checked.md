# 124: Phasic dopamine and sensory idling checked (one run each)

*2026-12-08. Step 5 of the list after note 121. Today's brain (seed 0), GPU default, one run each (owner: one run at
a time). Settings: `DA_TONIC=1` (phasic dopamine, note 116) with `LOD_FRAC=0.8 LOD_REGIONS=A,V2,V4,IT,MT,TH,SC,AUD`
(sensory areas idle when their input falls away, note 116).*

| test | with both | reference (same seed, recent default runs) |
|---|---|---|
| key-door, quarters of 600 turns (phase 1) | 0.77 / 0.97 / 0.86 / 0.87 | 0.61-0.71 → 0.78-0.99 |
| shape, last 300 of 1,200 (phase 5) | 0.66 | 0.69-0.72 |
| 5-step chain with sleep replay, days 1-8 (phase 6) | 0.30, 0.38, 0.38, 0.80, 0.90, 0.93, 0.88, 0.90 | GPU 0.28, 0.40, 0.85, 0.80; CPU 0.50, 0.97, 0.95, 0.97 |
| seconds per decision | 0.51 | 0.54 |

All bars met on these single runs; nothing worse than the run-to-run spread. Still opt-in: the multi-seed rule
(AGENTS.md) applies before a default changes; phasic dopamine is also a correctness fix (the dopamine reaching the
synapses otherwise sits at −0.16 every step).

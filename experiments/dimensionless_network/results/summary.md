# Held-out viscosity: summary

Trained on nu = 0.005 and 0.12 only; nu = 0.02 is held out. All numbers are on the 64 unseen test profiles. Flux error: mean [min-max] over 5 training seeds (unlearned: 1 by definition). Rollout error: explicit Euler, dt = 0.000625, t = 0.32, over 64 profiles x seeds. `all_viscosities` is the main study's network, which did see nu = 0.02.

| nu | arm | flux error | rollout median | rollout 90th pct | rollout max | failures |
|---|---|---|---|---|---|---|
| 0.005 | unlearned | 1.0000 [1.0000-1.0000] | 9.38% | 12.09% | 13.91% | 0 of 64 |
| 0.005 | all_viscosities | 0.0381 [0.0363-0.0402] | 0.31% | 0.50% | 0.79% | 0 of 320 |
| 0.005 | dimensional_heldout | 0.0425 [0.0393-0.0447] | 0.34% | 0.57% | 1.02% | 0 of 320 |
| 0.005 | dimensionless_physical_heldout | 0.0496 [0.0462-0.0567] | 0.40% | 0.71% | 1.97% | 0 of 320 |
| 0.005 | dimensionless_balanced_heldout | 0.1120 [0.0957-0.1334] | 0.99% | 1.67% | 3.35% | 0 of 320 |
| 0.02 (held out) | unlearned | 1.0000 [1.0000-1.0000] | 5.01% | 6.12% | 7.67% | 0 of 64 |
| 0.02 (held out) | all_viscosities | 0.0273 [0.0267-0.0281] | 0.13% | 0.21% | 0.46% | 0 of 320 |
| 0.02 (held out) | dimensional_heldout | 1.2021 [0.5582-2.2979] | 2.72% | 8.70% | 16.78% | 0 of 320 |
| 0.02 (held out) | dimensionless_physical_heldout | 0.0940 [0.0845-0.0970] | 0.41% | 0.66% | 1.84% | 0 of 320 |
| 0.02 (held out) | dimensionless_balanced_heldout | 0.1237 [0.1042-0.1397] | 0.63% | 0.87% | 1.28% | 0 of 320 |
| 0.12 | unlearned | 1.0000 [1.0000-1.0000] | 1.29% | 1.61% | 1.95% | 0 of 64 |
| 0.12 | all_viscosities | 0.0664 [0.0611-0.0705] | 0.18% | 0.48% | 0.82% | 0 of 320 |
| 0.12 | dimensional_heldout | 0.0678 [0.0635-0.0704] | 0.18% | 0.49% | 0.84% | 0 of 320 |
| 0.12 | dimensionless_physical_heldout | 0.1701 [0.1398-0.1812] | 0.18% | 0.31% | 0.65% | 0 of 320 |
| 0.12 | dimensionless_balanced_heldout | 0.1190 [0.0935-0.1396] | 0.20% | 0.47% | 0.84% | 0 of 320 |

Selected epochs (best validation loss, out of 200):

- dimensional_heldout: 190, 200, 192, 192, 196
- dimensionless_physical_heldout: 188, 200, 196, 196, 185
- dimensionless_balanced_heldout: 200, 199, 198, 186, 192

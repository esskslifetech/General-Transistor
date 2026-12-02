# General-Transistor report - pattern workload

* engine: `native`
* frames: 120 (30.00 ms simulated)
* state hash: `0xaf80bc6397996d8f`

## Fabric

| metric | value |
| --- | --- |
| transistors | 4,503,599,627,370,496 |
| active transistors | 12,264,431,922,813 (0.2723%) |
| sector stride | 8,796,093,022,208 |
| lattice remainder | 0 |
| silicon area | 140,737 cm2 |
| switches / frame | 1.109e+19 |

## Power, thermal, clock

| metric | value |
| --- | --- |
| power | 8.425 MW (6.659 dyn + 1.766 leak) |
| power density | 59.86 W/cm2 |
| temperature | 82.0 C max / 62.5 C avg |
| clock | 3.599 GHz @ 0.666 V |
| throttle | 85.7% of nominal |

## Device slice

| metric | value |
| --- | --- |
| devices modelled | 16,384 |
| evaluations / frame | 16,384 |
| Ion | 18.36 uA |
| Ioff | 0.330 nA |
| gate delay | 41.47 ps |
| switching energy | 149.7 aJ |

## Throughput

| metric | value |
| --- | --- |
| MAC/s | 7.562e+17 |
| FLOPS | 1.512e+18 |
| MAC/J | 8.975e+10 |
| executed MACs / frame | 1310720 |

## Workload

| metric | value |
| --- | --- |
| pattern | 0 |
| pattern_size | 64 |
| cores | 256 |
| ipc | 4 |
| system_mac_s | 7.56158e+17 |
| compute_util | 0.0285542 |
| memory_util | 0.126026 |
| noc_util | 0.756158 |
| stall_frac | 0.971446 |
| arithmetic_intensity | 6 |
| executed_macs | 1.57286e+08 |
| iterations | 120 |
| sim_time_s | 0.03 |
| domain_time_s | 61.44 |
| amplitude | 11.2354 |
| energy | 30759.3 |
| residual | 0.344831 |
| cfl | 0.08 |

![snapshot](pattern_report.png)

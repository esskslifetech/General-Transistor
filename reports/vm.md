# General-Transistor report - vm workload

* engine: `native`
* frames: 240 (60.00 ms simulated)
* state hash: `0xb1625a16628102a3`

## Fabric

| metric | value |
| --- | --- |
| transistors | 4,503,599,627,370,496 |
| active transistors | 12,605,479,196,420 (0.2799%) |
| sector stride | 8,796,093,022,208 |
| lattice remainder | 0 |
| silicon area | 140,737 cm2 |
| switches / frame | 1.165e+19 |

## Power, thermal, clock

| metric | value |
| --- | --- |
| power | 9.032 MW (7.093 dyn + 1.939 leak) |
| power density | 64.18 W/cm2 |
| temperature | 78.8 C max / 64.4 C avg |
| clock | 3.697 GHz @ 0.672 V |
| throttle | 88.0% of nominal |

## Device slice

| metric | value |
| --- | --- |
| devices modelled | 131,072 |
| evaluations / frame | 131,072 |
| Ion | 17.66 uA |
| Ioff | 0.655 nA |
| gate delay | 41.87 ps |
| switching energy | 152.2 aJ |

## Throughput

| metric | value |
| --- | --- |
| MAC/s | 1.155e+08 |
| FLOPS | 2.311e+08 |
| MAC/J | 12.79 |
| executed MACs / frame | 6956830 |

## Workload

| metric | value |
| --- | --- |
| guest_instructions | 6.95683e+06 |
| guest_ips | 1.1554e+08 |
| guest_boots | 562 |
| guest_faults | 0 |
| guest_result | 2.84252e+09 |
| guest_pc | 2.14748e+09 |
| console_bytes | 4070 |
| vm_isa | 2 |
| vm_abi | 0 |
| vm_ram_mb | 225 |
| vm_ipc | 2 |
| vm_max_inst | 400000 |

## Guest console

```
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
gt-vm riscv64/linux: guest alive, 64 words x 32 rounds
```

![snapshot](vm.png)

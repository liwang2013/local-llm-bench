# Measured single-turn results

Measurements were captured on an Apple M5 with 24 GiB unified memory, macOS 27.2.1,
LM Studio 0.4.26+4 and llama.cpp/Metal 2.86.1. Standard and Full were independent,
with 96 and 240 completed requests and zero transport failures in both. The
[Full summary](summary.csv), [category breakdown](categories.csv), [paired results](paired.csv)
and [per-case comparison](paired-cases.csv) contain reviewed aggregates.

![Full 12B quantization results](quantization.svg)

Against 12B Q8, the median paired peak RSS decreased 4.97 GiB for Q4 and 2.48 GiB for Q6.
Median paired time to first visible text fell by 81.37 ms and 28.27 ms respectively.
All 60 paired normalized answers matched across the 12B configurations and each scored 45/60
(75%). R2, T2 and T3 accounted for all of their failures. T2 selected the correct tool and IDs
with an additional, undeclared argument.

![Full similar-weight-size results](similar-size.svg)

E4B Q6 achieved 50/60 (83.3%) with median TTFT of 137 ms versus 451 ms for 12B Q4.
The median paired RSS difference favored E4B by 1.38 GiB. Tool results were 10/15 and 5/15
respectively. E4B passed T2 and T3 and failed T1 by putting the job ID outside the arguments
object. The models differ in capacity, structure, and quantization.

## Sampling experiment

The separate 0.7-temperature experiment completed 80/80 requests with no transport failures.
Compare with the same four cases and five rounds from Full at temperature zero.

| Configuration | Correct at 0 | Correct at 0.7 | Agreement at 0 | Agreement at 0.7 |
| --- | ---: | ---: | ---: | ---: |
| A · 12B Q4_K_M | 15/20 | 14/20 | 100% | 90% |
| B · 12B Q6_K | 15/20 | 15/20 | 100% | 100% |
| C · 12B Q8_0 | 15/20 | 15/20 | 100% | 100% |
| D · E4B Q6_K | 15/20 | 16/20 | 100% | 75% |

The matched subset has only four distinct cases. Treat these differences as observations for
this workload. See the [measurement protocol](methodology.md).

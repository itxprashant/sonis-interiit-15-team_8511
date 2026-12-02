# Summary

The default ByT5-small training completed on one A100 and stopped early after
epoch 5, with its best dev loss of **0.1471** at epoch 3. It produced all
**5,149** requested dev/test corrections. The output changed 4,580 inputs
(88.95%); this is only an output-change rate, not an accuracy score. No WER/CER
or human evaluation was run.

Full run details and limits: [`RESULTS.md`](./RESULTS.md). Machine-readable
summary: [`results/byt5-small/summary.csv`](./results/byt5-small/summary.csv).

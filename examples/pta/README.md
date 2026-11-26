# Pulsar-timing examples

Continuous-wave (CW) searches on NANOGrav 15-year data with
[Discovery](https://github.com/nanograv/discovery). They drove much of the
package's development and stay here as examples. They are not part of the
package.

| File | What it is |
|---|---|
| `cw_discovery.py` | Two-stage CW search: noise posterior, then `TemperedSMC` from the noise model to the CW model, whose `log_Z` is the log Bayes factor |
| `cw_discovery_models.py` | NumPyro models around Discovery's decentered coefficient likelihood |
| `cw_fstat.py` | A fixed-noise F-statistic surrogate of the CW likelihood, and an `IndependenceProposal` built from it |
| `results/` | Benchmark results on the 67-pulsar array |
| `notebooks/` | The marimo notebook used for the GPU runs (paths are those of a molab sandbox) |

Discovery is imported from a checkout, not installed:

```sh
DISCOVERY_PATH=../discovery/src pixi run -e examples python examples/pta/cw_discovery.py --pulsars 3 --inject -13.5
```

The search is paused. Recovery of an injected signal is not yet demonstrated.

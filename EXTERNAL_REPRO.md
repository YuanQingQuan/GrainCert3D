# Replaying the external baselines

The public package intentionally omits the vendored Q-RBSA and PolyMicros source
trees. To replay those baselines:

```bash
mkdir -p data/external
git clone https://github.com/UCSB-VRL/Q-RBSA.git data/external/qrbsa
git -C data/external/qrbsa checkout 2203058b2c6aa7d246448d7749f2fb2047c7cb12
git clone https://github.com/Zraxix/PolyMicros.git data/external/polymicros
git -C data/external/polymicros checkout 9fb97e16d01565f99c08491fa9c2efdd40872993
```

The audit scripts expect the directory layout described in their module
docstrings. The external projects are not covered by this package's MIT licence.

# Discovered equations (fitted on the full record 1865-2022, time in years)

## Linear coupled model

```
d(NAO)/dt = -0.899 NAO +0.093 AMO
d(AMO)/dt = +0.004 NAO -0.273 AMO
```

## Hasselmann stochastic model

```
d(NAO)/dt = -0.901 NAO +0.000 AMO
d(AMO)/dt = +0.004 NAO -0.273 AMO
```

## SINDy, threshold 0.2

```
d(NAO)/dt = -0.907 NAO + -0.498 NAO AMO +  0.847 AMO^2
d(AMO)/dt = -0.276 AMO
```

AMO damping time scale tau = 3.7 years (95% block-bootstrap CI 2.3-4.6).

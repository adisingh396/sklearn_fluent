# sklearn_fluent
`fluent_it(x, y)` returns a fitted equation and an R² score displayed as a percentage.
Provide at least two samples with one target per row. A flat list or a single
column works for `y`. For multiple features, use one row per sample in `x`.
Invalid sample shapes and non-finite values return a string starting with `Error:`.

## You can get it at [sklearn_fluent](https://pypi.org/project/sklearn-fluent/0.0.1/)
or 
``` bash
pip install sklearn_fluent
```

# Usage
``` python
from sklearn_fluent import fluent_it
# for linear_regression
xlist = [4,123,21,312,313]
ylist = [21,23,124,12,31]
fluent_it(xlist,ylist)
```
Result:
```bash
>> 'f(x): 8.2377x - 0.0899x^2 + 0.0002x^3 - 10.8391\naccuracy: 99.7%'
```
``` python
# for multi_regression
xlist = [[432,423,42],[14,213,32],[2432,23,2]]
ylist = [5,234,212]
fluent_it(xlist,ylist)
```
Result: 
```bash
>> 'f(x): -0.0824a - 0.9238b - 0.0571c + 433.7416\naccuracy: 100.0%'
```

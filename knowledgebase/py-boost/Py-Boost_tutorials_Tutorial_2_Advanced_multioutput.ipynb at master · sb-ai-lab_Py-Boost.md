Py-Boost

8 1 Code

- Issues Agents Projects

btbpanda ONNX and serialization

Raw Preview Code Blame

# Advanced options for multioutput handling

## Imports

**In [1]:**

```python
import os
# set the device to run
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

os.makedirs('../data', exist_ok=True)

import numpy as np
import pandas as pd
from pandas import Series, DataFrame

from sklearn.model_selection import train_test_split

from py_boost import GradientBoosting, SketchBoost

# strategies to deal with multiple outputs
from py_boost.multioutput.sketching import *
from py_boost.multioutput.target_splitter import *
```

## Downloading data from OpenML

**In [2]:**

```python
!wget https://www.openml.org/data/get_csv/19335692/file1c556677f875.csv -O ../data/helena.csv
```

**Output:**

```text
--2024-06-03 11:16:12--  https://www.openml.org/data/get_csv/19335692/file1c556677f875.csv
Resolving www.openml.org (www.openml.org)... 131.155.11.11
Connecting to www.openml.org (www.openml.org)|131.155.11.11|:443... connected.
HTTP request sent, awaiting response... 200 OK
Length: unspecified [text/plain]
Saving to: ‘../data/helena.csv’
../data/helena.csv      [      <=>           ]  14.56M  11.1MB/s    in 1.3s
2024-06-03 11:16:38 (11 1 MB/s) - ‘ /data/helena csv’ saved [15271704]
2024 06 03 11:16:38 (11.1 MB/s)    ../data/helena.csv  saved [15271704]
```

**In [3]:**

```python
data = pd.read_csv('../data/helena.csv')

data
```

- class V1 V2 V3 V4 V5 V6 V7 V8 V9 ... V18 V19

- 0 41 0.005521 0.080556 0.110417 0.490822 0.586406 0.066414 0.092206 0.116352 0.379310 ... -0.342986 78.6894 17.23

- 1 92 0.049398 0.147917 0.541667 0.542865 0.515608 0.105128 0.475550 0.049555 0.383460 ... 2.639370 59.7879 5.39

- 2 24 0.548663 1.000000 1.000000 0.397029 0.627398 1.023440 1.004220 0.027381 0.451337 ... 0.137427 58.1429 -3.36

- 3 29 0.023073 0.206250 0.238889 0.622998 0.764067 0.202599 0.177892 0.071232 0.531712 ... 0.477009 55.4798 -1.05

- 4 91 0.224427 0.433333 0.902083 0.814199 0.576879 0.344413 0.822975 0.026121 0.425875 ... 0.521306 76.8475 -19.37

- ..........................................

65191 88 0.007292 0.152083 0.061111 0.114431 0.406104 0.143170 0.053086 0.129365 0.215442 ... 1.265300 53.2951 -1.4

65192 77 0.411279 1.000000 0.430556 0.503805 0.207163 1.003740 0.412067 0.017673 0.044771 ... -2.842380 91.1178 -0.00

65193 71 0.999352 1.000000 1.000000 0.501360 0.501075 0.999384 0.999414 0.009636 0.000648 ... 0.213472 84.4141 2.04

65194 24 0.206175 0.383333 0.944444 0.749915 0.550936 0.292477 0.830921 0.033542 0.430515 ... 0.879472 61.4110 17.35

65195 9 0.003096 0.102083 0.066667 0.844969 0.054704 0.091855 0.052645 0.192523 0.545068 ... -1.676500 93.1596 0.55

65196 rows × 28 columns

**In [4]:**

```python
data['class'].value_counts()
```

**Output:**

```text
Out[4]: class
  78    4005
  55    3063
  40    2992
  39    2623
  38    2216
        ...
  56     121
  75     121
  32     119
  34     116
  10     111
  Name: count, Length: 100, dtype: int64
```

Looks like we have 100 classes here ...

**In [5]:**

```python
X = data.drop('class', axis=1).values.astype('float32')
y = data['class'].values.astype('int32')

X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
```

## Traininig a multiclass model

A simple use case for training a multiclass problem is the same as for regression. By default py_boost builds multioutout trees to handle multioutput problems (single tree outputs a vector of length 100 for 100 class task).

**In [6]:**

```python
%%time
model = GradientBoosting(
    'crossentropy',
     ntrees=10000, lr=0.03, verbose=100, es=300, lambda_l2=1, gd_steps=1,
     subsample=1, colsample=1, min_data_in_leaf=10, use_hess=True,
     max_bin=256, max_depth=6, debug=True
)

model.fit(X, y,
          eval_sets = [{'X': X_test, 'y': y_test}])
```

**Output:**

```text
[11:16:41] Stdout logging level is INFO.
[11:16:41] GDBT train starts. Max iter 10000, early stopping rounds 300
[11:16:42] Iter 0; Sample 0, Crossentropy = 4.285501528878882;
[11:16:48] Iter 100; Sample 0, Crossentropy = 2.776514677504898;
[11:16:55] Iter 200; Sample 0, Crossentropy = 2.653074406126989;
[11:17:01] Iter 300; Sample 0, Crossentropy = 2.6105114034455075;
[11:17:09] Iter 400; Sample 0, Crossentropy = 2.5903803264512146;
[11:17:16] Iter 500; Sample 0, Crossentropy = 2.578669364783949;
[11:17:24] Iter 600; Sample 0, Crossentropy = 2.5710490146934406;
[11 17 31] I 700 S l 0 C 2 5672467579364637
[11:17:31] Iter 700; Sample 0, Crossentropy = 2.5672467579364637;
[11:17:39] Iter 800; Sample 0, Crossentropy = 2.5645683355765847;
[11:17:47] Iter 900; Sample 0, Crossentropy = 2.562009018108624;
[11:17:54] Iter 1000; Sample 0, Crossentropy = 2.5607421238591717;
[11:18:02] Iter 1100; Sample 0, Crossentropy = 2.560525910660894;
[11:18:09] Iter 1200; Sample 0, Crossentropy = 2.5599909857168726;
[11:18:17] Iter 1300; Sample 0, Crossentropy = 2.5594438986356995;
[11:18:24] Iter 1400; Sample 0, Crossentropy = 2.559929704870011;
[11:18:31] Iter 1500; Sample 0, Crossentropy = 2.5612527504649347;
[11:18:38] Early stopping at iter 1586, best iter 1286, best_score 2.559368122095049
CPU times: user 1min 59s, sys: 506 ms, total: 2min
Wall time: 1min 59s
Out[6]: <py_boost.gpu.boosting.GradientBoosting at 0x7fc62694f1f0>
```

**In [7]:**

```python
%%time
pred = model.predict(X_test)
pred.shape
```

**Output:**

```text
CPU times: user 2.62 s, sys: 932 ms, total: 3.56 s
Wall time: 3.56 s
Out[7]: (13040, 100)
```

## Sketching strategies to speedup training

Computational costs of training multioutput models drastically increase when number of output grows. We implemented a few strategies to simplify tree structure search via gradinet matrix sketching:

- RandomSamplingSketch (recommended for use_hess=True)

- RandomProjectionSketch (recommended for use_hess=False)

- TopOutputsSketch

- SVDSketch (needs RAPIDS (cuml) to be installed)

To understand how the sketch strategy works you can explore our paper

Let us check, how it works.

**In [8]:**

```python
%%time
sketch = RandomProjectionSketch(1)
# sketch = RandomSamplingSketch(10)
# sketch = TopOutputsSketch(10)
# sketch = SVDSketch(n_components=1)

model = GradientBoosting(
    'crossentropy',
    ntrees=10000, lr=0.03, verbose=100, es=300, lambda_l2=1, gd_steps=1,
    subsample=1, colsample=1, min_data_in_leaf=10, use_hess=False,
    max_bin=256, max_depth=6,
    multioutput_sketch=sketch, debug=True
)

model.fit(X, y, eval_sets = [{'X': X_test, 'y': y_test}])
```

**Output:**

```text
[11:18:41] Stdout logging level is INFO.
[11:18:41] GDBT train starts. Max iter 10000, early stopping rounds 300
[11:18:42] Iter 0; Sample 0, Crossentropy = 4.3778085843527705;
[11:18:43] Iter 100; Sample 0, Crossentropy = 2.8830529720409874;
[11:18:44] Iter 200; Sample 0, Crossentropy = 2.734289345289923;
[11:18:45] Iter 300; Sample 0, Crossentropy = 2.6735559168503396;
[11:18:46] Iter 400; Sample 0, Crossentropy = 2.6399241611790485;
[11:18:47] Iter 500; Sample 0, Crossentropy = 2.616061705571971;
[11:18:48] Iter 600; Sample 0, Crossentropy = 2.59947891765521;
[11:18:50] Iter 700; Sample 0, Crossentropy = 2.5870792166676453;
[11:18:51] Iter 800; Sample 0, Crossentropy = 2.576737247042549;
[11:18:52] Iter 900; Sample 0, Crossentropy = 2.5697475582952003;
[11:18:53] Iter 1000; Sample 0, Crossentropy = 2.5641300738272945;
[11:18:54] Iter 1100; Sample 0, Crossentropy = 2.558705242032253;
[11:18:55] Iter 1200; Sample 0, Crossentropy = 2.5550109417491056;
[11:18:56] Iter 1300; Sample 0, Crossentropy = 2.551880022409258;
[11:18:58] Iter 1400; Sample 0, Crossentropy = 2.5490712270222247;
[11:18:59] Iter 1500; Sample 0, Crossentropy = 2.5466032260185187;
[11:19:00] Iter 1600; Sample 0, Crossentropy = 2.5448547477241568;
[11:19:01] Iter 1700; Sample 0, Crossentropy = 2.5434406010014916;
[11:19:02] Iter 1800; Sample 0, Crossentropy = 2.5426275554099385;
[11:19:03] Iter 1900; Sample 0, Crossentropy = 2.541680438963775;
[11:19:04] Iter 2000; Sample 0, Crossentropy = 2.540888919238882;
[11:19:06] Iter 2100; Sample 0, Crossentropy = 2.540244558694142;
[11:19:07] Iter 2200; Sample 0, Crossentropy = 2.54037050167521;
[11:19:08] Iter 2300; Sample 0, Crossentropy = 2.5404012748648204;
[11:19:09] Iter 2400; Sample 0, Crossentropy = 2.5405700635823854;
[11:19:09] Early stopping at iter 2404, best iter 2104, best_score 2.5401035234907927
CPU times: user 28 s, sys: 483 ms, total: 28.5 s
W ll i 27 8
Wall time: 27.8 s
Out[8]: <py_boost.gpu.boosting.GradientBoosting at 0x7fc7e33f1d20>
```

## SketchBoost

Alternatively you can use SketchBoost class with built in sketching strateges. Just define number of outputs to keep

**In [11]:**

```python
%%time
model = SketchBoost(
    'crossentropy',
     ntrees=10000, lr=0.03, verbose=100, es=300, lambda_l2=1, gd_steps=1,
     subsample=1, colsample=1, min_data_in_leaf=10,
     max_bin=256, max_depth=6,
)

model.fit(X, y, eval_sets = [{'X': X_test, 'y': y_test}])
```

**Output:**

```text
[11:19:11] Stdout logging level is INFO.
[11:19:11] GDBT train starts. Max iter 10000, early stopping rounds 300
[11:19:11] Iter 0; Sample 0, Crossentropy = 4.377808584599463;
[11:19:12] Iter 100; Sample 0, Crossentropy = 2.8830498432815292;
[11:19:13] Iter 200; Sample 0, Crossentropy = 2.7342919171166464;
[11:19:14] Iter 300; Sample 0, Crossentropy = 2.6735435580216023;
[11:19:15] Iter 400; Sample 0, Crossentropy = 2.6399076860148907;
[11:19:16] Iter 500; Sample 0, Crossentropy = 2.6160517786375967;
[11:19:17] Iter 600; Sample 0, Crossentropy = 2.5994730816804905;
[11:19:19] Iter 700; Sample 0, Crossentropy = 2.587071393747626;
[11:19:20] Iter 800; Sample 0, Crossentropy = 2.5767342482806783;
[11:19:21] Iter 900; Sample 0, Crossentropy = 2.5697525339702767;
[11:19:22] Iter 1000; Sample 0, Crossentropy = 2.564136382620364;
[11:19:23] Iter 1100; Sample 0, Crossentropy = 2.5587091536295925;
[11:19:24] Iter 1200; Sample 0, Crossentropy = 2.555019138642021;
[11:19:25] Iter 1300; Sample 0, Crossentropy = 2.5518838587796298;
[11:19:26] Iter 1400; Sample 0, Crossentropy = 2.5490829014459093;
[11:19:27] Iter 1500; Sample 0, Crossentropy = 2.5466132928876233;
[11:19:29] Iter 1600; Sample 0, Crossentropy = 2.544864100418586;
[11:19:30] Iter 1700; Sample 0, Crossentropy = 2.543404580637463;
[11:19:31] Iter 1800; Sample 0, Crossentropy = 2.542338819528376;
[11:19:32] Iter 1900; Sample 0, Crossentropy = 2.5414231433604826;
[11:19:33] Iter 2000; Sample 0, Crossentropy = 2.5407974584938056;
[11:19:34] Iter 2100; Sample 0, Crossentropy = 2.540469310090527;
[11:19:36] Iter 2200; Sample 0, Crossentropy = 2.5403072050315805;
[11:19:37] Iter 2300; Sample 0, Crossentropy = 2.5402334242552453;
[11:19:38] Iter 2400; Sample 0, Crossentropy = 2.5401727140372485;
[11:19:39] Iter 2500; Sample 0, Crossentropy = 2.540646212267422;
[11:19:40] Early stopping at iter 2582, best iter 2282, best_score 2.539970374725596
CPU times: user 29.5 s, sys: 226 ms, total: 29.7 s
Wall time: 29.1 s
Out[11]: <py_boost.gpu.sketch_boost.SketchBoost at 0x7fc7e3269660>
```

**In [12]:**

```python
%%time
pred = model.predict(X_test)
pred.shape
```

**Output:**

```text
CPU times: user 948 ms, sys: 20 ms, total: 968 ms
Wall time: 963 ms
Out[12]: (13040, 100)
```

### We see a nice speed up and sometimes even a better accuracy!

### These modifications allow us to train a model faster than CatBoost does (with a similar setup).

**In [13]:**

```python
%%time
from catboost import CatBoostClassifier

model = CatBoostClassifier(
                       grow_policy='Depthwise',
                       bootstrap_type='Bernoulli',
                       subsample=1.,
                       border_count=256,
                       iterations=10000,
                       od_wait=300,
                       max_depth=6,
                       devices='0:0',
                       learning_rate=0.03,
                       l2_leaf_reg=1,
                       min_data_in_leaf=10,
                       score_function='L2',
                       model_shrink_mode='Constant',
                       **{'task_type': 'GPU', 'verbose': 100, }
                    )
model.fit(X, y, eval_set = (X_test, y_test))
```

**Output:**

```text
0: learn: 4.2940511 test: 4.3045901 best: 4.3045901 (0) total: 38.3ms remaining: 6m 22s
100: learn: 2.7026070 test: 2.8639822 best: 2.8639822 (100) total: 3.4s remaining: 5m 33s
200: learn: 2.4526124 test: 2.7287556 best: 2.7287556 (200) total: 6.57s remaining: 5m 20s
300: learn: 2.3213712 test: 2.6789284 best: 2.6789284 (300) total: 9.56s remaining: 5m 8s
400: learn: 2.2232473 test: 2.6516266 best: 2.6516266 (400) total: 12.5s remaining: 4m 58s
500: learn: 2.1449564 test: 2.6351182 best: 2.6351182 (500) total: 15.3s remaining: 4m 50s
600: learn: 2.0773091 test: 2.6237368 best: 2.6237368 (600) total: 18.1s remaining: 4m 43s
700: learn: 2.0146058 test: 2.6149345 best: 2.6149318 (699) total: 20.9s remaining: 4m 36s
800: learn: 1.9531135 test: 2.6072940 best: 2.6072841 (799) total: 23.7s remaining: 4m 31s
900: learn: 1.8969737 test: 2.6016194 best: 2.6016194 (900) total: 26.5s remaining: 4m 27s
1000: learn: 1.8410815 test: 2.5963373 best: 2.5963373 (1000) total: 29.3s remaining: 4m 23s
1100: learn: 1.7884028 test: 2.5926045 best: 2.5926045 (1100) total: 32.1s remaining: 4m 19s
1200: learn: 1.7363582 test: 2.5891221 best: 2.5891221 (1200) total: 34.9s remaining: 4m 15s
1300: learn: 1.6876309 test: 2.5862320 best: 2.5862320 (1300) total: 37.7s remaining: 4m 12s
1400: learn: 1.6391250 test: 2.5840859 best: 2.5840494 (1399) total: 40.5s remaining: 4m 8s
1500: learn: 1.5954435 test: 2.5822577 best: 2.5822577 (1500) total: 43.3s remaining: 4m 5s
1600: learn: 1.5487282 test: 2.5805571 best: 2.5805143 (1596) total: 46.2s remaining: 4m 2s
1700: learn: 1.5048336 test: 2.5793175 best: 2.5793175 (1700) total: 49s remaining: 3m 58s
1800: learn: 1.4619291 test: 2.5782481 best: 2.5781924 (1796) total: 51.8s remaining: 3m 55s
1900: learn: 1.4215630 test: 2.5770448 best: 2.5770088 (1895) total: 54.6s remaining: 3m 52s
2000: learn: 1.3810526 test: 2.5762941 best: 2.5762941 (2000) total: 57.4s remaining: 3m 49s
2100: learn: 1.3412729 test: 2.5753268 best: 2.5753268 (2100) total: 1m remaining: 3m 46s
2200: learn: 1.3069092 test: 2.5754080 best: 2.5752642 (2111) total: 1m 3s remaining: 3m 43s
2300: learn: 1.2680843 test: 2.5749533 best: 2.5749104 (2292) total: 1m 5s remaining: 3m 40s
2400: learn: 1.2329424 test: 2.5745540 best: 2.5745090 (2393) total: 1m 8s remaining: 3m 37s
2500: learn: 1.1996895 test: 2.5750626 best: 2.5744350 (2440) total: 1m 11s remaining: 3m 34s
2600: learn: 1.1656654 test: 2.5749584 best: 2.5744350 (2440) total: 1m 14s remaining: 3m 31s
2700: learn: 1.1336638 test: 2.5751603 best: 2.5744350 (2440) total: 1m 17s remaining: 3m 28s
bestTest = 2.574435032
bestIteration = 2440
Shrink model to first 2441 iterations.
CPU times: user 3min 30s, sys: 52 s, total: 4min 22s
Wall time: 1min 19s
Out[13]: <catboost.core.CatBoostClassifier at 0x7fc7e326ba00>
```

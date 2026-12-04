# What is about ?

Educational notebook on the new breakthough gradient boosting package "PYBOOST". 

### PYBOOST - is the best boosting for MULTI-target tasks

It designed especially for MULTI-Target(!) tasks.  For such tasks it consitenly outperforms the other boostings,
as well as incomparably faster. 

#### PYBOOST -> Gold on Kaggle

Pyboost is created by team lead by the Kaggle Grandmaster - Btbpanda - Anton Vakhrushev  https://www.kaggle.com/btbpanda

He and others got many gold medals on Kaggle: recent CAFA5 (https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/434064 ),
last year "Open Problems" top7-team "Chromosom", and public top2 team, etc.

Some inpendent check - PyBoost outperaforming other boostings:  "Table 2. Performance of Kinase Activity Prediction Modelsa"
https://pubs.acs.org/doi/full/10.1021/acs.jcim.3c00132

#### PYBOOST - easy to use - similar interface and params as other boostings and sklearn models

    model = GradientBoosting('mse')
    model.fit(X,Y)
    model.predict(X)
    
    Main params are similar to other boostings:
    # ntrees - number of trees (iterations)
    # lr  - learning rate
    # max_depth - maximal depth for trees
    # subsample - subsampling fraction
    # colsample - subsampleling fraction for columns
    # Etc 
    # Example:
    model = GradientBoosting('mse', ntrees=ntrees, lr=lr,  max_depth=max_depth  , subsample=subsample, colsample=colsample, min_data_in_leaf=1, min_gain_to_split=0, verbose=100  )
    

#### OP2 - easily LB-score 0.604 -  welcome improve it 

The present notebooks shares a Pyboost prediction with LB 0.604 sore - one of the best public solo-model solutions for the moment.

Welcome to improve it with more tuning.  Notebook provides simple framework to tune - just change the intervals of the params - and run it.
Submissions will be saved to CSV files. Try: more iterations, tune colsample, other params, encoders, average several random seeds, etc...
The default tuning is done by "AmbrosM" validation scheme, you can change it to MT, Random or any other scheme. The LB - CV correspondence is poor,
but still not absent. 

The LB604 file prediction can be found in Kaggle dataset: 
https://www.kaggle.com/datasets/alexandervc/open-problems-2-submits-collection?select=LB604_PyboostLeaveOneOutTsvd50maxdepth10ntrees1000lr001subsample1colsample02_Alex_nbV19.csv
or uploaded from the present notebook version 19:
https://www.kaggle.com/code/alexandervc/pyboost-secret-grandmaster-s-tool/output?scriptVersionId=149987684&select=submission_Pyboost_max_depth10_ntrees1000_lr001_subsample1_colsample02_n_components50.csv


#### PYBOOST - is for GPU

Current version of Pyboost requires GPU.

#### Organization of the notebook

    Section: " PY-BOOST Install (GPU only) " 
    Shows how to install/import pyboost - do not forget to turn on GPU.

    Section: " Modeling "
    Contains the main modeling example.
    One can see how simple is to use the pyboost.
    
    Also:
    
    a kind of grid-search loops to change some (not all) params are provided
    as well as cross-validation scoring.
    Scoring and other stastistics are saved to dataframe "df_stat" 
    It can be used to choose the best candidate for submission.
    All the models generate submissions which are saved to csv
    (To turn it off set: flag_save_each_model_submit = False) 
    
    Other sections provide auxiliary code:
    data load,     custom cross-validation scheme,     etc.
    
    The section "  Outcomes of early versions "
    contains brief results of the tuning in the early versions of the notebook.
    The main outcome seems to be - use target encoding instead of one-hot or ordinal.
    We have not tuned much for target encoders - welcome to do it - improve the score. 
    
#### Other tutorials

Tutorial_1_Basics for simple usage examples https://github.com/AILab-MLTools/Py-Boost/blob/master/tutorials/Tutorial_1_Basics.ipynb

Tutorial_2_Advanced_multioutput for advanced multioutput features https://github.com/sb-ai-lab/Py-Boost/blob/master/tutorials/Tutorial_2_Advanced_multioutput.ipynb

Tutorial_3_Custom_features for examples of customization https://github.com/sb-ai-lab/Py-Boost/blob/master/tutorials/Tutorial_3_Custom_features.ipynb

#### Citation (NeurIPS 2022)

https://openreview.net/forum?id=WSxarC8t-T

Iosipoi, Leonid, and Anton Vakhrushev. "SketchBoost: Fast Gradient Boosted Decision Tree for Multioutput Problems." Advances in Neural Information Processing Systems 35 (2022): 25422-25435.

## Preliminaries

**In [1]:**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import time
t0start = time.time() 

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

import pandas as pd
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

**Output:**

```text
/opt/conda/lib/python3.10/site-packages/scipy/__init__.py:146: UserWarning: A NumPy version >=1.16.5 and <1.23.0 is required for this version of SciPy (detected version 1.23.5
  warnings.warn(f"A NumPy version >={np_minversion} and <{np_maxversion}"
/kaggle/input/open-problems-single-cell-perturbations/multiome_train.parquet
/kaggle/input/open-problems-single-cell-perturbations/multiome_obs_meta.csv
/kaggle/input/open-problems-single-cell-perturbations/sample_submission.csv
/kaggle/input/open-problems-single-cell-perturbations/adata_train.parquet
/kaggle/input/open-problems-single-cell-perturbations/multiome_var_meta.csv
/kaggle/input/open-problems-single-cell-perturbations/adata_obs_meta.csv
/kaggle/input/open-problems-single-cell-perturbations/id_map.csv
/kaggle/input/open-problems-single-cell-perturbations/de_train.parquet
/kaggle/input/open-problems-single-cell-perturbations/adata_excluded_ids.csv
```

# PY-BOOST Install (GPU only)

**In [2]:**

```python
# that works for CPU also
!pip install py-boost
```

**Output:**

```text
Collecting py-boost
  Downloading py_boost-0.4.3-py3-none-any.whl (58 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 58.4/58.4 kB 4.7 MB/s eta 0:00:00
[?25hRequirement already satisfied: joblib in /opt/conda/lib/python3.10/site-packages (from py-boost) (1.3.2)
Requirement already satisfied: numba in /opt/conda/lib/python3.10/site-packages (from py-boost) (0.57.1)
Requirement already satisfied: numpy in /opt/conda/lib/python3.10/site-packages (from py-boost) (1.23.5)
Requirement already satisfied: pandas>=1 in /opt/conda/lib/python3.10/site-packages (from py-boost) (2.0.2)
Requirement already satisfied: scikit-learn>=1 in /opt/conda/lib/python3.10/site-packages (from py-boost) (1.2.2)
Requirement already satisfied: tqdm>=4.64.1 in /opt/conda/lib/python3.10/site-packages (from py-boost) (4.66.1)
Requirement already satisfied: treelite<4,>=3 in /opt/conda/lib/python3.10/site-packages (from py-boost) (3.2.0)
Requirement already satisfied: treelite_runtime<4,>=3 in /opt/conda/lib/python3.10/site-packages (from py-boost) (3.2.0)
Requirement already satisfied: python-dateutil>=2.8.2 in /opt/conda/lib/python3.10/site-packages (from pandas>=1->py-boost) (2.8.2)
Requirement already satisfied: pytz>=2020.1 in /opt/conda/lib/python3.10/site-packages (from pandas>=1->py-boost) (2023.3)
Requirement already satisfied: tzdata>=2022.1 in /opt/conda/lib/python3.10/site-packages (from pandas>=1->py-boost) (2023.3)
Requirement already satisfied: scipy>=1.3.2 in /opt/conda/lib/python3.10/site-packages (from scikit-learn>=1->py-boost) (1.11.2)
Requirement already satisfied: threadpoolctl>=2.0.0 in /opt/conda/lib/python3.10/site-packages (from scikit-learn>=1->py-boost) (3.1.0)
Requirement already satisfied: llvmlite<0.41,>=0.40.0dev0 in /opt/conda/lib/python3.10/site-packages (from numba->py-boost) (0.40.1)
Requirement already satisfied: six>=1.5 in /opt/conda/lib/python3.10/site-packages (from python-dateutil>=2.8.2->pandas>=1->py-boost) (1.16.0)
Installing collected packages: py-boost
Successfully installed py-boost-0.4.3
```

## Import will work only for GPU

**In [3]:**

```python
import os
# Optional: set the device to run
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

os.makedirs('../data', exist_ok=True)

import joblib
from sklearn.datasets import make_regression
import numpy as np

# simple case - just one class is used
from py_boost import GradientBoosting, TLPredictor, TLCompiledPredictor
from py_boost.cv import CrossValidation
```

## Check

**In [4]:**

```python
%%time
model = GradientBoosting('mse')
model
# model.fit(X,Y)
# model.fit(X, y[:, 0], eval_sets=[{'X': X_test, 'y': y_test[:, 0]},])
```

**Output:**

```text
CPU times: user 34 µs, sys: 4 µs, total: 38 µs
Wall time: 41.7 µs
<py_boost.gpu.boosting.GradientBoosting at 0x78d2bb15cb50>
```

# Load data

**In [5]:**

```python
%%time
fn = '/kaggle/input/open-problems-single-cell-perturbations/de_train.parquet'
df_de_train = pd.read_parquet(fn)# , index_col = 0)
print(df_de_train.shape)
display(df_de_train )

plt.figure(figsize = (20,4) )
v = df_de_train.iloc[:,5:].max(axis = 0 ).sort_values(ascending = False, key = abs )
plt.plot(v.values,'*-')
plt.title('Max-abs DE for genes',fontsize = 20 )
plt.grid()
plt.show()
display(v.head(15))

# %%time
fn = '/kaggle/input/open-problems-single-cell-perturbations/id_map.csv'
df_id_map = pd.read_csv(fn,index_col = 0)
print(df_id_map.shape)
display(df_id_map)
fn = '/kaggle/input/open-problems-single-cell-perturbations/sample_submission.csv'
df_sample_submit = pd.read_csv(fn, index_col = 0)
print(df_sample_submit.shape)
display( df_sample_submit )


#features_columns = ['cell_type','sm_name']
selected_features_columns = ['cell_type','sm_name']  # [ 'sm_name'] # What features to consider - others not used 
    # For OP2 task we have two features - cell-type and compound - both categorical
    # Some simple models (like Ridge) better work when one uses only one feature - 'sm_name' (="compound") - so you can try that option. 
    # But seems pyboost is powerful enough to proper work with the both features.
    # Table with results for Ridge can be found here: https://www.kaggle.com/code/alexandervc/op2-target-encoders?scriptVersionId=148576642&cellId=1
    # Or here: https://docs.google.com/spreadsheets/d/1APN63PMaWZygVjYimK9Ivt0RvifdAU5JRYkxiDn4szw/edit?usp=sharing (sheet "Encoders") and discussed here:
    
X_submit_categorical = df_id_map[selected_features_columns] # pd.DataFrame(df_id_map, columns= features_columns )
X_full_categorical = df_de_train[ selected_features_columns ]

Y_full = df_de_train.iloc[:,5:].values
print('X_submit_categorical.shape, X_full_categorical.shape ,  Y_full.shape', X_submit_categorical.shape, X_full_categorical.shape ,  Y_full.shape)
```

**Output:**

```text
(614, 18216)
              cell_type             sm_name sm_lincs_id  \
0              NK cells        Clotrimazole    LSM-5341   
1          T cells CD4+        Clotrimazole    LSM-5341   
2          T cells CD8+        Clotrimazole    LSM-5341   
3    T regulatory cells        Clotrimazole    LSM-5341   
4              NK cells  Mometasone Furoate    LSM-3349   
..                  ...                 ...         ...   
609  T regulatory cells        Atorvastatin    LSM-5771   
610            NK cells           Riociguat   LSM-45758   
611        T cells CD4+           Riociguat   LSM-45758   
612        T cells CD8+           Riociguat   LSM-45758   
613  T regulatory cells           Riociguat   LSM-45758   

                                                SMILES  control      A1BG  \
0               Clc1ccccc1C(c1ccccc1)(c1ccccc1)n1ccnc1    False  0.104720   
1               Clc1ccccc1C(c1ccccc1)(c1ccccc1)n1ccnc1    False  0.915953   
2               Clc1ccccc1C(c1ccccc1)(c1ccccc1)n1ccnc1    False -0.387721   
3               Clc1ccccc1C(c1ccccc1)(c1ccccc1)n1ccnc1    False  0.232893   
4    C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C...    False  4.290652   
..                                                 ...      ...       ...   
609  CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F...    False -0.014372   
610  COC(=O)N(C)c1c(N)nc(-c2nn(Cc3ccccc3F)c3ncccc23...    False -0.455549   
611  COC(=O)N(C)c1c(N)nc(-c2nn(Cc3ccccc3F)c3ncccc23...    False  0.338168   
612  COC(=O)N(C)c1c(N)nc(-c2nn(Cc3ccccc3F)c3ncccc23...    False  0.101138   
613  COC(=O)N(C)c1c(N)nc(-c2nn(Cc3ccccc3F)c3ncccc23...    False -0.757116   

     A1BG-AS1       A2M   A2M-AS1     A2MP1  ...      ZUP1      ZW10  \
0   -0.077524 -1.625596 -0.144545  0.143555  ... -0.227781 -0.010752   
1   -0.884380  0.371834 -0.081677 -0.498266  ... -0.494985 -0.303419   
2   -0.305378  0.567777  0.303895 -0.022653  ... -0.119422 -0.033608   
3    0.129029  0.336897  0.486946  0.767661  ...  0.451679  0.704643   
4   -0.063864 -0.017443 -0.541154  0.570982  ...  0.758474  0.510762   
..        ...       ...       ...       ...  ...       ...       ...   
609 -0.122464 -0.456366 -0.147894 -0.545382  ... -0.549987 -2.200925   
610  0.188181  0.595734 -0.100299  0.786192  ... -1.236905  0.003854   
611 -0.109079  0.270182 -0.436586 -0.069476  ...  0.077579 -1.101637   
612 -0.409724 -0.606292 -0.071300 -0.001789  ...  0.005951 -0.893093   
613  0.085910 -0.730025 -1.367801 -0.695944  ...  0.232343 -2.247816   

       ZWILCH     ZWINT      ZXDA      ZXDB      ZXDC    ZYG11B       ZYX  \
0   -0.023881  0.674536 -0.453068  0.005164 -0.094959  0.034127  0.221377   
1    0.304955 -0.333905 -0.315516 -0.369626 -0.095079  0.704780  1.096702   
2   -0.153123  0.183597 -0.555678 -1.494789 -0.213550  0.415768  0.078439   
3    0.015468 -0.103868  0.865027  0.189114  0.224700 -0.048233  0.216139   
4    0.607401 -0.123059  0.214366  0.487838 -0.819775  0.112365 -0.122193   
..        ...       ...       ...       ...       ...       ...       ...   
609  0.359806  1.073983  0.356939 -0.029603 -0.528817  0.105138  0.491015   
610 -0.197569 -0.175307  0.101391  1.028394  0.034144 -0.231642  1.023994   
611  0.457201  0.535184 -0.198404 -0.005004  0.552810 -0.209077  0.389751   
612 -1.003029 -0.080367 -0.076604  0.024849  0.012862 -0.029684  0.005506   
613 -0.346036 -0.919567 -1.131372 -0.120252 -0.064537 -0.603280 -0.098041   

        ZZEF1  
0    0.368755  
1   -0.869887  
2   -0.259365  
3   -0.085024  
4    0.676629  
..        ...  
609 -0.979951  
610 -0.064760  
611 -0.337082  
612 -1.733112  
613 -0.750681  

[614 rows x 18216 columns]
STMN1       179.324177
METRN       162.088860
FTL         159.274883
PPA1        152.001245
HSP90AA1    122.719132
RPS19       122.048431
TMEM256     121.634094
HSP90AB1    120.897862
H2AFJ       116.239047
TXNIP       114.745568
PGP         114.435977
DNAJB1      112.589257
BEX5        108.819130
MRPL18      108.393191
TUFM        106.542128
dtype: float64
(255, 2)
         cell_type                                            sm_name
id                                                                   
0          B cells  5-(9-Isopropyl-8-methyl-2-morpholino-9H-purin-...
1          B cells                                 ABT-199 (GDC-0199)
2          B cells                                             ABT737
3          B cells                            AMD-070 (hydrochloride)
4          B cells                                            AT 7867
..             ...                                                ...
250  Myeloid cells                                         Vandetanib
251  Myeloid cells                                         Vanoxerine
252  Myeloid cells                                         Vardenafil
253  Myeloid cells                                         Vorinostat
254  Myeloid cells                                           YK 4-279

[255 rows x 2 columns]
(255, 18211)
     A1BG  A1BG-AS1  A2M  A2M-AS1  A2MP1  A4GALT  AAAS  AACS  AAGAB  AAK1  \
id                                                                          
0     0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
1     0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
2     0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
3     0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
4     0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
..    ...       ...  ...      ...    ...     ...   ...   ...    ...   ...   
250   0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
251   0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
252   0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
253   0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   
254   0.0       0.0  0.0      0.0    0.0     0.0   0.0   0.0    0.0   0.0   

     ...  ZUP1  ZW10  ZWILCH  ZWINT  ZXDA  ZXDB  ZXDC  ZYG11B  ZYX  ZZEF1  
id   ...                                                                   
0    ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
1    ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
2    ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
3    ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
4    ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
..   ...   ...   ...     ...    ...   ...   ...   ...     ...  ...    ...  
250  ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
251  ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
252  ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
253  ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  
254  ...   0.0   0.0     0.0    0.0   0.0   0.0   0.0     0.0  0.0    0.0  

[255 rows x 18211 columns]
X_submit_categorical.shape, X_full_categorical.shape ,  Y_full.shape (255, 2) (614, 2) (614, 18211)
CPU times: user 6.24 s, sys: 755 ms, total: 6.99 s
Wall time: 6.57 s
```

# Custom CV-schemes

See the notebook: https://www.kaggle.com/code/alexandervc/op2-class-for-custom-cv-schemes#Ridge-CV-scoring.-Simple-example

More analysis of the CV schemes can be found in slides: https://docs.google.com/presentation/d/1wiz0Wmt4D54pqMMsIOyJHuQYMZ3hTBZQQnjbLzwoGYY/edit?usp=sharing and sheet: https://docs.google.com/spreadsheets/d/1APN63PMaWZygVjYimK9Ivt0RvifdAU5JRYkxiDn4szw/edit?usp=sharing


CV schemes (see discussion https://www.kaggle.com/competitions/open-problems-single-cell-perturbations/discussion/444494 ):

AmbrosM: https://www.kaggle.com/code/ambrosm/scp-quickstart

MT: https://www.kaggle.com/code/masato114/scp-quickstart-another-cv-strategy

Kishan's notebook: https://www.kaggle.com/code/liudacheldieva/neural-network-regression/notebook#Predicting-on-test-data

**In [6]:**

```python
# Prepare indexes for AmbrosM scheme:
# For AmbrosM scheme: 
folds_index_data_AmbrosM = [ ]
train_sm_names = ['Idelalisib', 'Crizotinib', 'Linagliptin', 'Palbociclib', 'Dabrafenib', 'Alvocidib', 'LDN 193189', 'R428', 'Porcn Inhibitor III', 
  'Belinostat', 'Foretinib', 'MLN 2238', 'Penfluridol', 'Dactolisib', 'O-Demethylated Adapalene', 'Oprozomib (ONX 0912)', 'CHIR-99021']
list_fold_ids =  ['NK cells', 'T cells CD4+', 'T cells CD8+', 'T regulatory cells'] 
for fold_id in list_fold_ids:
    mask_va = (df_de_train.cell_type == fold_id) & ~df_de_train.sm_name.isin(train_sm_names)
    mask_tr = ~mask_va # 485 or 487 training rows
    IX_train = np.where( mask_tr > 0 )[0]
    IX_test = np.where( mask_va > 0 )[0]
    #print(fold_id,  len(IX_test), type(IX_test), IX_test[:3], len(IX_train), type(IX_train), IX_train[:3]  )
    folds_index_data_AmbrosM.append( [IX_train, IX_test ])

# For MT CV scheme:
folds_index_data_MT = []
fold_to_compounds = {0: ['Alvocidib', 'Belinostat', 'Foretinib', 'LDN 193189',  'Linagliptin', 'O-Demethylated Adapalene'],
 1: ['Dabrafenib', 'Dactolisib', 'Idelalisib', 'MLN 2238', 'Palbociclib', 'Porcn Inhibitor III'],
 2: ['CHIR-99021', 'Crizotinib', 'Oprozomib (ONX 0912)', 'Penfluridol',  'R428']}
for fold_id in [0,1,2]:
    mask_va = df_de_train['cell_type'].isin(['Myeloid cells', 'B cells']) & df_de_train['sm_name'].isin(fold_to_compounds[fold_id])
    mask_tr = ~mask_va    
    IX_train = np.where( mask_tr > 0 )[0]
    IX_test = np.where( mask_va > 0 )[0]
    #print(fold_id,  len(IX_test), type(IX_test), IX_test[:3], len(IX_train), type(IX_train), IX_train[:3]  )
    folds_index_data_MT.append( [IX_train, IX_test ]) 
    
import random 
from sklearn.model_selection import KFold

class KFold_custom:
    '''
    Class with similar to sklearn "KFold" class, interface.
    Support of CV schemes proposed by AmbrosM, MT, Kishan and standard sklearn KFold
    Supports options to return IX_train,IX_valid,IX_test - triplet - if valid_size > 0
    Examples:
    kf = KFold_custom('AmbrosM'):     
    for i_fold,(IX_train,IX_test)   in enumerate( kf.split()) :
        pass
    kf = KFold_custom('AmbrosM', valid_size = 0.1 )     
    for i_fold,(IX_train ,IX_valid,IX_test)   in enumerate( kf.split()) :
        pass
        
    kf = KFold_custom(CV_scheme = 'Random') # wrapper for sklearn Kfolds with shuffle = True
    kf = KFold_custom(CV_scheme = CV_scheme, random_state = 42 ) # fixing random_state ensures reprodicibility of folds 
    '''
    def __init__(self, CV_scheme,  valid_size = 0, n_splits=5, random_state = 42, verbose = 0 ):
        self.CV_scheme = CV_scheme
        self.CV_scheme_inf =  CV_scheme
        self.valid_size = np.clip(valid_size,0,1)
        self.random_state = random_state

        self.folds_index_data = [ [np.arange(0), np.arange(0), np.arange(0)] ] # Example data
        self.n_splits = 1 # Example data
        if CV_scheme == 'Kishan1':
            # One fold scheme which contains train, valid, test parts 
            IX_train_Kishan1 = np.arange(429)
            IX_val_Kishan1 = np.arange(429,521)
            IX_test_Kishan1 = np.arange(521,614)
            self.n_splits = 1
            self.folds_index_data =  [   [IX_train_Kishan1, IX_val_Kishan1, IX_test_Kishan1]  ]
        elif CV_scheme == 'AmbrosM':
            self.n_splits = 4
            self.folds_index_data = folds_index_data_AmbrosM
        elif CV_scheme == 'MT':
            self.n_splits = 3
            self.folds_index_data = folds_index_data_MT
        elif 'Random'.lower() in CV_scheme.lower():
            self.n_splits = n_splits
            self.CV_scheme_inf = 'Random_'+str(n_splits) +'_'+str(random_state )
            kf = KFold(n_splits=n_splits, random_state = random_state, shuffle=True )#,
            self.folds_index_data = list( kf.split( np.arange(614) ) )
        elif 'Full'.lower() in CV_scheme.lower():
            # Just return the full set as both train and test - it useful to re-train the model on the entire data
            IX_train_full = np.arange(614)
            IX_test_full = np.arange(614)
            self.n_splits = 1
            self.folds_index_data = [   [IX_train_full, IX_test_full]  ]
        else:
            s = 'Uncrecognized CV_scheme ' + str(CV_scheme) 
            raise ValueError(s)

        self.verbose = verbose 
        if verbose >= 10:
            print(self.CV_scheme, self.n_splits, len(self.folds_index_data) )
            #print(self.folds_index_data)
            
    def split(self, X=None):
        '''
        X - NOT used, just for compatibility with sklearn 
        '''
        for item in self.folds_index_data:
            if self.CV_scheme in ['Kishan1']:
                if self.valid_size > 0:
                    yield item[0],item[1],item[2]
                else :
                    yield np.array( list(set(item[0])|set(item[1]))  ) , item[2] # Return train, test only 
            elif self.CV_scheme in ['AmbrosM','MT', 'Random', 'Full']:
                if self.valid_size == 0:
                    yield item[0],item[1]
                else:
                    # Split "full-train"->( real-train, valid ) 
                    index_for_real_train_part = int(  (1-self.valid_size) * len(item[0]) )
                    if self.random_state is None:
                        IX_train =  item[0][:index_for_real_train_part]
                        IX_valid =  item[0][index_for_real_train_part:]
                    elif self.random_state == -1:
                        p = np.random.permutation(len(item[0])) 
                        IX_train =  item[0][p][:index_for_real_train_part]
                        IX_valid =  item[0][p][index_for_real_train_part:]
                    else:
                        np.random.seed(self.random_state) # Set temporary random seed
                        p = np.random.permutation(len(item[0])) 
                        np.random.seed(random.randint(0,30000)) # Randomize seed again - use Python random, not numpy       
                        IX_train =  item[0][p][:index_for_real_train_part]
                        IX_valid =  item[0][p][index_for_real_train_part:]
                    yield IX_train, IX_valid, item[1]
                    
        
    def get_list_main_CV_schemes(self):
        return ['AmbrosM','MT','Kishan1','Random']
    def get_n_splits(self, X=np.array([])):
        return self.n_splits
        
    
print();print();    
print('--------------------------------Examples-----------------------------------------------')
print();print();    
        
CV_scheme = 'Kishan1'
print(CV_scheme,  )
kf = KFold_custom('Kishan1', valid_size = 0.18)     
#list( kf.split() )
print(" i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  " )
for i_fold,(IX_train ,IX_valid,IX_test)   in enumerate( kf.split(None)) :
    print(i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test) )
print()

for CV_scheme in ['AmbrosM','MT','Random']:
    valid_size = 0
    print(CV_scheme, 'valid_size', valid_size )
    kf = KFold_custom(CV_scheme, valid_size = valid_size)     
    #list( kf.split() )
    print(" i_fold, len(IX_train),len(IX_test), IX_train[:3], IX_test[:3],  type(IX_train),type(IX_test)  " )
    for i_fold,(IX_train,IX_test)   in enumerate( kf.split(None)) :
        print(i_fold, len(IX_train), len(IX_test), IX_train[:3], IX_test[:3],  type(IX_train), type(IX_test) )
    
    print()
    valid_size = 0.2 
    print(CV_scheme, 'valid_size', valid_size )
    kf = KFold_custom(CV_scheme, valid_size = valid_size )     
    #list( kf.split() )
    print(" i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  " )
    for i_fold,(IX_train ,IX_valid,IX_test)   in enumerate( kf.split(None)) :
        print(i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test) )
    print()
```

**Output:**

```text


--------------------------------Examples-----------------------------------------------


Kishan1
 i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  
0 429 92 93 [0 1 2] [429 430 431] [521 522 523] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>

AmbrosM valid_size 0
 i_fold, len(IX_train),len(IX_test), IX_train[:3], IX_test[:3],  type(IX_train),type(IX_test)  
0 485 129 [1 2 3] [ 0  4 14] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 485 129 [0 2 3] [ 1  5 15] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 487 127 [0 1 3] [ 2  6 16] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
3 485 129 [0 1 2] [ 3  7 17] <class 'numpy.ndarray'> <class 'numpy.ndarray'>

AmbrosM valid_size 0.2
 i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  
0 388 97 129 [530 601 227] [296 260 266] [ 0  4 14] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 388 97 129 [530 601 227] [296 259 266] [ 1  5 15] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 389 98 127 [ 90 304 549] [422 293 256] [ 2  6 16] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
3 388 97 129 [529 600 226] [295 259 265] [ 3  7 17] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>

MT valid_size 0
 i_fold, len(IX_train),len(IX_test), IX_train[:3], IX_test[:3],  type(IX_train),type(IX_test)  
0 602 12 [0 1 2] [ 72  73 141] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 602 12 [0 1 2] [ 8  9 94] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 604 10 [0 1 2] [ 30  31 168] <class 'numpy.ndarray'> <class 'numpy.ndarray'>

MT valid_size 0.2
 i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  
0 481 121 12 [112 429 579] [262 576 546] [ 72  73 141] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 481 121 12 [116 429 579] [264 576 546] [ 8  9 94] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 483 121 10 [112 458 578] [  4 260 579] [ 30  31 168] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>

Random valid_size 0
 i_fold, len(IX_train),len(IX_test), IX_train[:3], IX_test[:3],  type(IX_train),type(IX_test)  
0 491 123 [0 1 3] [ 2  6 10] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 491 123 [1 2 3] [0 7 9] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 491 123 [0 1 2] [3 5 8] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
3 491 123 [0 1 2] [12 28 35] <class 'numpy.ndarray'> <class 'numpy.ndarray'>
4 492 122 [0 2 3] [ 1  4 13] <class 'numpy.ndarray'> <class 'numpy.ndarray'>

Random valid_size 0.2
 i_fold, len(IX_train),len(IX_valid),len(IX_test), IX_train[:3],IX_valid[:3], IX_test[:3],  type(IX_train),type(IX_valid),type(IX_test)  
0 392 99 123 [561 108 538] [267 272 375] [ 2  6 10] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
1 392 99 123 [562 109 542] [253 258 364] [0 7 9] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
2 392 99 123 [568 104 548] [256 261 377] [3 5 8] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
3 392 99 123 [570  94 543] [256 262 364] [12 28 35] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
4 393 99 122 [101  72 340] [262 267 367] [ 1  4 13] <class 'numpy.ndarray'> <class 'numpy.ndarray'> <class 'numpy.ndarray'>
```

## Auxiliary function - save submit to csv

**In [7]:**

```python
def save_submit(Y_submit_pred, str_fn_info,  dict_params = {} ):
    '''
    Save submit to csv - optionally include into filename the params of the model.
    First column should be named "id" - do not forget.
    Data - 255x18211: samples x genes
    '''
    
    df_submit = pd.DataFrame(Y_submit_pred, columns = df_de_train.columns[5:])
    df_submit.index.name = 'id'
    print( df_submit.shape )
    display(df_submit.head(2))
    str_detailed_info = ''
    for k in dict_params:
        val = dict_params[k]
        str_detailed_info += '_'+str(k)+str(val).replace('.','')
    fn_save = 'submission_' + str_fn_info + str_detailed_info + '.csv' 
    print(fn_save)
    df_submit.to_csv(fn_save)
```

# Modeling

**In [8]:**

```python
%%time 
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
import category_encoders as ce


flag_save_each_model_submit = True

verbose = 1000

CV_scheme = 'AmbrosM' #  'Random'
print('CV_scheme:', CV_scheme); print(); valid_size = 0 
# kf = KFold_custom(CV_scheme, valid_size = valid_size)   


df_stat = pd.DataFrame(); # report with scores will be here 
i_total = 0
# Optional loops for params tuning - hand-made Grid-Search: 
for n_components in [50]: # [30,50,100]:
    reducer = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)

    # ------------------------------------------  Encoder   ------------------------------------------
    # One can tune params for encoders also. In current version we will NOT do it.
    #list_smoothing = [0,1,5,8,9,10,11,12,15, 20,50,100,200,500, 1000,10_000, np.inf] # For Target Encoder
    #for smoothing in list_smoothing:
        # enc = ce.TargetEncoder(smoothing = smoothing )
        # print('smoothing:', smoothing, )
    enc = ce.LeaveOneOutEncoder(  )
        
    for max_depth in [10]: #  
        for ntrees in [5000]: # 
            for subsample in [1]: # From 0 to 1
                for colsample in [0.5]: # From 0 to 1 
                    for lr in [0.01]:#  From 0 to 1 
                        i_total += 1

                        # Submission will be averaged submission from each fold
                        Y_submit_pred = np.zeros( (255,  Y_full.shape[1])   ); i_blend_for_submit = 0 

                        # Fold-wise metrics will be stored here:
                        list_mrrmse = [];list_r2 = []; list_mae = []  # Fold-wise metrics
                        
                        t0_single_model_all_folds = time.time() # Timer starts. All folds computation timing.

                        # Initialize CV-scheme generator:
                        kf = KFold_custom(CV_scheme, valid_size = valid_size)   
                        #  ------------------------------------------ Loop over folds  ------------------------------------------
                        for i_fold,(IX_train,IX_test)   in enumerate( kf.split()) :
                            
                            # ------------------- Get train, test. (Also technical: coversion to numpy if necessary) -------------------
                            if hasattr(X_full_categorical,'values'):
                                X_train_categorical,X_test_categorical = X_full_categorical.values[IX_train], X_full_categorical.values[IX_test]
                            else:
                                X_train_categorical,X_test_categorical = X_full_categorical[IX_train], X_full_categorical[IX_test]
                            if hasattr(X_submit_categorical,'values'):
                                X_submit_categorical_loc = X_submit_categorical.values
                            else:
                                X_submit_categorical_loc = X_submit_categorical


                            #  Dimensional reduction for targets  
                            Y_train_red = reducer.fit_transform(Y_full[IX_train] ) 


                            # ------------------------------------------ Initialize the model  ------------------------------------------
                            # Pay attention - it is important to make initialization of py-boost for each fold

                            # Use Ridge for simple/fast tests and debuging:
                            #model = Ridge(); str_model_id = 'Ridge'

                            str_model_id = 'Pyboost'; 
                            model = GradientBoosting('mse', ntrees=ntrees, lr=lr,  max_depth=max_depth  , subsample=subsample, colsample=colsample, min_data_in_leaf=1, min_gain_to_split=0, verbose=100  )           
                            if verbose >= 100:
                                print('i_total, n_components, ntrees, lr, max_depth, colsample, subsample', i_total, n_components,  ntrees, lr, max_depth, colsample, subsample  )
                            


                            ### -------------- Target Encoding -------------------------------------------------------------------
                            # Encoding is done by each of the reduced targets 
                            # One can add other features here
                            # category encoders package can accept only 1-dimensional "y", so we need a loop and  encode using Y[:,i] one by one for all "i" 
                            for i_target in range(Y_train_red.shape[1]):
                                if i_target == 0:
                                    X_train_encoded = enc.fit_transform(X_train_categorical, Y_train_red[:,i_target])
                                    X_test_encoded = enc.transform(X_test_categorical)
                                    X_submit_encoded = enc.transform(X_submit_categorical_loc)
                                else:
                                    X_encoded_tmp = enc.fit_transform(X_train_categorical, Y_train_red[:,i_target])
                                    X_train_encoded = np.concatenate( [X_train_encoded, X_encoded_tmp], axis = 1)
                                    X_encoded_tmp = enc.transform(X_test_categorical)
                                    X_test_encoded = np.concatenate( [X_test_encoded, X_encoded_tmp], axis = 1)
                                    X_encoded_tmp = enc.transform(X_submit_categorical_loc)
                                    X_submit_encoded = np.concatenate( [X_submit_encoded, X_encoded_tmp], axis = 1)

                            if verbose >= 10:
                                print('fold:', i_fold, 'X_train_encoded.shape,X_test_encoded.shape,  X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape', X_train_encoded.shape,X_test_encoded.shape, X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape)


                            ### ---------------------------------- Train the model -----------------------------------------------------------------------
                            model.fit(X_train_encoded, Y_train_red)
                            
                            ### ---------------------------------- Prediction for validation  -------------------------------------------------------------
                            Y_test_pred_red = model.predict( X_test_encoded )
                            ### ---------------------------------- Inverse dimensional reduction  ---------------------------------------------------------
                            Y_test_pred = reducer.inverse_transform( Y_test_pred_red )
                            
                            ### ---------------------------------- Prediction, Inverse-reducer  for Submit part---------------------------------------------
                            Y_submit_pred_from_one_fold =  reducer.inverse_transform( model.predict( X_submit_encoded ) )
                            ### ---------------------------------- Average submit part from all folds          ---------------------------------------------
                            Y_submit_pred =  (Y_submit_pred * i_blend_for_submit + Y_submit_pred_from_one_fold )/(i_blend_for_submit + 1)
                            i_blend_for_submit += 1

                            ### ----------------------------------      Scoring computation for local test     ---------------------------------------------
                            Y_test = Y_full[IX_test]
                            mrrmse = np.sqrt(np.square(Y_test - Y_test_pred).mean(axis=1)).mean();  r2 = r2_score( Y_test , Y_test_pred ); mae_1_fold = mean_absolute_error( Y_test , Y_test_pred  )
                            if verbose >= 10:
                                print(i_total, 'fold:', i_fold, 'mrrmse:', np.round(mrrmse,4), 'r2:', np.round(r2,4),  'mae:', np.round(mae_1_fold,4),  )
                            list_mrrmse.append(mrrmse); list_r2.append(r2); list_mae.append(mae_1_fold)

                            # ------------------------------------ END of fold-loop -----------------------------------------------------------------------
                            

                            
                        # ------------------------------------------------ Optional. Save Scores, other statistics ----------------------------------------    
                        # Statistics/reporting part    
                        # Save scores,params to the report datataframe    
                        if verbose >= 1:
                            print(i_total, 'Average mrrmse:', np.round(np.mean(list_mrrmse ),4 ),  'Average r2:', np.round(np.mean(list_r2 ),4 ),  'Average mae:', np.round(np.mean(list_r2 ),4 ))
                        IX = len(df_stat)+1
                        df_stat.loc[IX,'mrrmse'] =  np.mean(list_mrrmse )
                        df_stat.loc[IX,'r2'] =  np.mean(list_r2 ) 
                        df_stat.loc[IX,'mae'] =  np.mean(list_mae ) 
                        df_stat.loc[IX,'max_depth'] =  max_depth
                        df_stat.loc[IX,'ntrees'] = ntrees
                        df_stat.loc[IX,'colsample'] =  colsample
                        df_stat.loc[IX,'lr'] = lr
                        df_stat.loc[IX,'n_components'] = n_components
                        df_stat.loc[IX,'subsample'] =   subsample
                        for i_tmp in range(len(list_mrrmse)):
                            df_stat.loc[IX,'mrrmse '+CV_scheme + ' ' + str(i_tmp)] =  list_mrrmse[i_tmp]
                        for i_tmp in range(len(list_r2)):
                            df_stat.loc[IX,'r2 '+CV_scheme + ' ' + str(i_tmp)] =  list_r2[i_tmp]
                        for i_tmp in range(len(list_mae)):
                            df_stat.loc[IX,'mae '+CV_scheme + ' ' + str(i_tmp)] =  list_mae[i_tmp]
                        df_stat.loc[IX,'Time'] = np.round(time.time() - t0_single_model_all_folds,1)  
                        if verbose >= 1:
                            display(df_stat.tail(1))
                        if i_total % 20 == 0:
                            df_stat.sort_values(df_stat.columns[0] ).to_csv('df_stat.csv')
                                
                                
                        # ------------------------------------------------ Optional. Save Submission to CSV ----------------------------------------    
                        if flag_save_each_model_submit :
                            dict_params_loc = {'max_depth':max_depth, 'ntrees':ntrees, 'lr':lr, 'subsample':subsample, 'colsample':colsample, 
                                               'n_components':n_components  }
                            save_submit(Y_submit_pred, str_fn_info = str_model_id,  dict_params = dict_params_loc )
                                

display(df_stat.sort_values(df_stat.columns[0]  ) )
df_stat.sort_values(df_stat.columns[0] ).to_csv('df_stat.csv')
```

**Output:**

```text
CV_scheme: AmbrosM

i_total, n_components, ntrees, lr, max_depth, colsample, subsample 1 50 5000 0.01 10 0.5 1
fold: 0 X_train_encoded.shape,X_test_encoded.shape,  X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape (485, 100) (129, 100) (485, 2) (129, 2) (485, 50)
[09:47:14] Stdout logging level is INFO.
[09:47:14] GDBT train starts. Max iter 5000, early stopping rounds 100
[09:47:36] Iter 0; 
[09:47:48] Iter 100; 
[09:47:59] Iter 200; 
[09:48:09] Iter 300; 
[09:48:19] Iter 400; 
[09:48:28] Iter 500; 
[09:48:38] Iter 600; 
[09:48:48] Iter 700; 
[09:48:59] Iter 800; 
[09:49:09] Iter 900; 
[09:49:20] Iter 1000; 
[09:49:31] Iter 1100; 
[09:49:42] Iter 1200; 
[09:49:54] Iter 1300; 
[09:50:06] Iter 1400; 
[09:50:18] Iter 1500; 
[09:50:30] Iter 1600; 
[09:50:43] Iter 1700; 
[09:50:55] Iter 1800; 
[09:51:07] Iter 1900; 
[09:51:20] Iter 2000; 
[09:51:34] Iter 2100; 
[09:51:47] Iter 2200; 
[09:52:00] Iter 2300; 
[09:52:13] Iter 2400; 
[09:52:26] Iter 2500; 
[09:52:39] Iter 2600; 
[09:52:52] Iter 2700; 
[09:53:05] Iter 2800; 
[09:53:18] Iter 2900; 
[09:53:31] Iter 3000; 
[09:53:44] Iter 3100; 
[09:53:56] Iter 3200; 
[09:54:08] Iter 3300; 
[09:54:21] Iter 3400; 
[09:54:33] Iter 3500; 
[09:54:45] Iter 3600; 
[09:54:57] Iter 3700; 
[09:55:09] Iter 3800; 
[09:55:21] Iter 3900; 
[09:55:33] Iter 4000; 
[09:55:45] Iter 4100; 
[09:55:57] Iter 4200; 
[09:56:09] Iter 4300; 
[09:56:21] Iter 4400; 
[09:56:33] Iter 4500; 
[09:56:45] Iter 4600; 
[09:56:57] Iter 4700; 
[09:57:09] Iter 4800; 
[09:57:21] Iter 4900; 
[09:57:33] Iter 4999; 
1 fold: 0 mrrmse: 1.0364 r2: 0.1059 mae: 0.7023
i_total, n_components, ntrees, lr, max_depth, colsample, subsample 1 50 5000 0.01 10 0.5 1
fold: 1 X_train_encoded.shape,X_test_encoded.shape,  X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape (485, 100) (129, 100) (485, 2) (129, 2) (485, 50)
[09:57:40] Stdout logging level is INFO.
[09:57:40] GDBT train starts. Max iter 5000, early stopping rounds 100
[09:57:40] Iter 0; 
[09:57:51] Iter 100; 
[09:58:01] Iter 200; 
[09:58:11] Iter 300; 
[09:58:21] Iter 400; 
[09:58:31] Iter 500; 
[09:58:40] Iter 600; 
[09:58:50] Iter 700; 
[09:59:00] Iter 800; 
[09:59:10] Iter 900; 
[09:59:21] Iter 1000; 
[09:59:31] Iter 1100; 
[09:59:42] Iter 1200; 
[09:59:53] Iter 1300; 
[10:00:04] Iter 1400; 
[10:00:15] Iter 1500; 
[10:00:26] Iter 1600; 
[10:00:36] Iter 1700; 
[10:00:47] Iter 1800; 
[10:00:59] Iter 1900; 
[10:01:11] Iter 2000; 
[10:01:24] Iter 2100; 
[10:01:37] Iter 2200; 
[10:01:51] Iter 2300; 
[10:02:04] Iter 2400; 
[10:02:17] Iter 2500; 
[10:02:30] Iter 2600; 
[10:02:43] Iter 2700; 
[10:02:55] Iter 2800; 
[10:03:07] Iter 2900; 
[10:03:19] Iter 3000; 
[10:03:31] Iter 3100; 
[10:03:44] Iter 3200; 
[10:03:55] Iter 3300; 
[10:04:07] Iter 3400; 
[10:04:18] Iter 3500; 
[10:04:30] Iter 3600; 
[10:04:42] Iter 3700; 
[10:04:53] Iter 3800; 
[10:05:05] Iter 3900; 
[10:05:17] Iter 4000; 
[10:05:29] Iter 4100; 
[10:05:40] Iter 4200; 
[10:05:52] Iter 4300; 
[10:06:04] Iter 4400; 
[10:06:16] Iter 4500; 
[10:06:28] Iter 4600; 
[10:06:40] Iter 4700; 
[10:06:52] Iter 4800; 
[10:07:03] Iter 4900; 
[10:07:15] Iter 4999; 
1 fold: 1 mrrmse: 0.9487 r2: 0.0205 mae: 0.6007
i_total, n_components, ntrees, lr, max_depth, colsample, subsample 1 50 5000 0.01 10 0.5 1
fold: 2 X_train_encoded.shape,X_test_encoded.shape,  X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape (487, 100) (127, 100) (487, 2) (127, 2) (487, 50)
[10:07:21] Stdout logging level is INFO.
[10:07:21] GDBT train starts. Max iter 5000, early stopping rounds 100
[10:07:21] Iter 0; 
[10:07:33] Iter 100; 
[10:07:44] Iter 200; 
[10:07:54] Iter 300; 
[10:08:04] Iter 400; 
[10:08:14] Iter 500; 
[10:08:24] Iter 600; 
[10:08:34] Iter 700; 
[10:08:44] Iter 800; 
[10:08:54] Iter 900; 
[10:09:05] Iter 1000; 
[10:09:16] Iter 1100; 
[10:09:27] Iter 1200; 
[10:09:38] Iter 1300; 
[10:09:49] Iter 1400; 
[10:10:00] Iter 1500; 
[10:10:12] Iter 1600; 
[10:10:23] Iter 1700; 
[10:10:34] Iter 1800; 
[10:10:46] Iter 1900; 
[10:10:57] Iter 2000; 
[10:11:09] Iter 2100; 
[10:11:21] Iter 2200; 
[10:11:32] Iter 2300; 
[10:11:45] Iter 2400; 
[10:11:57] Iter 2500; 
[10:12:09] Iter 2600; 
[10:12:23] Iter 2700; 
[10:12:36] Iter 2800; 
[10:12:49] Iter 2900; 
[10:13:01] Iter 3000; 
[10:13:14] Iter 3100; 
[10:13:26] Iter 3200; 
[10:13:38] Iter 3300; 
[10:13:51] Iter 3400; 
[10:14:03] Iter 3500; 
[10:14:15] Iter 3600; 
[10:14:27] Iter 3700; 
[10:14:39] Iter 3800; 
[10:14:51] Iter 3900; 
[10:15:03] Iter 4000; 
[10:15:14] Iter 4100; 
[10:15:26] Iter 4200; 
[10:15:38] Iter 4300; 
[10:15:50] Iter 4400; 
[10:16:01] Iter 4500; 
[10:16:14] Iter 4600; 
[10:16:25] Iter 4700; 
[10:16:37] Iter 4800; 
[10:16:49] Iter 4900; 
[10:17:00] Iter 4999; 
1 fold: 2 mrrmse: 0.8127 r2: -0.1481 mae: 0.5876
i_total, n_components, ntrees, lr, max_depth, colsample, subsample 1 50 5000 0.01 10 0.5 1
fold: 3 X_train_encoded.shape,X_test_encoded.shape,  X_train_categorical.shape, X_test_categorical.shape, Y_train_red.shape (485, 100) (129, 100) (485, 2) (129, 2) (485, 50)
[10:17:07] Stdout logging level is INFO.
[10:17:07] GDBT train starts. Max iter 5000, early stopping rounds 100
[10:17:07] Iter 0; 
[10:17:18] Iter 100; 
[10:17:29] Iter 200; 
[10:17:39] Iter 300; 
[10:17:49] Iter 400; 
[10:17:59] Iter 500; 
[10:18:09] Iter 600; 
[10:18:19] Iter 700; 
[10:18:29] Iter 800; 
[10:18:39] Iter 900; 
[10:18:50] Iter 1000; 
[10:19:00] Iter 1100; 
[10:19:11] Iter 1200; 
[10:19:23] Iter 1300; 
[10:19:34] Iter 1400; 
[10:19:46] Iter 1500; 
[10:19:58] Iter 1600; 
[10:20:09] Iter 1700; 
[10:20:21] Iter 1800; 
[10:20:33] Iter 1900; 
[10:20:45] Iter 2000; 
[10:20:57] Iter 2100; 
[10:21:09] Iter 2200; 
[10:21:21] Iter 2300; 
[10:21:34] Iter 2400; 
[10:21:47] Iter 2500; 
[10:22:01] Iter 2600; 
[10:22:14] Iter 2700; 
[10:22:26] Iter 2800; 
[10:22:39] Iter 2900; 
[10:22:52] Iter 3000; 
[10:23:04] Iter 3100; 
[10:23:16] Iter 3200; 
[10:23:28] Iter 3300; 
[10:23:40] Iter 3400; 
[10:23:53] Iter 3500; 
[10:24:05] Iter 3600; 
[10:24:17] Iter 3700; 
[10:24:29] Iter 3800; 
[10:24:41] Iter 3900; 
[10:24:52] Iter 4000; 
[10:25:04] Iter 4100; 
[10:25:16] Iter 4200; 
[10:25:28] Iter 4300; 
[10:25:40] Iter 4400; 
[10:25:52] Iter 4500; 
[10:26:04] Iter 4600; 
[10:26:16] Iter 4700; 
[10:26:28] Iter 4800; 
[10:26:40] Iter 4900; 
[10:26:52] Iter 4999; 
1 fold: 3 mrrmse: 0.9343 r2: 0.062 mae: 0.7135
1 Average mrrmse: 0.933 Average r2: 0.0101 Average mae: 0.0101
     mrrmse        r2       mae  max_depth  ntrees  colsample    lr  \
1  0.933018  0.010053  0.651047       10.0  5000.0        0.5  0.01   

   n_components  subsample  mrrmse AmbrosM 0  ...  mrrmse AmbrosM 3  \
1          50.0        1.0          1.036394  ...           0.93433   

   r2 AmbrosM 0  r2 AmbrosM 1  r2 AmbrosM 2  r2 AmbrosM 3  mae AmbrosM 0  \
1      0.105886      0.020475     -0.148147         0.062       0.702348   

   mae AmbrosM 1  mae AmbrosM 2  mae AmbrosM 3    Time  
1       0.600696       0.587621       0.713524  2395.6  

[1 rows x 22 columns]
(255, 18211)
        A1BG  A1BG-AS1       A2M   A2M-AS1     A2MP1    A4GALT      AAAS  \
id                                                                         
0   0.223362  0.143325  0.367549  0.619788  0.977016  0.562525 -0.071731   
1   0.024093  0.035676  0.126698  0.132539  0.403665  0.266014 -0.029594   

        AACS     AAGAB      AAK1  ...      ZUP1      ZW10    ZWILCH     ZWINT  \
id                                ...                                           
0   0.146565 -0.051856  0.490978  ... -0.631901 -0.075197  0.073097 -0.040035   
1   0.013506  0.105060  0.065361  ... -0.201797  0.008368 -0.057071  0.058676   

        ZXDA      ZXDB      ZXDC    ZYG11B       ZYX     ZZEF1  
id                                                              
0   0.249346  0.173671  0.372471  0.334673 -0.391598  0.216904  
1   0.089280  0.063981  0.137759  0.055658 -0.121932 -0.020286  

[2 rows x 18211 columns]
submission_Pyboost_max_depth10_ntrees5000_lr001_subsample1_colsample05_n_components50.csv
     mrrmse        r2       mae  max_depth  ntrees  colsample    lr  \
1  0.933018  0.010053  0.651047       10.0  5000.0        0.5  0.01   

   n_components  subsample  mrrmse AmbrosM 0  ...  mrrmse AmbrosM 3  \
1          50.0        1.0          1.036394  ...           0.93433   

   r2 AmbrosM 0  r2 AmbrosM 1  r2 AmbrosM 2  r2 AmbrosM 3  mae AmbrosM 0  \
1      0.105886      0.020475     -0.148147         0.062       0.702348   

   mae AmbrosM 1  mae AmbrosM 2  mae AmbrosM 3    Time  
1       0.600696       0.587621       0.713524  2395.6  

[1 rows x 22 columns]
CPU times: user 40min 10s, sys: 14.4 s, total: 40min 25s
Wall time: 40min 7s
```

# Show CV scores, etc

**In [9]:**

```python
display(df_stat.sort_values(df_stat.columns[0]  ) )
```

**Output:**

```text
     mrrmse        r2       mae  max_depth  ntrees  colsample    lr  \
1  0.933018  0.010053  0.651047       10.0  5000.0        0.5  0.01   

   n_components  subsample  mrrmse AmbrosM 0  ...  mrrmse AmbrosM 3  \
1          50.0        1.0          1.036394  ...           0.93433   

   r2 AmbrosM 0  r2 AmbrosM 1  r2 AmbrosM 2  r2 AmbrosM 3  mae AmbrosM 0  \
1      0.105886      0.020475     -0.148147         0.062       0.702348   

   mae AmbrosM 1  mae AmbrosM 2  mae AmbrosM 3    Time  
1       0.600696       0.587621       0.713524  2395.6  

[1 rows x 22 columns]
```

# Outcomes of early versions

### Conclusions:

    We considered one-hot, ordinal, target-encoding. In our framework TE is quite better, a bit surpsingly ordinal encoding is better than one-hot.
    (Related facts discussed in literature: https://towardsdatascience.com/one-hot-encoding-is-making-your-tree-based-ensembles-worse-heres-why-d64b282b5769 )
    For one-hot - one needs very deep trees, which will finally to enourmous execution time and RAM crashes.

    Early versions contain tuning for ordinal and one-hot encoding for the Random CV-scheme with 5 folds.
    
    Versions 12,14 - tuning for Target Encoding - LeaveOneOutEncoder with Random and AmbrosM schemes respectively. Both schemes lead to similar params.
    One can check other TargetEnciders and tune params for them,  it is not have been done yet for pyboost for that task.
    We only choose Leaveoneout because it showed better results for Ridge and SVR, but it can different for the pyboost.
    
    

Ridge (Random 5 folds:)

    fold: 0 mrrmse: 1.0286 r2: -0.0645
    fold: 1 mrrmse: 1.5037 r2: 0.044
    fold: 2 mrrmse: 1.1317 r2: -0.431
    fold: 3 mrrmse: 1.501 r2: -0.0362
    fold: 4 mrrmse: 1.0357 r2: 0.0714

    Average mrrmse: 1.2401
    Average r2: -0.0833
    CPU times: user 16.8 s, sys: 11.4 s, total: 28.2 s
    Wall time: 7.32 s


    AmrbosM CV LOO-enc Version 14
               mrrmse	r2	max_depth	ntrees	colsample	lr	n_components	mrrmse AmbrosM	r2 AmbrosM
    35	0.934482	0.041665	10.0	1000.0	0.2	0.01	50.0	0.939138	0.073975
    36	0.934675	0.013133	10.0	1000.0	0.5	0.01	50.0	0.933020	0.067515
    53	0.935853	0.024890	10.0	1000.0	0.2	0.01	100.0	0.937071	0.072993
    16	0.936676	-0.014845	10.0	1000.0	0.5	0.01	30.0	0.935848	0.081557
    18	0.937177	-0.012405	10.0	1000.0	0.5	0.01	30.0	0.929801	0.072386
    15	0.938012	0.022985	10.0	1000.0	0.2	0.01	30.0	0.918119	0.128154
    
    RandomCV version 12 
                  mrrmse	r2	max_depth	ntrees	colsample	lr	n_components
    35	1.163426	0.100887	10.0	1000.0	0.2	0.01	50.0
    23	1.164302	0.103402	5.0	1000.0	0.2	0.01	50.0
    29	1.164691	0.101295	8.0	1000.0	0.2	0.01	50.0
    17	1.164854	0.084335	10.0	1000.0	0.2	0.01	30.0
    11	1.167825	0.076399	8.0	1000.0	0.2	0.01	30.0
    33	1.168018	0.086795	10.0	1000.0	0.2	0.01	50.0
    47	1.168054	0.087553	8.0	1000.0	0.2	0.01	100.0


    Version 8: 
    selected_features_columns = ['cell_type','sm_name']
    mrrmse	r2	max_depth	ntrees	colsample	lr
    19	1.179872	0.051471	10.0	1000.0	0.5	0.0100
    46	1.181120	0.052247	15.0	1000.0	0.5	0.0100
    22	1.185480	0.040529	10.0	1000.0	0.9	0.0100
    49	1.188173	0.036996	15.0	1000.0	0.9	0.0100
    52	1.188414	0.040948	15.0	1000.0	1.0	0.0100


    
    Version 9:
    LOO-enc tsvd30 ONLY DRUG 
        mrrmse	r2	max_depth	ntrees	colsample	lr
    20	1.216731	0.064573	10.0	1000.0	0.5	0.0010
    10	1.218191	0.055137	10.0	100.0	0.5	0.0100
    13	1.218365	0.062862	10.0	100.0	0.9	0.0100
    16	1.219039	0.066023	10.0	100.0	1.0	0.0100
    26	1.219111	0.066407	10.0	1000.0	1.0	0.0010
    23	1.219372	0.065715	10.0	1000.0	0.9	0.0010
    47	1.220931	0.066633	15.0	1000.0	0.5	0.0010
    53	1.222609	0.067975	15.0	1000.0	1.0	0.0010
    37	1.223011	0.056021	15.0	100.0	0.5	0.0100
    50	1.223013	0.067273	15.0	1000.0	0.9	0.0010

    
    LeaveOneOut both CT and Drug
    Average mrrmse: 1.2232 Average r2: 0.0671

    
    LeaveOneOut drug only
    Average mrrmse: 1.2201 Average r2: 0.0654

    

    Ordinal - drug only
    
        mrrmse	r2	max_depth	ntrees	colsample	lr
    23	1.227360	0.019551	10.0	1000.0	0.9	0.0010
    20	1.227360	0.019549	10.0	1000.0	0.5	0.0010
    26	1.227597	0.018875	10.0	1000.0	1.0	0.0010
    10	1.227980	0.018493	10.0	100.0	0.5	0.0100
    13	1.227980	0.018493	10.0	100.0	0.9	0.0100
    16	1.228215	0.016203	10.0	100.0	1.0	0.0100
    47	1.229801	0.017722	15.0	1000.0	0.5	0.0010
    50	1.229801	0.017722	15.0	1000.0	0.9	0.0010
    53	1.230086	0.016992	15.0	1000.0	1.0	0.0010
    37	1.230370	0.016650	15.0	100.0	0.5	0.0100
    40	1.230370	0.016650	15.0	100.0	0.9	0.0100
    43	1.230730	0.014203	15.0	100.0	1.0	0.0100
    7	1.253304	0.038348	10.0	50.0	1.0	0.0100
    1	1.253764	0.039490	10.0	50.0	0.5	0.0100
    4	1.253764	0.039490	10.0	50.0	0.9	0.0100


    Ordinal - both - CT and Drug
    
        mrrmse	r2	max_depth	ntrees	colsample	lr
    10	1.237836	0.051941	10.0	100.0	0.5	0.0100
    13	1.237836	0.051941	10.0	100.0	0.9	0.0100
    37	1.238562	0.051370	15.0	100.0	0.5	0.0100
    40	1.238562	0.051370	15.0	100.0	0.9	0.0100
    23	1.239908	0.054912	10.0	1000.0	0.9	0.0010
    20	1.239909	0.054912	10.0	1000.0	0.5	0.0010
    50	1.240593	0.054277	15.0	1000.0	0.9	0.0010
    47	1.240594	0.054278	15.0	1000.0	0.5	0.0010
    4	1.268880	0.036781	10.0	50.0	0.9	0.0100
    1	1.268880	0.036781	10.0	50.0	0.5	0.0100
    28	1.269403	0.036496	15.0	50.0	0.5	0.0100
    31	1.269408	0.036493	15.0	50.0	0.9	0.0100
    19	1.305464	-0.180885	10.0	1000.0	0.5	0.0100
    22	1.305504	-0.180885	10.0	1000.0	0.9	0.0100
    49	1.316761	-0.190236	15.0	1000.0	0.9	0.0100
    46	1.316767	-0.190240	15.0	1000.0	0.5	0.0100
    14	1.319407	-0.008435	10.0	100.0	0.9	0.0010
    11	1.319407	-0.008435	10.0	100.0	0.5	0.0010
    38	1.319549	-0.008504	15.0	100.0	0.5	0.0010
    41	1.319549	-0.008504	15.0	100.0	0.9	0.0010
    24	1.319919	-0.008704	10.0	1000.0	0.9	0.0001
    21	1.319919	-0.008704	10.0	1000.0	0.5	0.0001
    48	1.320064	-0.008783	15.0	1000.0	0.5	0.0001
    51	1.320064	-0.008783	15.0	1000.0	0.9	0.0001
    27	1.327581	-0.011636	10.0	1000.0	1.0	0.0001
    5	1.327597	-0.016774	10.0	50.0	0.9	0.0010
    2	1.327597	-0.016774	10.0	50.0	0.5	0.0010
    32	1.327681	-0.016806	15.0	50.0	0.9	0.0010
    29	1.327682	-0.016807	15.0	50.0	0.5	0.0010
    17	1.327981	-0.012478	10.0	100.0	1.0	0.0010
    54	1.328842	-0.012124	15.0	1000.0	1.0	0.0001
    7	1.328938	-0.010233	10.0	50.0	1.0	0.0100
    44	1.329341	-0.013038	15.0	100.0	1.0	0.0010
    8	1.331488	-0.018432	10.0	50.0	1.0	0.0010
    35	1.332187	-0.018708	15.0	50.0	1.0	0.0010
    34	1.333957	-0.012900	15.0	50.0	1.0	0.0100
    12	1.334731	-0.024247	10.0	100.0	0.5	0.0001
    15	1.334731	-0.024247	10.0	100.0	0.9	0.0001
    42	1.334747	-0.024254	15.0	100.0	0.9	0.0001
    39	1.334747	-0.024254	15.0	100.0	0.5	0.0001
    18	1.335379	-0.024462	10.0	100.0	1.0	0.0001
    45	1.335511	-0.024514	15.0	100.0	1.0	0.0001
    3	1.335623	-0.025185	10.0	50.0	0.5	0.0001
    6	1.335623	-0.025185	10.0	50.0	0.9	0.0001
    30	1.335632	-0.025188	15.0	50.0	0.5	0.0001
    33	1.335632	-0.025188	15.0	50.0	0.9	0.0001
    9	1.335951	-0.025298	10.0	50.0	1.0	0.0001
    36	1.336016	-0.025323	15.0	50.0	1.0	0.0001
    26	1.354519	-0.060866	10.0	1000.0	1.0	0.0010
    16	1.356253	-0.064348	10.0	100.0	1.0	0.0100
    53	1.363119	-0.066754	15.0	1000.0	1.0	0.0010
    43	1.365004	-0.071763	15.0	100.0	1.0	0.0100
    25	1.537157	-0.589301	10.0	1000.0	1.0	0.0100
    52	1.577464	-0.666247	15.0	1000.0	1.0	0.0100



        mrrmse
    smoothing	
    100.0	1.228143
    50.0	1.228178
    200.0	1.228248
    10000.0	1.228273
    inf	1.228283
    500.0	1.228316
    1000.0	1.228317
    15.0	1.228518
    20.0	1.228572
    12.0	1.228924
    11.0	1.229052
    10.0	1.229240
    5.0	1.229384
    9.0	1.229439
    8.0	1.229675
    1.0	1.231323
    0.0	1.336181


    
    max_depth 25 Average mrrmseL 1.2383 Average r2: 0.0268 - 5hours(!)
    max_depth 24 Average mrrmse: 1.2387 Average r2: 0.0268
    max_depth 22 Average mrrmse: 1.2394 Average r2: 0.0266
    max_depth 21 Average mrrmse: 1.2398 Average r2: 0.0264
    max_depth 20 Average mrrmse: 1.2403 Average r2: 0.0263
    mrrmse	r2	max_depth
    10	1.240853	0.026067	19.0
    9	1.241418	0.025876	18.0
    8	1.242047	0.025684	17.0
    7	1.242776	0.025446	16.0
    6	1.243554	0.025254	15.0
    5	1.244384	0.024969	14.0
    4	1.245430	0.024568	13.0
    3	1.246498	0.024308	12.0
    2	1.247458	0.024128	11.0
    1	1.248641	0.023593	10.0

    
    mrrmse	r2	max_depth
    9	1.249972	0.023016	9.0
    8	1.251896	0.021569	8.0
    7	1.255513	0.017397	7.0
    6	1.260368	0.011708	6.0
    5	1.266247	0.006205	5.0
    4	1.273336	0.000881	4.0
    3	1.281519	-0.002841	3.0
    2	1.293277	-0.006253	2.0
    1	1.312721	-0.011352	1.0

        # ---------------
        # 10 maxdepth
        #    

        # n_trees: 5000 , lr = 0002
        # mrrmse	r2	max_depth	ntrees
        # 1	1.241797	0.011268	10.0	100.0
        # Wall time: 25min 44s

        # ntrees1000, lr 0.001
        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.241702	0.010889	10.0	100.0

        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.242173	0.008403	10.0	100.0

        # 10 maxdepth

        # ---------------

        # ntrees = 1000, le = 0.001, colsample = 1  
        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.236224	0.012712	15.0	100.0
        # Same but colsample = 0.8 - quite worse 
        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.242032	0.025552	15.0	100.0
        # That is with standard ntrees, lr: 
        # 1.243554    0.025254    15.0
        # 100 tres with low LR   
        #1	1.314346	-0.003038	15.0	100.0    

        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.241702	0.010889	10.0	100.0    


        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.242173	0.008403	10.0	100.0

        # 1000 lr=1e-4
        # mrrmse	r2	max_depth	ntrees
        # 1	1.314263	-0.002907	15.0	100.0



        # 	mrrmse	r2	max_depth	ntrees
        # 1	1.24221	0.008955	10.0	100.0    

        # mrrmse	r2	max_depth	ntrees
        # 1	1.248641	0.023593	10.0	50.0
        # 2	1.248641	0.023593	10.0	200.0
        # 3	1.248641	0.023593	10.0	400.0


        # mrrmse	r2	max_depth	ntrees
        # 1	1.248641	0.023593	10.0	100.0

# Final timing

**In [10]:**

```python
print('%.1f seconds passed total '%(time.time()-t0start) )
print('%.1f minutes passed total '%( (time.time()-t0start)/60)  )
print('%.2f hours passed total '%( (time.time()-t0start)/3600)  )
```

**Output:**

```text
2455.3 seconds passed total 
40.9 minutes passed total 
0.68 hours passed total
```

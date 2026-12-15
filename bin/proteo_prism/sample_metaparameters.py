
#'discrete_choice': use choice method to sample from the list
#   these don't have the "expanded range" effect applied in the second round of optimization
#'int': use randint method to sample from the range
#   "expanded range" effect is applied here, but rounded later
#'float': use uniform method to sample from the range
#   "expanded range" effect is applied here (rounded to have at most 3 decimal places)

base_hyperparameter_space = {
    "ranges": {
        "max_depth": [4, 9],
        "min_data_in_leaf": [1, 50],
        "min_gain_to_split": [0.1, 4.0],
        "max_bin": [64, 96, 128, 192, 255, 255],
        # Regularização e Otimização
        "lr_exponent": [1,4],
        "lr_base": [1, 9], #lr = lr_base * (10 ** (-lr_exponent))
        "lambda_l2": [0.5, 1, 3, 6, 12, 24, 48, 72, 96, 128, 152],
        #"use_hess": [True],
        "gd_steps": [1, 2],
        # Amostragem (Controle de Overfitting)
        "colsample": [0.025, 0.8],
        "subsample": [0.2, 0.95],
        # Controle de Treinamento
        "ntrees": [4000, 32000],
        "es": [80, 300],
        "Random Falses Min Perc": [0.15, 0.29]
    },
    "types": {
        "max_depth": "int",
        "min_data_in_leaf": "int",
        "min_gain_to_split": "float",
        "max_bin": "discrete_choice",
        "lr_exponent": "int",
        "lr_base": "int",
        "lambda_l2": "discrete_choice",
        "gd_steps": "discrete_choice",
        "colsample": "float",
        "subsample": "float",
        "ntrees": "int",
        "es": "int",  
        "Random Falses Min Perc": "float"  
    }
}
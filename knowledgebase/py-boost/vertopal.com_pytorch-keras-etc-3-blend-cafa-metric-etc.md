# Still under construction 

# What is about ?

Learn ML using CAFA5 as an example. Educational notebook 03. 

See the previous notebooks: https://www.kaggle.com/code/alexandervc/pytorch-01-basics for basics of pytorch - metrics, setting neural networks, training neural networks in the most simple setup.  See also https://www.kaggle.com/code/alexandervc/pytorch-2-cv-focal-sophia-etc for more advanced topics - optimizers, custom losses, etc .


Here we  learn how to do some additional things: explore models from differnt frameworks - Pytorch, Keras, Sklearn, blend them , ....


We also extend options realted to the CAFA5 challenge:

    + CAFA F1 metric computation (local)
    + concatenate several embeddings available: t5, esm2 with different sizes  
    + todo: more models
    + todo: preprocessings - add features obtained by pca, ica, umap, etc ... - on-fly
    

#### Educational task:

Change models to improve the score . 

#### Links and Acknowledgements:

Please upvote useful works: 

https://www.kaggle.com/code/andreylalaley/pytorch-cafa-5-prediction?scriptVersionId=138595845
LB 0.52875 Andrey Shevtsov pytorch model with skip connections and Sophia non-standard optimizer

https://www.kaggle.com/code/sergeifironov/validate-ridge  - Sergei Fironov - CAFA5 F1 (weighted) metric - ported to Kaggle environment

https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241 - Anton Vakhrushev - correcting error in the initial code of the metric computation

https://www.kaggle.com/code/simonveitner/simple-mlp - SIMON VEITNER -  Keras-"Simple MLP"

https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/406168 - Andrey Shevtsov - datasets with esm2 embeddings

https://www.kaggle.com/datasets/sergeifironov/t5embeds - Sergei Fironov - dataset with t5  embeddings

https://www.kaggle.com/code/szabo7zoltan/combineembeddings - Zoltan - demonstrated effeciency of combining embeddings, and several other ideas.
See detailed discussion here: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/431491

https://www.kaggle.com/datasets/henriupton/protbert-embeddings-for-cafa5   - HENRI UPTON -      ProtBERT Vector Embeddings for Protein Sequences

https://www.kaggle.com/code/geraseva/protbert-embedding - Liza Geraseva - protbert embeddings 

https://www.kaggle.com/datasets/viktorfairuschin/cafa-5-ems-2-embeddings-numpy - VIKTOR FAIRUSCHIN - esm2-size 1280  (Pay attention order of samples is different from the standard one - reoder before using). 

https://www.kaggle.com/datasets/daehunbae/cafa5-esm-2-3b-various-poolings - DAEHUN BAE - esm2-size2560 with 3 different poolings

https://www.kaggle.com/datasets/visualcomments/uniprot-description-only - Anton Kostin - embeddings based on text descriptions of proteins , using Sentence Bert  


todo: add more 




#### Main Versions and updates: 

    318 Added: ['esm2S2560cls', 'esm2S2560sum', 'esm2S2560mean', ] - esm2 with different poolings  https://www.kaggle.com/datasets/daehunbae/cafa5-esm-2-3b-various-poolings Pay attention 'esm2S2560mean' same (almost) as esm2S2560, 'esm2S2560sum' - different scale than mean 
    244 Added:  protbert-embedding - by Liza Geraseva https://www.kaggle.com/code/geraseva/protbert-embedding/data 
    239 Added: dict_labels_to_consider_by_subontology e.g. {'BPO':1100, 'MFO':450, 'CCO':300} - how many top targets to take from each subontology
    217 Option - compute cafa_f1 on downsamle  - mode_downsample_validation_for_cafa_f1 = e.g. 'top_300' # 'random_1000'
    201 namepostfix option - to add to str_model_id
    199 mode_downsample_train_default - option to downsample only train part - while OOF will be on full data, 
        supported:  '43k','random_subsample_percent_XXX'  
    177 Option to calculate stat for individual models: flag_compute_stat_for_each_model flag_compute_cafa_f1_for_each_model, 
        Plots for analysis of the individual models and blend 
    169 Protbert embeddings (thxs: Henry Upton ) added to options 
    167-168 special modeling code for Keras models - trying to understand memory leaking with Keras 
    150 LB 0.52414 - 12 times self-blend for Andrey's pytorch NN with Sophia optimizer , with 20 epochs(!) each. 
    77 "quick_mode" - downsampling for parameter tuning "very_quick_mode" - crude downsampling just for checks that code does not have bugs
    71-74 Added: option to have different features in each configuration 
    55 Added:  flag_save_numpy_Y_pred_..,flag_save_numpy_Y_submit - options to save predictions in numpy format for possible further blend outside the notebook  
    39 Added config: 'custom_model_fit_function_name': e.g.: 'model_fit_pytorch_Sophia_Andrey1' - option to customize model train 
    27 LB 0.52189 CV: 0.5482, 0.96668 5*KMLP t5+esm2s1260 8h50min
    26 - option to concatenate embeddings/other-features is added 
    25 - CV: 0.52366, 0.959 5*KMLP 'esm2S640' 7р52min
    18 - local CAFA-F1 calculation added
    3 option for oof computation and aucroc score for oof added 
    2 Simple version with many model training and blending submission predictions. No OOF-predictions, no local scoring . 

#### Others versions with some results and remarks: 
    
    231 LB 0.51641 6.5h Cpu trained on 43k, selfblend=10, model = kMLP 'Layers': [800,1500],'Dropouts': [0.2]
        Keras crashes by RAM, only 1 out many runs can produce results - run 5 may be 1 will be successful. Reasons still not clear. 
    215 LB 0.52931 1h GPU trained on 43k, selfblend=12, model = pMLP-Andrey(Sophia,ResCon), 20 epochs, no scoring saved.  
    209 Full-mode 43min (mainly F1-score - 32min, 8min - save submission ): 
        Ridge10 t5+esm2-1280	 0.929654	0.518779	0.573918	0.380896	0.601523	0.216	0.134	0.174	326.64
    208 Full-mode 43k 1h33min Ridge10		0.920402	0.503298	0.555992	0.359805	0.594098
    150 LB 0.52414 - 12 times self-blend for Andrey's pytorch NN with Sophia optimizer , with 20 epochs(!) each. 
    78-... Modeling in quick_mode: Self-blend gives uplift even upto 40 (or more) times  - not clear is not only due to down sampling or in general
    78-... Modeling in quick_mode: Epochs 20 is better than 10,30,40 for pMLP-Andrey . See version 150 for submit - LB 0.52414 
    78-... Modeling in quick_mode: Seems 1000,2000Dr0.2 is top for Keras 2-Layer MLP 
    Later change threshold to 0.1 
    Measurments: about 30 min for CAFA-F1 on each fold - so 2.5h for folds -- for threshold 0.01
    Seems results are quite stable - two runs with same params - does not change much the scores : 
    47 3*skMLP 6h24min F1w 0.52884 AUC 0.94253 F1 CCO  0.59000 F1 BPO 0.4 F1 MFO 0.596 thres  CCO 0.206 thres BPO 0.138 thres MFO 0.17
    46 3*skMLP 7h19min F1w 0.52864 AUC 0.94284 F1 CCO  0.58987 F1 BPO 0.4 F1 MFO 0.5957 thres CCO 0.212 thres BPO 0.142 thres MFO 0.172

# Key params 

Notebook allows to train several different models in the same framework and blend them.

list_main_config_model_feature_etc - list containing specification of each model -  key parameter for the notebook

**In [ ]:**

```python
mode_loc = 'quick_run' #  'full'#        'quick_run' #  'very_quick_run' #               'quick_run' #              

if mode_loc == 'very_quick_run': # CRUDE downsampling. For debug and testing 
    
    # Crude downsampling - just for speed run/check - about 2-3 minutes for run 
    n_samples_to_consider =  1000#    downsampling - might be useful for debug:  small number - fast run 
    #n_labels_to_consider = 10 # Up to 31466 but more than 3000-5000 may crash RAM 
    dict_labels_to_consider_by_subontology = { 'BPO':5, 'MFO':5, 'CCO':5} # how many targets to take from each subontology
    n_folds_to_process = 1 # we can only use 1 fold - for fast checks
    
elif mode_loc == 'quick_run': # Downsampling. You can tune params for the models using that mode. Later compute the best model in the "full" mode.
    
    n_samples_to_consider =   20_000 #  1000 #   50_000#   142246 #    downsampling - might be useful for debug:  small number - fast run 
    #n_labels_to_consider = 1000 # Up to 31466 but more than 3000-5000 may crash RAM 
    dict_labels_to_consider_by_subontology = {'BPO':1100, 'MFO':450, 'CCO':300} # how many targets to take from each subontology
    n_folds_to_process = 2 # can reduce number of folds to speed-up - set 1,2,3 .. , , here 100 folds does NOT mean 100 folds - it just will be effectively clipped down the same number as in loaded folds file

else: # Full mode for final computations
    n_samples_to_consider =   142246 #  1000 #   50_000#   142246 #    downsampling - might be useful for debug:  small number - fast run 
    #n_labels_to_consider = 2000 # Up to 31466 but more than 3000-5000 may crash RAM 
    dict_labels_to_consider_by_subontology = {'BPO':1100, 'MFO':450, 'CCO':300} # how many targets to take from each subontology
    n_folds_to_process = 5 # can reduce number of folds to speed-up - set 1,2,3 .. , , here 100 folds does NOT mean 100 folds - it just will be effectively clipped down the same number as in loaded folds file

    
#########################################  Feature sets , Training subset  ########################################################

list_features_id =  ['t5','esm2S1280','esm2S640','esm2S2560cls',  ] #  ['t5', 'esm2S1280' ] # ['t5' ] #  ['protbert']#  ]  ['esm2S2560cls', 'esm2S2560sum', 'esm2S2560mean', ] 
# Concatenate several embeddings (other features)
# !!! Pay attention proteins ids should be the same as in all the files !!!!!!!!!!!!!!!!!!

mode_downsample_train_default =  '43k'  #    None #    'random_subsample_percent_30' #  None # 
    
######################################### Set the models, their params, etc  ########################################################
######################################### Set the models, their params, etc  ########################################################
list_main_config_model_feature_etc = [] #     
# The most simple example: 
# cfg = {'model': {'id':'Ridge' }  }
# list_main_config_model_feature_etc.append( cfg )

# list_true_false = ( [False, False,False ], [True, False,False ], [False, True,False ], [True, True,False ],
#                    [False, False,True ], [True, False,True ], [False, True,True ], [True, True,True ] )
# # for dr in [None, 0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
# for BatchNormalizations in list_true_false:
# for dr1 in [ 0.3, 0.4  ]:
#     for dr2 in [ 0.3, 0.4  ]:
#         #Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
#         cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1','Layers':[2000,1500], 
#                          'LayerNorms':[],  
#                          'BatchNormalizations': BatchNormalizations,'Dropouts':[dr1,dr2 ] ,
#                         'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }    
#         list_main_config_model_feature_etc.append( cfg )
 
for list_features_id_loc in  [  ['t5','esm2S1280', 'esm2S2560',   ],
                              ['t5','esm2S1280', 'esm2S2560','esm2S640'   ],
                              ['t5','esm2S1280', 'esm2S2560', 'esm2S480'  ],
                              ['t5','esm2S1280', 'esm2S2560',  'esm2S320' ],
                             ]:  # 'esm2S640',, 'esm2S480' ,'esm2S640','esm2S480','esm2S320', 'protbert'
    if len(list_features_id_loc)==0 : continue 
    print(str(list_features_id_loc) )
#     ['t5', 'esm2S1280','esm2S320'  ], 
#                                 ['t5', 'esm2S1280','esm2S480'  ],
#                                 ['t5', 'esm2S1280','esm2S640'  ],
#                                 ):
    for dr in [  0.3 ]:
        # Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
        LayerNorms = [False, False,False ]
        #list_features_id_loc = list_features_id_loc # list_features_id # ['t5', 'esm2S1280','esm2S640'  ]
        cfg = {'model': {'n_selfblend': 1, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,2000], 
                         'BatchNormalizations': [True, True, True ],'Dropouts':[dr ] ,
                        'epochs': 20, 'batch_size': 128, 'LR':0.001, 'namepostfix': str( list_features_id_loc ) }, 
               'list_features_id':list_features_id_loc  } #  ,  'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1' }  }
        list_main_config_model_feature_etc.append( cfg )        
        
        
# for dr in [None,  0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
#     # Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
#     LayerNorms = [False, False,False ]
#     cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                      'BatchNormalizations': [True, False, False ],'Dropouts':[dr  ] ,
#                     'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
#     list_main_config_model_feature_etc.append( cfg )        
# for dr in [None,  0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
#     # Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
#     LayerNorms = [False, False,False ]
#     cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                      'BatchNormalizations': [True, True, True ],'Dropouts':[dr  ] ,
#                     'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
#     list_main_config_model_feature_etc.append( cfg )        
    
# cfg = {'model': {'id':'Ridge' } , 'list_features_id':['t5', 'esm2S1280','esm2S320', 'esm2S480','esm2S2560'  ]   }
# list_main_config_model_feature_etc.append( cfg )

# list_LayerNorms = ( [False, False,False ], [True, False,False ], [False, True,False ], [True, True,False ],
#                    [False, False,True ], [True, False,True ], [False, True,True ], [True, True,True ] )
# # for LayerNorms in list_LayerNorms:
# # for dr in [None,  0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
# #     # Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
# LayerNorms = [False, False,False ]
# cfg = {'model': {'n_selfblend':5, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                  'BatchNormalizations': [True, True, True ],'Dropouts':[ ] ,
#                 'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
# list_main_config_model_feature_etc.append( cfg )


# for list_features_id_loc in  (  ['t5', 'esm2S1280','esm2S320'  ], 
#                                 ['t5', 'esm2S1280','esm2S480'  ],
#                                 ['t5', 'esm2S1280','esm2S640'  ],
#                                 ['t5', 'esm2S1280','esm2S2560'  ],
#                                 ['t5', 'esm2S1280','esm2S320', 'esm2S480'  ],
#                                 ['t5', 'esm2S1280', 'esm2S320', 'esm2S640'  ],
#                                 ['t5', 'esm2S1280', 'esm2S320', 'esm2S2560'  ],
#                                 ['t5', 'esm2S1280', 'esm2S320', 'esm2S640'  ],
#                                 ['t5', 'esm2S1280', 'esm2S480', 'esm2S640'  ],
#                                 ['t5', 'esm2S1280', 'esm2S480', 'esm2S2560'  ],
#                                 ['t5', 'esm2S1280','esm2S320', 'esm2S480','esm2S2560'  ] ) :
#     cfg = {'model': {'n_selfblend':1, 'id':'Ridge','namepostfix': str( list_features_id_loc ) } ,
#         'list_features_id':list_features_id_loc }
#     list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge', 'mode_downsample_train': None  }  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'mode_downsample_train': '43k'  }  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'mode_downsample_train': 'random_subsample_percent_30'   }  }
# list_main_config_model_feature_etc.append( cfg )
    
#for dr in [None,  0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
#Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
# list_LayerNorms = ( [False, False,False ], [True, False,False ], [False, True,False ], [True, True,False ],
#                    [False, False,True ], [True, False,True ], [False, True,True ], [True, True,True ] )
# for LayerNorms in list_LayerNorms:
# LayerNorms = [False, False,False ]
# cfg = {'model': {'n_selfblend':5, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                  'BatchNormalizations': [True, False, False ],'Dropouts':[0.35 ] ,
#                 'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'n_selfblend':5, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                  'BatchNormalizations': [False, True, False ],'Dropouts':[0.35,0.45 ] ,
#                 'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
# list_main_config_model_feature_etc.append( cfg )

# for LayerNorms in list_LayerNorms:
#     cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1','LayerNorms':LayerNorms, 'Layers':[2000,1500], 
#                      'BatchNormalizations': [True, True, True ],'Dropouts':[0.35 ] ,
#                     'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
#     list_main_config_model_feature_etc.append( cfg )


# cfg2 = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':2, 'epochs':20, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1' } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2 )

#mode_downsample_train_default =  '43k'  #  None #    'random_subsample_percent_90' #  None # 
# cfg2 = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':2, 'epochs':20, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1',
#                   'mode_downsample_train': None } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2 )
# cfg2 = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':2, 'epochs':20, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1', 
#                   'mode_downsample_train':'43k' } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2 )
# cfg2 = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':2, 'epochs':20, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1', 
#                   'mode_downsample_train':'random_subsample_percent_30'  } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2 )


# for list_features_id in (['t5'],['esm2S2560'],['esm2S1280'] , ['esm2S640'], ['esm2S480'], ['esm2S320'] ):
#     cfg = {'model': {'id':'Ridge' }  , 'list_features_id': list_features_id }
#     list_main_config_model_feature_etc.append( cfg )
# for list_features_id in (['t5','esm2S2560'], ['t5','esm2S1280'] , ['t5', 'esm2S640', 'esm2S480']  ):
#     cfg = {'model': {'n_selfblend':2, 'id':'KMLP_simple' , 'epochs':15 ,   'batch_size':128 , 'verbose':0} , 'list_features_id': list_features_id }
#     list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge' }  }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'pMLP_simple1', 'Layers':[500,1000] }  }
# list_main_config_model_feature_etc.append( cfg )

# for dr in [None,  0.1, 0.15, 0.2,  0.25,0.3,  0.35, 0.4,0.45 ]:
#     #Default:  'epochs': 10, 'batch_size': 128, 'LR':0.001 
#     cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1', 'Layers':[2000,1500], 'BatchNormalizations': [True ],'Dropouts':[0.35 ] ,
#                     'epochs': 15, 'batch_size': 128, 'LR':0.001 }  }
#     list_main_config_model_feature_etc.append( cfg )

# for list_features_id_loc in  ( ['t5', 'esm2S1280' ], ['t5', 'esm2S1280','esm2S320' ],   ['t5', 'esm2S1280','protbert' ] ,  ['t5' ] ,  ['esm2S640' ] ,
#      ['esm2S1280' ] ,  ['esm2S640' ]  , ['esm2S480' ]  , ['esm2S320' ]  )
#     cfg = {'model': {'n_selfblend':1, 'id':'pMLP_Configurable1', 'Layers':[2000,1500], 'BatchNormalizations': [True ],'Dropouts':[0.35 ] ,
#                     'epochs': 15, 'batch_size': 128, 'LR':0.001,  'namepostfix': str( list_features_id_loc ) } ,  'list_features_id':list_features_id_loc }
#     list_main_config_model_feature_etc.append( cfg )

# for L1 in [500,1000,1500,2000]:
#     for L2 in [500,1000,1500,2000]:
#         cfg = {'model': {'id':'pMLP_simple1', 'Layers':[L1,L2] }  }
#         list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge', 'namepostfix':' t5 esm2-1280,320' }, 'list_features_id':  ['t5', 'esm2S1280','esm2S320' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' t5 esm2-1280 protbert' }, 'list_features_id':  ['t5', 'esm2S1280','protbert' ]  }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge', 'namepostfix':' t5' }, 'list_features_id':  ['t5' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' esm2S640' }, 'list_features_id':  ['esm2S640' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' esm2S1280' }, 'list_features_id':  ['esm2S1280' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' esm2S640' }, 'list_features_id':  ['esm2S640' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' esm2S480' }, 'list_features_id':  ['esm2S480' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' esm2S320' }, 'list_features_id':  ['esm2S320' ]  }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge', 'namepostfix':'protbert' } , 'list_features_id':  ['protbert' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':'protbert_2' } , 'list_features_id':  ['protbert_2' ]  }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'43k', 'namepostfix':' 43k t5+esm2S1280'}  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'random_subsample_percent_30' , 'namepostfix':' RS30 t5+esm2S1280'}  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' 43k t5' } , 'list_features_id':  ['t5' ] }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'43k', 'namepostfix':' 43k t5'}, 'list_features_id':  ['t5' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'random_subsample_percent_30' , 'namepostfix':' RS30 t5'} , 'list_features_id':  ['t5' ] }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge', 'namepostfix':' 43k esm2S1280' } , 'list_features_id':  ['esm2S1280' ] }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'43k', 'namepostfix':' 43k esm2S1280'}, 'list_features_id':  ['esm2S1280' ]  }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' ,  'n_selfblend':1, 'mode_downsample_train':'random_subsample_percent_30' , 'namepostfix':' RS30 esm2S1280'} , 
#        'list_features_id':  ['esm2S1280' ] }
# list_main_config_model_feature_etc.append( cfg )

# cfg = {'model': {'id':'Ridge' }  , 'list_features_id': ['esm2S320'] }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' }  , 'list_features_id': ['protbert'] }
# list_main_config_model_feature_etc.append( cfg )
# cfg = {'model': {'id':'Ridge' }  , 'list_features_id': ['t5'] }
# list_main_config_model_feature_etc.append( cfg )

# cfg2 = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':2, 'epochs':20, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1' } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2 )
# cfg2b = {'model': {'id':'pMLP_Andrey' , 'n_selfblend':12, 'epochs':15, 'custom_model_fit_function_name':'model_fit_pytorch_Sophia_Andrey1' } } # Pytorch MLP model
# list_main_config_model_feature_etc.append( cfg2b )

#cfg3 = {'model': {'n_selfblend':10 , 'id':'skMLP', 'Layers': [ 500,800] ,'LR':  0.001 , 'alpha':1e-4, 'max_iter':500 } } # Sklearn MLP model
#list_main_config_model_feature_etc.append( cfg3 )
# cfg4 = {'model': {'n_selfblend':1, 'id':'KMLP_simple' , 'epochs':15 ,   'batch_size':128 , 'verbose':0} } # Simple Keras MLP
# list_main_config_model_feature_etc.append( cfg4 )
# cfg5 = {'model': {'n_selfblend':1, 'id':'KMLP', 'Layers': [400,600],'Dropouts': [0.1 ],  'BatchNormalizations': [] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 } } 
# #  Keras MLP - with adjustable params 
# list_main_config_model_feature_etc.append( cfg5 )
# cfg6 = {'model': {'Keras': True, 'n_selfblend':10, 'id':'KMLP', 'Layers': [1000,2000],'Dropouts': [0.2],  'BatchNormalizations': [False] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 } } 
# # Keras MLP - with adjustable params 
# list_main_config_model_feature_etc.append( cfg6 )

# cfg6 = {'model': {'Keras': True, 'n_selfblend':2, 'id':'KMLP', 'Layers': [2000,1500],'Dropouts': [0.3],  'BatchNormalizations': [True] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 } } 
# # Keras MLP - with adjustable params 
# list_main_config_model_feature_etc.append( cfg6 )

# list_layers_sizes = [500,1000,1500]
# for L1 in list_layers_sizes:
#     for L2 in list_layers_sizes:
# #         for L3 in list_layers_sizes:
#         cfg6b = {'model': {'Keras': True, 'n_selfblend':1, 'id':'KMLP', 'Layers': [L1,L2],'Dropouts': [0.3],  'BatchNormalizations': [False] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 } } 
#         # Keras MLP - with adjustable params 
#         list_main_config_model_feature_etc.append( cfg6b )

# list_layers_sizes = [500,1000,1500]
# for L1 in list_layers_sizes:
#     for L2 in list_layers_sizes:
# #         for L3 in list_layers_sizes:
#         cfg6b = {'model': {'Keras': True, 'n_selfblend':1, 'id':'KMLP', 'Layers': [L1,L2],'Dropouts': [0.3],  'BatchNormalizations': [False] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 } } 
#         # Keras MLP - with adjustable params 
#         list_main_config_model_feature_etc.append( cfg6b )



#########################################  Feature sets  ########################################################

# Features: 
# default_features =  [ {'id':'t5'}, {'id':'esm2S2560','preproc':'PCA100'} ] # 'esm2S2560' #  'esm2S1280' #  'esm2S320' #   't5'#  
#list_features_id =  ['t5', 'esm2S1280', 'esm2S320', 'esm2S640']   # 'esm2S640'  #  'esm2S480' # 't5'#   'esm2S2560' #  'esm2S1280' #  'esm2S320' #   
# list_features_id =  ['protbert'  ] #  ['protbert']#  ] 
# list_features_id =  ['t5', 'esm2S1280' ] #  ['protbert']#  ] 
# Concatenate several embeddings (other features)
# !!! Pay attention proteins ids should be the same as in all the files !!!!!!!!!!!!!!!!!!

#########################################  Compute/not/when the scores  ########################################################
# Params to control scoring computations.
# Computation of CAFA-F1 is quite time and RAM consuming. So we need to have options to restrict its computation only to desired cases. 


flag_compute_oof_predictions = True # Compute local OOF predictions.  Necessary to compute local CV scores/other statistics        

# Compute statistics on OOF for each model 
flag_compute_stat_for_each_model = ( True ) and (flag_compute_oof_predictions)
flag_compute_cafa_f1_for_each_model = ( True ) and ( flag_compute_stat_for_each_model )  and ( flag_compute_oof_predictions )

# Compute statistics on blend of OOF each blend  
flag_compute_each_blend_stat = ( True) and (flag_compute_oof_predictions)
flag_compute_cafa_f1_for_each_blend = ( True ) and (flag_compute_each_blend_stat) and (flag_compute_oof_predictions)

# Compute stat on final blend   
flag_compute_final_model_stat = ( True ) and (flag_compute_oof_predictions)


#########################################  Furthter params   ########################################################


mode_downsample_validation_for_cafa_f1 = 'top_5000' #  'random_1000'#  

cutoff_threshold_low = 0.1 # prediction < cutoff_threshold_low will be set to zero (i.e. no need to save to submission file)

mode_submit = True # True # Compute prediction for submission part and prepare submission file in required CAFA5 format. Set to False if you only interested in local score

###  Save/not/what predictions   #####
flag_save_final_submit_file = (True ) and ( mode_submit ) # Prepare and save final submission txt file. 
#  mode_submit - controls two things - 1) computation Y_submit  (and it save as numpy array) 2) final submission file, and 

# Set these flags to False if do not plan to blend current prediction with other models outside the notebook:
flag_save_numpy_Y_pred_oof_blend = (True)  and (flag_compute_oof_predictions)  # Save  Y_pred_oof_blend in numpy format "npy" for possible further blend outside current notebook 
flag_save_numpy_Y_submit = (True) and (mode_submit) # Save Y_submit matrix in numpy  format "npy" for possible further blend outside current notebook 


RANDOM_SEED = None # Fix or Not random seed 


#########################################  Change some params  ########################################################

if mode_loc == 'quick_run': # Downsampling. You can tune params for the models using that mode. Later 
    flag_save_numpy_Y_pred_oof_blend = False # Save  Y_pred_oof_blend in numpy format "npy" for possible further blend outside current notebook 
    flag_save_numpy_Y_submit = False # Save Y_submit matrix in numpy  format "npy" for possible further blend outside current notebook 
    mode_submit = False # Compute prediction for submission part and prepare submission file in required CAFA5 format. Set to False if you only interested in local score


#########################################  Information string  ########################################################

str_id = str(list_features_id)+'_Y'+str(dict_labels_to_consider_by_subontology)
str_id += '_S'+str(n_samples_to_consider)
str_id += '_CUT'+str(cutoff_threshold_low)
print(str_id, len(str_id))
print(str_id[:48])
```

**In [ ]:**

```python
logs_file_path = 'logs.txt'
```

**In [ ]:**

```python
for cfg in list_main_config_model_feature_etc:
    print(cfg)
```

# Preparations 

Technical installs/imports

**In [ ]:**

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import time
t0start = time.time()

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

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

**In [ ]:**

```python
import psutil
import datetime

def get_available_ram():
    virtual_memory = psutil.virtual_memory()
    available_ram = virtual_memory.available
    return available_ram
def log_available_ram( str_for_logging_optional = None):
    try:
        virtual_memory = psutil.virtual_memory()
        available_ram_bytes = virtual_memory.available
        # Convert bytes to other units if needed (e.g., megabytes, gigabytes)
        available_ram_megabytes = available_ram_bytes / (1024 ** 2)
        available_ram_gigabytes = available_ram_bytes / (1024 ** 3)

    #     print(f"Available RAM: {available_ram_bytes} bytes")
    #     print(f"Available RAM: {available_ram_megabytes:.2f} MB")
        if str_for_logging_optional is not None:
            print(str_for_logging_optional)
        current_datetime = datetime.datetime.now()
        str1 = f"Available RAM: {available_ram_gigabytes:.2f} G  Current datetime: {current_datetime}"
        print( str1 ) 
        
        with open(logs_file_path, 'a') as file:
            if str_for_logging_optional is not None:
                file.write(str_for_logging_optional + '\n')
            file.write(str1 + '\n')
        # print("Data appended successfully.")
    except Exception as e:
        print(f"Error while appending data: {e}")        
    
#     return available_ram
log_available_ram('On start')
```

**In [ ]:**

```python
%%capture 
!pip install torchmetrics

from torchmetrics import AUROC as torch_AUCROC
from torchmetrics import F1Score as torch_F1Score

# from torchmetrics import AUROC,F1Score
# from torchmetrics.classification import BinaryF1Score
```

**In [ ]:**

```python
%%capture
!pip install torchsummary
from torchsummary import summary as torchsummary
```

**In [ ]:**

```python
## https://www.kaggle.com/code/alexandervc/baseline-multilabel-to-multitarget-binary#Load-train-features---precalculated-embeddings-for-the-proteins
import os
import gc
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
tqdm.pandas()
import torch
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset , DataLoader
```

**In [ ]:**

```python
%%time
import random 
def seed_all(RANDOM_SEED):
    if RANDOM_SEED is not None: 
        try:
            SEED = RANDOM_SEED
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        except Exception as e:
            print(f"Exception: {e}")
            
seed_all(RANDOM_SEED)
```

# Optimizer "Sophia" sometimes better than Adam

**In [ ]:**

```python
%%capture
!git clone https://github.com/kyegomez/Sophia.git
! python Sophia/setup.py install
!rm Sophia/Sophia/__init__.py
from Sophia.Sophia.Sophia import SophiaG
```

# Choose device - GPU or CPU and assign model to it

**In [ ]:**

```python
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
```

# Load/prepare features: X 

Load precalulcated features - embeddings and targets transformed in 0,1 multi-target task.

We use already computed emebdding for the proteins sequences - thanks to Andrey Shevtsov for sharing the embeddings by esm2-model: 
( https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/406168 - please upvote his work ).

We load targets matrix "Y" which contains NOT all the CAFA5 targets but only top 1499. That is quite enough to get not so bad score. 
Note: original input file text describing targets have been trasnformed to np.array Y.
See the notebook https://www.kaggle.com/code/alexandervc/baseline-multilabel-to-multitarget-binary for details.

**In [ ]:**

```python
%%time 

def get_paths_to_features(features_id):
    # Thanks to Andrey Shevtsov https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/406168
    # Sergei Fironov: https://www.kaggle.com/datasets/sergeifironov/t5embeds
    # Please upvote ! 
    
    if features_id == 'esm2S2560':
        fn_X = '/kaggle/input/4637427/train_embeds_esm2_t36_3B_UR50D.npy'
        fn_protein_ids = '/kaggle/input/4637427/train_ids_esm2_t36_3B_UR50D.npy'
        fn_X_submit = '/kaggle/input/4637427/test_embeds_esm2_t36_3B_UR50D.npy'
        fn_submit_protein_ids = '/kaggle/input/4637427/test_ids_esm2_t36_3B_UR50D.npy'
        
    elif features_id == 'esm2S1280':
        fn_X = '/kaggle/input/23468234/train_embeds_esm2_t33_650M_UR50D.npy'
        fn_protein_ids = '/kaggle/input/23468234/train_ids_esm2_t33_650M_UR50D.npy'
        fn_X_submit = '/kaggle/input/23468234/test_embeds_esm2_t33_650M_UR50D.npy'
        fn_submit_protein_ids = '/kaggle/input/23468234/test_ids_esm2_t33_650M_UR50D.npy'
        
    elif features_id == 't5':
        fn_X = '/kaggle/input/cafa5-features-etc/T5_train_embeds_float32.npy'
        fn_protein_ids = '/kaggle/input/cafa5-features-etc/train_ids.npy'
        fn_X_submit = '/kaggle/input/cafa5-features-etc/T5_test_embeds_float32.npy'
        fn_submit_protein_ids = '/kaggle/input/cafa5-features-etc/test_ids.npy'
        
    elif features_id == 'esm2S320':
        fn_X = '/kaggle/input/315701375/train_embeds_esm2_t6_8M_UR50D.npy'
        fn_protein_ids = '/kaggle/input/315701375/train_ids_esm2_t6_8M_UR50D.npy'
        fn_X_submit = '/kaggle/input/315701375/test_embeds_esm2_t6_8M_UR50D.npy'
        fn_submit_protein_ids = '/kaggle/input/315701375/test_ids_esm2_t6_8M_UR50D.npy'
        
    elif features_id == 'esm2S640':
        dn = '/kaggle/input/8947923/'
        fn_X = os.path.join(  dn , 'train_embeds_esm2_t30_150M_UR50D.npy' )
        fn_protein_ids = os.path.join(  dn , 'train_ids_esm2_t30_150M_UR50D.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeds_esm2_t30_150M_UR50D.npy' )
        fn_submit_protein_ids = os.path.join(  dn ,  'test_ids_esm2_t30_150M_UR50D.npy' )
        
    elif features_id == 'esm2S480':
        dn = '/kaggle/input/3023750/'
        fn_X = os.path.join(  dn , 'train_embeds_esm2_t12_35M_UR50D.npy' )
        fn_protein_ids = os.path.join(  dn , 'train_ids_esm2_t12_35M_UR50D.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeds_esm2_t12_35M_UR50D.npy' )
        fn_submit_protein_ids = os.path.join(  dn ,  'test_ids_esm2_t12_35M_UR50D.npy' )
        
    elif features_id == 'protbert':
        # HENRI UPTON https://www.kaggle.com/datasets/henriupton/protbert-embeddings-for-cafa5        
        dn = '/kaggle/input/protbert-embeddings-for-cafa5/'
        fn_X = os.path.join(  dn , 'train_embeddings.npy' )
        fn_protein_ids = os.path.join(  dn , 'train_ids.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeddings.npy' )
        fn_submit_protein_ids = os.path.join(  dn ,  'test_ids.npy' )

    elif features_id == 'protbert_2':
        # Liza Geraseva https://www.kaggle.com/code/geraseva/protbert-embedding/data       
        dn = '/kaggle/input/protbert-embedding/'
        fn_X = os.path.join(  dn , 'train_embeddings.npy' )
        fn_protein_ids = os.path.join(  dn , 'train_ids.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeddings.npy' )
        fn_submit_protein_ids = os.path.join(  dn ,  'test_ids.npy' )
        
    elif features_id ==  'esm2S2560cls':
        dn = '/kaggle/input/cafa5-esm-2-3b-various-poolings/cls/'
        fn_X = os.path.join(  dn , 'train_embeddings.npy' )
        fn_protein_ids =  '/kaggle/input/cafa5-esm-2-3b-various-poolings/train_ids.npy' # os.path.join(  dn , 'train_ids.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeddings.npy')
        fn_submit_protein_ids = '/kaggle/input/cafa5-esm-2-3b-various-poolings/test_ids.npy' # os.path.join(  dn ,  'test_ids.npy' )
        
    elif features_id ==  'esm2S2560sum':
        dn = '/kaggle/input/cafa5-esm-2-3b-various-poolings/sum/'
        fn_X = os.path.join(  dn , 'train_embeddings.npy' )
        fn_protein_ids =  '/kaggle/input/cafa5-esm-2-3b-various-poolings/train_ids.npy' # os.path.join(  dn , 'train_ids.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeddings.npy')
        fn_submit_protein_ids = '/kaggle/input/cafa5-esm-2-3b-various-poolings/test_ids.npy' # os.path.join(  dn ,  'test_ids.npy' )
        
    elif features_id ==  'esm2S2560mean': # More or less same as 'esm2S2560'
        dn = '/kaggle/input/cafa5-esm-2-3b-various-poolings/mean/'
        fn_X = os.path.join(  dn , 'train_embeddings.npy' )
        fn_protein_ids =  '/kaggle/input/cafa5-esm-2-3b-various-poolings/train_ids.npy' # os.path.join(  dn , 'train_ids.npy' )
        fn_X_submit = os.path.join(  dn , 'test_embeddings.npy')
        fn_submit_protein_ids = '/kaggle/input/cafa5-esm-2-3b-various-poolings/test_ids.npy' # os.path.join(  dn ,  'test_ids.npy' )
    else:
        print('-------------------------------ERROR-----------------')
        print('Unknown features_id', features_id )

    return fn_X, fn_protein_ids, fn_X_submit, fn_submit_protein_ids 
    
################ load  features #########################

print(); print('!!! Pay attention proteins ids should be the same as in all the files !!!!!!!!!!!!!!!!!! '); print();

def get_features(list_features_id, verbose = 0):
    verbose = 100_000
    if verbose >= 100: print(list_features_id ); 
    
    
    X_submit,  submit_protein_ids = None, None
    for i0,features_id in enumerate(list_features_id):
        # Pay attention proteins ids should be the same as in all the files !!!!!!!!!!!!!!!!!!

        fn_X, fn_protein_ids, fn_X_submit, fn_submit_protein_ids  = get_paths_to_features(features_id)
        fn = fn_X #  '/kaggle/input/4637427/train_embeds_esm2_t36_3B_UR50D.npy'
        if verbose >= 100:  print(fn)
        if i0 == 0:
            X = np.load(fn).astype(np.float32)[:n_samples_to_consider, :]
        else:
            X = np.concatenate( [X, np.load(fn).astype(np.float32)[:n_samples_to_consider, :] ] , axis = 1 )
        if verbose >= 100: print(X.shape)
        if verbose >= 100: print(X[:2,:3])
        protein_ids  = np.load(fn_protein_ids)[:n_samples_to_consider ]
        vec_train_protein_ids = protein_ids
        if verbose >= 100: print('protein_ids.shape:', protein_ids.shape)
        if verbose >= 100: print('protein_ids[:15]:', protein_ids[:15])

            
        ################ load  features for submit #########################
        if mode_submit:
            # fn = '/kaggle/input/4637427/train_embeds_esm2_t36_3B_UR50D.npy'
            # fn = '/kaggle/input/4637427/test_embeds_esm2_t36_3B_UR50D.npy'
            fn = fn_X_submit
            if verbose >= 100: print(fn)
            # X_submit = np.load(fn).astype(np.float32)
            if i0 == 0:
                X_submit = np.load(fn).astype(np.float32)
            else:
                X_submit = np.concatenate( [X_submit, np.load(fn).astype(np.float32) ] , axis = 1 )
            if verbose >= 100: print(X_submit.shape)
            if verbose >= 100: print(X_submit[:2,:3])

            fn = fn_submit_protein_ids
            submit_protein_ids = np.load(fn)
            if verbose >= 100: print(submit_protein_ids.shape, submit_protein_ids[:10])
    return X,vec_train_protein_ids,X_submit,  submit_protein_ids 

X,vec_train_protein_ids,X_submit,  submit_protein_ids = get_features(list_features_id, verbose = 100)



import gc
gc.collect()
print('X mbytes:', X.nbytes/1024/1024)
try :
    print('X_submit mbytes:', X_submit.nbytes/1024/1024)
except:
    pass

log_available_ram('After features load')
```

# Prepare Y 

Will take top frequent labels by subontology. 

Main param: dict_labels_to_consider_by_subontology{'BPO':1100, 'MFO':450, 'CCO':300}

We load  full "Y" in sparse matric format where targets already sorted by frequency. We just need to take top frequent according to param above.

Idea to sort by subontology is taken from publinc notebook by Zoltan : https://www.kaggle.com/code/szabo7zoltan/combineembeddings

## Load auxiliary information on labels - subontology markers - BPO, MFO, CCO

**In [ ]:**

```python
%%time 
df_labels_info = pd.read_csv('/kaggle/input/cafa5-features-etc/df_terms_counts_weights_names_etc.csv',index_col = 0)
print(df_labels_info.shape )
display( df_labels_info.head(5) )
print( df_labels_info['namespace'].value_counts()   )

dict_labels_ontologies = {}
for ont in ['BPO',  'MFO', 'CCO']:
    m = df_labels_info['namespace'] == ont
    dict_labels_ontologies[ont] = set( df_labels_info[m].index )
    print(len(dict_labels_ontologies[ont]), list(dict_labels_ontologies[ont])[:10]   )
```

## Prepare Y itself

**In [ ]:**

```python
%%time

#    dict_labels_to_consider_by_subontology{'BPO':1100, 'MFO':450, 'CCO':300}

print(dict_labels_to_consider_by_subontology)

############################ Load Y_labels  ######################################

fn = '/kaggle/input/cafa5-features-etc/Y_31466_labels.npy'
Y_labels = np.load(fn, allow_pickle=True )#[:n_labels_to_consider]
print(Y_labels.shape)
print(Y_labels[:20])

############################ prepare list_reindex_labels  ######################################

list_reindex_labels = []
series_labels = pd.Series(Y_labels)
for ont in ['BPO',  'MFO', 'CCO']:
    m = series_labels.isin(  dict_labels_ontologies[ont]  )
    labels_limit = np.min( [dict_labels_to_consider_by_subontology[ont], m.sum() ] )
    dict_labels_ontologies[ont]  = labels_limit # Just in case parameter is greater than maximum possible 
    list_reindex_labels += list( series_labels[m].index[:labels_limit] )
    
print(len(list_reindex_labels), list_reindex_labels[:10])

############################ take appropriate part of Y_labels  ######################################

Y_labels = Y_labels[ np.array(list_reindex_labels ) ]
labels_to_consider = Y_labels
print(Y_labels.shape)
print(Y_labels[:20])

############################ load targets and select appropriate part  ######################################


# Load targets Y
from scipy import sparse
fn = '/kaggle/input/cafa5-features-etc/Y_31466_sparse_float32.npz'
Y = sparse.load_npz(fn )
print('Y', Y.shape, 'loaded')
Y = Y[:n_samples_to_consider,np.array(list_reindex_labels )].toarray()
print('Y', Y.shape, 'truncated')
n_labels_to_consider = Y.shape[1] 

# %%time
if 1:
    v = Y.sum(axis = 0)
    plt.figure(figsize = (20,6))
    plt.plot(v, '*-')
    plt.grid()
    plt.title(' Number of 1 in targets',fontsize = 20 )
    plt.xlabel('target index', fontsize = 20 )
    plt.show()

    


# fn_train_terms = '/kaggle/input/cafa-5-protein-function-prediction/Train/train_terms.tsv'
# fn_train_taxonomy ='/kaggle/input/cafa-5-protein-function-prediction/Train/train_taxonomy.tsv'

import gc
gc.collect()

log_available_ram('After targets load')
```

**In [ ]:**

```python
df_borders_tmp = pd.Series(dict_labels_ontologies).to_frame().T
display(df_borders_tmp)
df_borders_tmp.to_csv('borders.csv', header = None, index = None)
```

**In [ ]:**

```python
print('X mbytes:', X.nbytes/1024/1024)
print('Y mbytes:', Y.nbytes/1024/1024)
try :
    print('X_submit mbytes:', X_submit.nbytes/1024/1024)
except:
    pass
log_available_ram('After data load')
```

## Prepare possible downsampling of the train

**In [ ]:**

```python
%%time
dict_set_allowed_train_indexes = {}

fn = '/kaggle/input/cafa5-features-etc/train_ids_cut43k.npy'
allowed_train_ids = np.load(fn)
print(allowed_train_ids.shape, allowed_train_ids[:10])
vec_allowed_train_indexes_43k =  [ ix for ix in range(len(vec_train_protein_ids)) if  vec_train_protein_ids[ix] in ( allowed_train_ids ) ] 
set_allowed_train_indexes_43k = set( vec_allowed_train_indexes_43k  )
dict_set_allowed_train_indexes['43k'] = set_allowed_train_indexes_43k
print(len(dict_set_allowed_train_indexes['43k']), list(dict_set_allowed_train_indexes['43k'])[:10] )

def get_downsampled_IX_train(IX_train, mode_downsample_train ):
    if mode_downsample_train in dict_set_allowed_train_indexes.keys():
        set_allowed_train_indexes = dict_set_allowed_train_indexes[ mode_downsample_train ]
        IX_train = [t for t in IX_train if t in set_allowed_train_indexes ]
    elif 'random_subsample_percent' in str(mode_downsample_train):
        random_subsample_percent = float( str(mode_downsample_train).split('_')[-1] ) # 'random_subsample_percent_90'
        IX_train = np.random.permutation(IX_train)[ :int(len(IX_train)*random_subsample_percent / 100  )]
    
    return IX_train
```

**In [ ]:**

```python

```

**In [ ]:**

```python

```

**In [ ]:**

```python

```

# Load partition to folds for cross-validation

folds_gkf - 5-folds random split

**In [ ]:**

```python
%%time 
fn = '/kaggle/input/cafa5-features-etc/random_folds/folds_gkf.npy'
folds = np.load(fn)[:n_samples_to_consider]
print(folds.shape, len(set(folds)))
for k in set(folds):
    m = folds == k
    print(k, m.sum() )
folds


# from sklearn.model_selection import train_test_split
# IX_train,IX_val = train_test_split( np.arange(len(X)), train_size=0.7, random_state=42)
# print(IX_train.shape,IX_val.shape)
```

# Define neural networks in Pytorch

Example of simple neural network on pytorch. 


Just an example randomly taken from previous Kaggle comeptitions, nothing have been optmized for CAFA5 - you are welcome to do it.

**In [ ]:**

```python
import torch.nn as nn
```

**In [ ]:**

```python
## https://www.kaggle.com/code/andreylalaley/pytorch-cafa-5-prediction?scriptVersionId=138595845
## 0.52875 Andrey 
class Model5(nn.Module):
    def __init__(self,input_features,output_features):
        super().__init__()
        
        self.activation = nn.PReLU()
        
        self.bn1 = nn.BatchNorm1d(input_features)
        self.fc1 = nn.Linear(input_features, 800)
        self.ln1 = nn.LayerNorm(800, elementwise_affine=True)
        
        self.bn2 = nn.BatchNorm1d(800)
        self.fc2 = nn.Linear(800, 600)
        self.ln2 = nn.LayerNorm(600, elementwise_affine=True)
        
        self.bn3 = nn.BatchNorm1d(600)
        self.fc3 = nn.Linear(600, 400)
        self.ln3 = nn.LayerNorm(400, elementwise_affine=True)
        
        self.bn4 = nn.BatchNorm1d(1200)
        self.fc4 = nn.Linear(1200, output_features)
        self.ln4 = nn.LayerNorm(output_features, elementwise_affine=True)
        
        self.sigm = nn.Sigmoid()
    def forward(self,inputs):
#         print(inputs.shape)

        fc1_out = self.bn1(inputs)
        fc1_out = self.ln1(self.fc1(inputs))
        fc1_out = self.activation(fc1_out)
        
        x = self.bn2(fc1_out)
        
        x = self.ln2(self.fc2(x))
        x = self.activation(x)
        
        x = self.bn3(x)
        
        x = self.ln3(self.fc3(x))
        x = self.activation(x)
        
        x = torch.cat([x, fc1_out], axis = -1)
        
        x = self.bn4(x)
        
        x = self.ln4(self.fc4(x))
        out = self.sigm(x)
        return out
    
    
## https://www.kaggle.com/code/mrgobus/pytorch-01-basics-49cdbc?scriptVersionId=138589166&cellId=27
## 0.49651 Ivan
class Model4(nn.Module):

    def __init__(self, in_features, out_features, neurons_per_layer = 1000):

        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.model = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, neurons_per_layer),
            nn.LayerNorm(neurons_per_layer),
            nn.PReLU(init = 0.5),

            nn.BatchNorm1d(neurons_per_layer),
            nn.Dropout(0.2),
            nn.Linear(neurons_per_layer, neurons_per_layer),
            nn.LayerNorm(neurons_per_layer),
            nn.PReLU(init = 0.5),

            nn.BatchNorm1d(neurons_per_layer),
            nn.Linear(neurons_per_layer, out_features),
            nn.LayerNorm(out_features),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
    
    
## https://www.kaggle.com/code/sebastian157/pytorch-01-basics-3a6104?scriptVersionId=138569077&cellId=18
## LB 0.49545  Boris
class Model3(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.model = nn.Sequential(
            nn.BatchNorm1d(in_features),
         
            nn.Linear(in_features, 800),
            nn.LayerNorm(800, elementwise_affine=True),
            nn.PReLU(),
            
            nn.BatchNorm1d(800),  
            
            nn.Linear(800, 600),
            nn.LayerNorm(600, elementwise_affine=True),
            nn.PReLU(),
            
            nn.BatchNorm1d(600),
          
            nn.Linear(600, 400),
            nn.LayerNorm(400, elementwise_affine=True),
            nn.PReLU(),
            
            nn.BatchNorm1d(400),
       
            nn.Linear(400, out_features),
            nn.LayerNorm(out_features, elementwise_affine=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


## https://www.kaggle.com/code/lidiashishina/pytorch-01-basics?scriptVersionId=138484544&cellId=18
# LB 0.4908 Lidia
class Model2(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.model = nn.Sequential(
            nn.BatchNorm1d(in_features),
         
            nn.Linear(in_features, 800),
            nn.LayerNorm(800, elementwise_affine=True),
            nn.GELU(),
      
            nn.BatchNorm1d(800),  
            
            nn.Linear(800, 600),
            nn.LayerNorm(600, elementwise_affine=True),
            nn.GELU(),

            nn.BatchNorm1d(600),
          
            nn.Linear(600, 400),
            nn.LayerNorm(400, elementwise_affine=True),
            nn.GELU(),

            nn.BatchNorm1d(400),
       
            nn.Linear(400, out_features),
            nn.LayerNorm(out_features, elementwise_affine=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
    
# https://www.kaggle.com/code/alexandervc/moa-nn-04/notebook

class Model1(nn.Module): # The parent class for the models is nn.Module 
    
    def __init__(self, in_features, out_features): # constructor 
        
        super().__init__() # the constructor of the upper class is first called

        self.in_features = in_features
        self.out_features = out_features

        self.model = nn.Sequential( #  Sequential addition of layers -  multi-layer perceptron 
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, 1000),
            nn.GELU(), # nn.ReLU(),

            nn.BatchNorm1d(1000),            # 
            nn.Dropout(0.35),
            nn.Linear(1000, 2000),
            nn.GELU(),# nn.ReLU(),

#             nn.BatchNorm1d(600),            # nn.Dropout(0.1),
#             nn.Linear(600, 400),
#             nn.ReLU(),

#             nn.BatchNorm1d(400),
            nn.Linear(2000, out_features),
            nn.Sigmoid()
        )

    def forward(self, x): # 
        return self.model(x)
```

**In [ ]:**

```python
class ModelPytorchSimple1(nn.Module):
    '''
    MLP with two hidden layers 
    '''
    def __init__(self, in_features, out_features, neurons_per_hidden_layer1 = 1000,neurons_per_hidden_layer2 = 1000):

        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.model = nn.Sequential(
            #nn.BatchNorm1d(in_features),
            #nn.Dropout(0.2),
            nn.Linear(in_features, neurons_per_hidden_layer1),
            #nn.LayerNorm(neurons_per_layer),
            #nn.PReLU(init = 0.5),
            nn.ReLU(),
            
            #nn.BatchNorm1d(neurons_per_layer),
            #nn.Dropout(0.2),
            nn.Linear(neurons_per_hidden_layer1, neurons_per_hidden_layer2),
            #nn.LayerNorm(neurons_per_layer),
            #nn.PReLU(init = 0.5),
            nn.ReLU(),
            
            #nn.BatchNorm1d(neurons_per_layer),
            nn.Linear(neurons_per_hidden_layer2, out_features),
            #nn.LayerNorm(out_features),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
```

**In [ ]:**

```python
    
model_config_test = {'id':'pMLP_Configurable1',  'Layers':[100,200] }

class ModelPytorchSequentialConfigurable1(nn.Module):
    '''
    MLP with congfigurable params - layers, dropouts, BatchNormalizations, LayerNorm
    '''
    def __init__(self, in_features, out_features, model_config):

        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.str_model_id = 'update at end'
        str_model_id = 'pMLP_Configurable1'

        layers_sizes = model_config.get( 'Layers', [500,1000] )
        list_droupouts = model_config.get('Dropouts' ,  []  )
        list_batchnormalization = model_config.get( 'BatchNormalizations', [] )
        list_LayerNorm = model_config.get( 'LayerNorms', [] )
        
        self.model = nn.Sequential()
        
        for current_layer in range(0, len(layers_sizes) + 1):
            if current_layer == 0:
                size_in = in_features; size_out = layers_sizes[current_layer]
                str_model_id += '_L'+str(size_out)
            elif current_layer ==  len(layers_sizes):
                size_in = layers_sizes[current_layer-1]; size_out = out_features
            else:
                size_in = layers_sizes[current_layer-1]; size_out = layers_sizes[current_layer]
                str_model_id += '_L'+str(size_out)

            if (len(list_batchnormalization) > current_layer) and list_batchnormalization[current_layer]:
                self.model.add_module('BatchNorm1d ' + str( current_layer ), nn.BatchNorm1d(size_in) )
                str_model_id += '_BN'
            if (len(list_droupouts) > current_layer) and (list_droupouts[current_layer] is not None):
                self.model.add_module('Dropout ' + str( current_layer ), nn.Dropout(list_droupouts[current_layer]) )
                str_model_id += '_DR'+str(list_droupouts[current_layer])
            self.model.add_module('Dense ' + str( current_layer ), nn.Linear(size_in, size_out) )
            if (len(list_LayerNorm) > current_layer) and (list_LayerNorm[current_layer] ):
                self.model.add_module('LayerNorm ' + str( current_layer ), nn.LayerNorm(size_out) )
                str_model_id += '_LN'
            if current_layer < len(layers_sizes):
                self.model.add_module('ReLU ' + str( current_layer ), nn.ReLU() )
            else: 
                self.model.add_module('Sigmoid ' + str( current_layer ),  nn.Sigmoid()  )

        self.epochs = model_config.get('epochs', 10)
        if self.epochs != 10: str_model_id += '_E'+str( self.epochs )
        self.batch_size = model_config.get('batch_size', 128)
        if self.batch_size != 128: str_model_id += '_BS'+str( self.batch_size )
        self.LR = model_config.get('LR', 0.001)
        if self.LR != 0.001: str_model_id += '_LR'+str( self.LR )
                
        self.str_model_id = str_model_id
        
    def forward(self, x):
        return self.model(x)    
model_config_test = {'id':'pMLP_Configurable1',  'Layers':[100,200], 'BatchNormalizations': [True, False ],'Dropouts':[0.5, 0.2]   }
model = ModelPytorchSequentialConfigurable1(1280,1850, model_config_test)
print(model.str_model_id)
model
```

**In [ ]:**

```python

```

**In [ ]:**

```python
%%time
import gc
import time 
import numpy as np
try: 
    from sklearn.metrics import roc_auc_score
    from sklearn.metrics import f1_score
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    import lightgbm as lgbm
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.multioutput import MultiOutputClassifier  
    
    from catboost import CatBoostRegressor
    from catboost import CatBoostClassifier    
except Exception as e:
    print(f'Exception importing models {e} ')
    pass


import keras
from keras.models import Sequential, Model
from keras.layers import Dense, Input,  Concatenate, Dropout, BatchNormalization, Activation
from keras.layers import LayerNormalization
```

# Get model function: Pytorch, Keras, Sklearn, etc models

**In [ ]:**

```python
def get_model(model_config):
    
    str_model_id = str(model_config['id'])
    if model_config['id'] == 'pMLP_Andrey':
        model = Model5(X.shape[1],Y.shape[1])
        model.to(device)
    elif model_config['id'] == 'Ridge':
        alpha = model_config.get('alpha',10)
        str_model_id = 'Ridge'+str(alpha)
        model = Ridge(alpha=alpha)
    elif model_config['id'] == 'pMLP_simple1':
        
        layers_sizes = model_config.get(  'Layers',[500,1000] )
        model = ModelPytorchSimple1(X.shape[1],Y.shape[1],neurons_per_hidden_layer1 = layers_sizes[0],neurons_per_hidden_layer2 = layers_sizes[1])
        model.to(device)
        str_model_id += '_L1_'+str(layers_sizes[0])+'_L2_'+str(layers_sizes[1])
        
    if model_config['id'] == 'pMLP_Configurable1':
        model = ModelPytorchSequentialConfigurable1(X.shape[1],Y.shape[1], model_config)
        str_model_id = model.str_model_id
        model.to(device)
        
    elif model_config['id'] == 'skMLP':
        # model_config = {'id':'skMLP', 'Layers': [ 500,800] ,'LR':  0.001 , 'alpha':1e-4, 'max_iter':500 }
        str_model_id = 'skMLP'
        max_iter = model_config.get('max_iter',500); str_model_id += '_MI'+str(max_iter) 
        random_state = model_config.get('random_state',np.random.randint(0,100)); str_model_id += '_RS'+str(random_state)
        hidden_layer_sizes = model_config.get('Layers', (100,) ); str_model_id += '_HL'+str(hidden_layer_sizes)
        alpha = model_config.get('alpha', 1e-4 ); str_model_id += '_alpha'+str(alpha)
        learning_rate_init = model_config.get('LR', 0.001 ); str_model_id += '_LR'+str(learning_rate_init)
        model = MLPRegressor( max_iter=max_iter , random_state=random_state, hidden_layer_sizes = hidden_layer_sizes, alpha= alpha, learning_rate_init = learning_rate_init  )
        
    elif model_config['id'] == 'KMLP_simple':
        model = Sequential(); str_model_id = 'KMLP_simple'
        
        nfeats = X.shape[1]#  model_config['input_dim']
        nlabels = Y.shape[1]#  model_config['output_dim']
        
        layer_dim = 500
        model.add(Dense(layer_dim, activation='relu', input_dim=nfeats   ) )  ; str_model_id += '_L1_'+str(layer_dim) 
        model.add(BatchNormalization()) ; str_model_id += '_BN'
        droupout_rate = 0.1
        model.add(Dropout(droupout_rate)) ; str_model_id += '_DR'+str( np.round(droupout_rate ,2) ) 
        
        layer_dim = 800
        model.add(Dense(layer_dim, activation='relu'   ) )  ; str_model_id += '_L2_'+str(layer_dim) 
        model.add(BatchNormalization()) ; str_model_id += '_BN'
        droupout_rate = 0.1
        model.add(Dropout(droupout_rate)) ; str_model_id += '_DR'+str( np.round(droupout_rate ,2) ) 
        
        ######### Last layer ########################################################################################
        model.add(Dense(nlabels, activation='sigmoid'   ))
        
        model.compile(loss='binary_crossentropy', optimizer='adam',  metrics=[keras.metrics.AUC()] )
        
        
    elif model_config['id'] == 'KMLP':   
        # {'id':'KMLP', 'Layers': [500,800],'Dropouts': [0.1 ],  'BatchNormalizations': [] }
        model = Sequential(); str_model_id = 'KMLP'
        
        layers_sizes = model_config['Layers']
        list_droupouts = model_config.get('Dropouts' ,  []  )
        list_batchnormalization = model_config.get( 'BatchNormalizations', [] )
        
        nfeats = X.shape[1]#  model_config['input_dim']
        nlabels = Y.shape[1]#  model_config['output_dim']
        
        ######### First Layer #################################################################################
        i_layer = 0 
        layer_dim = layers_sizes[i_layer]
        model.add(Dense(layer_dim, activation='relu', input_dim=nfeats   ) )  ; str_model_id += '_L1_'+str(layer_dim) 
        #model.add(Dense(layer_dim, activation='relu', input_dim=nfeats, kernel_regularizer = keras.regularizers.l2( 0  )  ) )  ; str_model_id += '_L1_'+str(layer_dim) 
        if len( list_batchnormalization ) > i_layer:
            if list_batchnormalization[i_layer]:
                model.add(BatchNormalization())
                str_model_id += '_BN'
        if (len( list_droupouts ) > i_layer) and ( list_droupouts[i_layer] is not None ):
            droupout_rate  = list_droupouts[i_layer]
            model.add(Dropout(droupout_rate))
            str_model_id += '_DR'+str( np.round(droupout_rate ,2) ) 
            
        ######### Middle layers ##########################################################################################
        for i_layer in range(1, len( layers_sizes ) ) : 
            layer_dim = layers_sizes[i_layer]
            if layer_dim is None: break  
            # model.add(Dense(layer_dim, activation='relu' ,  kernel_regularizer = keras.regularizers.l2( 0 ) ));                 str_model_id += '_L'+str(i_layer+1)+'_'+str(layer_dim)    
            model.add(Dense(layer_dim, activation='relu' ));                 str_model_id += '_L'+str(i_layer+1)+'_'+str(layer_dim)    
#             model.add(LayerNormalization())
            if len( list_batchnormalization ) > i_layer:
                if list_batchnormalization[i_layer]:
                    model.add(BatchNormalization())
                    str_model_id += '_BN'
            if (len( list_droupouts ) > i_layer) and ( list_droupouts[i_layer] is not None ):
                droupout_rate  = list_droupouts[i_layer]
                model.add(Dropout(droupout_rate))
                str_model_id += '_DR'+str( np.round(droupout_rate ,2) )         
        
        ######### Last layer ########################################################################################
        model.add(Dense(nlabels, activation='sigmoid'   ))
#         model.add(Dense(nlabels, activation='sigmoid' ,  kernel_regularizer = keras.regularizers.l2( 0  ) ))
#         model.add(Dense(nlabels, activation='tanh'))
        #model.add(Dense(nlabels, activation='relu'))
        
        
        model.compile(loss='binary_crossentropy',
                        optimizer='adam',
                        metrics=[keras.metrics.AUC()])           
        
    elif model_config['id'] == 'gpuLogReg':
        import torch
        if torch.cuda.is_available():
            from cuml.linear_model import LogisticRegression as CULogisticRegression        
            model = MultiOutputClassifier(estimator= CULogisticRegression( ) )# **params ) )
            str_model_id = 'gpuLogReg'
            
    elif model_config['id'] == 'gpuCatBClasdefault':
        model = MultiOutputClassifier(estimator= CatBoostClassifier(task_type = 'GPU', verbose = 0 ))# **params ) )
        str_model_id = model_cfg[0] 

    elif model_config['id'] == 'gpuCatBdefault': 
        model = MultiOutputRegressor(estimator= CatBoostRegressor(task_type = 'GPU', verbose = 0 ))# **params ) )
        str_model_id = model_cfg[0] 

    elif model_config['id'] == 'CatBdefault': 
        model = MultiOutputRegressor(estimator= CatBoostRegressor(verbose = 0 ))# **params ) )
        str_model_id = model_cfg[0] 
    
    elif model_config['id'] == 'LGBdefault': 
        model = MultiOutputRegressor(estimator=lgbm.LGBMRegressor())# **params ) )
        str_model_id = 'LGBdefault'
            
    namepostfix = model_config.get('namepostfix',"")
    str_model_id += namepostfix
    return model, str_model_id

model_config_tmp = {'id':'Ridge'}
model_config_tmp = {'id':'Ridge', 'alpha':10,'namepostfix':'_test' }
# model_config_tmp = {'id':'skMLP', 'alpha':1e-4, 'Layers': [500,1000] }
# model_config_tmp = {'id':'pMLP_Andrey' , 'n_selfblend':1 }  # Pytorch model
# model_config_tmp = {'id':'skMLP', 'Layers': [ 500,800] ,'LR':  0.001 , 'alpha':1e-4, 'max_iter':500 }  # Sklearn MLP model
# model_config_tmp = {'id':'KMLP_simple' , 'epochs':15 ,   'batch_size':128 , 'verbose':0}  # Simple Keras MLP
# model_config_tmp = {'id':'KMLP', 'Layers': [400,600],'Dropouts': [0.1 ],  'BatchNormalizations': [] , 'epochs':15 ,   'batch_size':128 , 'verbose':0 }  

model, str_model_id = get_model(model_config_tmp)
print(model, str_model_id )
```

**In [ ]:**

```python

```

# Fit model function

**In [ ]:**

```python
%%time

# Call function by name: 
# https://stackoverflow.com/questions/3061/calling-a-function-of-a-module-by-using-its-name-a-string
# def tt2(a,b):
#     print(a+b)
#     return a+b
# locals()["tt"](1,2)

def model_fit(model , X_train, Y_train, model_config , str_model_id = '', verbose = 1000 ):
    
    if verbose >= 100:
        print('model_fit', str_model_id,  model_config )

    if 'custom_model_fit_function_name' in model_config.keys():
        str_func_name = model_config['custom_model_fit_function_name']
        if verbose >= 1000: print('str_func_name', str_func_name)
        #locals()[str_func_name](model , X_train, Y_train, model_config , str_model_id = '', verbose = 1000 ) # Call a function with name "str_func_name"
        globals()[str_func_name](model , X_train, Y_train, model_config , str_model_id = '', verbose = 1000 ) # Call a function with name "str_func_name"
        # https://stackoverflow.com/questions/3061/calling-a-function-of-a-module-by-using-its-name-a-string

    elif  'pMLP' in str(model_config['id']):
        model_fit_pytorch( model , X_train, Y_train, model_config , str_model_id, verbose )
        
    else:
        
        dict_prm_for_fit = {t : model_config[t] for t in ['epochs' ,   'batch_size' , 'verbose']   if t in model_config.keys()  }
        if len( dict_prm_for_fit ) == 0:
            # For models like sklearn we just write : 
            model.fit( X_train, Y_train  )
        else:
            # For Keras models we can specify epochs, batch_size, etc 
            model.fit( X_train, Y_train , **dict_prm_for_fit  )
            
def model_fit_pytorch( model , X_train, Y_train, model_config , str_model_id = '', verbose = 1000 ):
    
    criterion = model_config.get( 'criterion', nn.BCELoss() )
    max_epoch = model_config.get('epochs', getattr(model,'epochs',10) )
    BATCH_SIZE = model_config.get('batch_size',  getattr(model,'batch_size' ,128) )
    LEARNING_RATE = model_config.get( 'LR' , getattr(model, 'LR' , 0.001) )
    
    optimizer = model_config.get( 'optimizer' ,  torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)  )
#         optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) 
#         optimizer = SophiaG(model.parameters(),lr=LEARNING_RATE, betas=(0.965, 0.99), rho = 0.01, weight_decay=1e-1)
#         optimizer = torch.optim.RMSprop(model.parameters(), lr=LEARNING_RATE) 
#         optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    
    lr_sched = model_config.get( 'lr_scheduler' , None ) 
#     lr_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=0.001, last_epoch=-1) # https://www.kaggle.com/code/lidiashishina/pytorch-01-basics?scriptVersionId=138484544&cellId=33
#     lr_sched = torch.optim.lr_scheduler.StepLR(optimizer, 0.5, 5)    

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
    train_dataset = TensorDataset(X_train, Y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True) 

    if verbose >= 100:
        print(str_model_id, 'Start model training. X_train.shape, Y_train.shape', X_train.shape, Y_train.shape )
    log_available_ram(f'After X_train initialization. Right before model train {str_model_id}')        
    
    ##################### Model Training ###################################################
    for epoch in range(max_epoch):
        t0_epoch = time.time()
        model.train() # switch model into train mode. This helps inform layers such as Dropout and BatchNorm, which are designed to behave differently during training and evaluation. For instance, in training mode, BatchNorm updates a moving average on each new batch; whereas, for evaluation mode, these updates are frozen.
        for i_batch, (x_batch, y_batch) in enumerate(train_dataloader): # Loop ove batches
            # x_batch, y_batch = x_batch.to(device), y_batch.to(device) # do we need it ? may be already on device 
            optimizer.zero_grad() # technical - set gradients to zero, otherwise they will be accumulated         

            preds = model(x_batch)# Compute predictions only for batch samples 

            loss = criterion(preds, y_batch) # Compute loss function for batch predictions

            loss.backward() # Compute gradients
            optimizer.step() # Update NN weights using gradients

        if lr_sched is not None:
            lr_sched.step() # Step LR scheduler

        if (verbose >= 10 ) and (i_batch % 100 == 0)  :
            print(str_model_id,  f'Epoch: {epoch}, batch: {i_batch},  train loss on batch: {loss.item():12.5f} , time: {time.time() - t0:.1f} ' )         
            
            
def model_fit_pytorch_Sophia_Andrey1(  model , X_train, Y_train, model_config , str_model_id = '', verbose = 1000 ):
    '''
    Fit pytorch model with Sophia optimizer, with certain params borrowed from: https://www.kaggle.com/code/andreylalaley/pytorch-cafa-5-prediction?scriptVersionId=138595845&cellId=32
    '''
    criterion = model_config.get( 'criterion', nn.BCELoss() )
    max_epoch = model_config.get('epochs', 39 ) #  EPOCHS = 39
    BATCH_SIZE = model_config.get('batch_size',  128 )
    LEARNING_RATE = model_config.get( 'LR' , 0.001 )
    
    criterion = model_config.get( 'criterion', nn.BCELoss() )

    lr = LEARNING_RATE # learning rate 
    optimizer = SophiaG(model.parameters(),lr , betas=(0.965, 0.99), rho = 0.01, weight_decay=1e-1)

    
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
    train_dataset = TensorDataset(X_train, Y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True) 

    if verbose >= 100:
        print(str_model_id, 'Start model training. X_train.shape, Y_train.shape', X_train.shape, Y_train.shape )
    log_available_ram(f'After X_train initialization. Right before model train {str_model_id}')        
        
    ##################### Model Training ###################################################
    for epoch in range(max_epoch):
        t0_epoch = time.time()
        model.train() # switch model into train mode. This helps inform layers such as Dropout and BatchNorm, which are designed to behave differently during training and evaluation. For instance, in training mode, BatchNorm updates a moving average on each new batch; whereas, for evaluation mode, these updates are frozen.
        for i_batch, (x_batch, y_batch) in enumerate(train_dataloader): # Loop ove batches
            # x_batch, y_batch = x_batch.to(device), y_batch.to(device) # do we need it ? may be already on device 
            optimizer.zero_grad() # technical - set gradients to zero, otherwise they will be accumulated         

            preds = model(x_batch)# Compute predictions only for batch samples 

            loss = criterion(preds, y_batch) # Compute loss function for batch predictions

            loss.backward() # Compute gradients
            optimizer.step() # Update NN weights using gradients

        # lr_sched is not used in original code     
        #if lr_sched is not None:
        #    lr_sched.step() # Step LR scheduler

        if (verbose >= 10 ) and (i_batch % 100 == 0)  :
            print(str_model_id,  f'Epoch: {epoch}, batch: {i_batch},  train loss on batch: {loss.item():12.5f} , time: {time.time() - t0:.1f} ' )
```

# Models predict function

**In [ ]:**

```python
def model_predict(model , XX,  model_config , str_model_id = '', verbose = 1000 ):
    
    if verbose >= 100:
        print('model_predict',  str_model_id,  model_config )

    if  'pMLP' in str(model_config['id']):
        Y_pred = model_predict_pytorch( model ,XX,  model_config , str_model_id, verbose )
    else:
        Y_pred = model.predict( XX ) 
    
    return Y_pred


def model_predict_pytorch( model ,XX,  model_config , str_model_id = '', verbose = 1000 ):
    
    t0_submit = time.time()
    XX = torch.tensor(XX, dtype=torch.float32).to(device)
    
    model.eval()
    with torch.no_grad():
        Y_pred = model(XX).cpu().numpy()
        
    if verbose >= 100: print(str_model_id,  f'Y_pred.shape: {Y_pred.shape}, type(Y_pred): {type(Y_pred)}, predict on submit time: {time.time() - t0_submit :.1f} ' )  

    return Y_pred
```

# CAFA5 metric (speed-upped version by sparse matrices)

Evaluation for CAFA 
https://github.com/BioComputingUP/CAFA-evaluator

Version updated to work on Kaggle and speed-upped by sparse matric usage 

Pay attention - that metric computation is very slow and RAM consuming - be careful ! 

It is quite technical - no need to go into details - just use as a blacbox.

https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241 - Anton Vakhrushev - correcting error in the initial code of the metric computation - please upvote

**In [ ]:**

```python
%%time

# Evaluation for CAFA 
# https://github.com/BioComputingUP/CAFA-evaluator

flag_correct_metric_computation_bug_found_by_Anton = True
# https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241 - Anton Vakhrushev - correcting error in the initial code of the metric computation - please upvote 


import numpy as np
import pandas as pd
import multiprocessing as mp
import copy
import logging

class Graph:
    """
    Ontology class. One ontology == one namespace
    DAG is the adjacence matrix (sparse) which represent a Directed Acyclic Graph where
    DAG(i,j) == 1 means that the go term i is_a (or is part_of) j
    Parents that are in a different namespace are discarded
    """
    def __init__(self, namespace, terms_dict, ia_dict=None, orphans=False):
        """
        terms_dict = {term: {name: , namespace: , def: , alt_id: , rel:}}
        """
        self.namespace = namespace
        self.dag = []  # [[], ...] terms (rows, axis 0) x parents (columns, axis 1)
        self.terms_dict = {}  # {term: {index: , name: , namespace: , def: }  used to assign term indexes in the gt
        self.terms_list = []  # [{id: term, name:, namespace: , def:, adg: [], children: []}, ...]
        self.idxs = None  # Number of terms
        self.order = None
        self.toi = None
        self.ia = None

        rel_list = []
        for self.idxs, (term_id, term) in enumerate(terms_dict.items()):
            rel_list.extend([[term_id, rel, term['namespace']] for rel in term['rel']])
            self.terms_list.append({'id': term_id, 'name': term['name'], 'namespace': namespace, 'def': term['def'],
                                 'adj': [], 'children': []})
            self.terms_dict[term_id] = {'index': self.idxs, 'name': term['name'], 'namespace': namespace, 'def': term['def']}
            for a_id in term['alt_id']:
                self.terms_dict[a_id] = copy.copy(self.terms_dict[term_id])
        self.idxs += 1

        self.dag = np.zeros((self.idxs, self.idxs), dtype='bool')

        # id1 term (row, axis 0), id2 parent (column, axis 1)
        for id1, id2, ns in rel_list:
            if self.terms_dict.get(id2):
                i = self.terms_dict[id1]['index']
                j = self.terms_dict[id2]['index']
                self.dag[i, j] = 1
                self.terms_list[i]['adj'].append(j)
                self.terms_list[j]['children'].append(i)
                logging.debug("i,j {},{} {},{}".format(i, j, id1, id2))
            else:
                logging.debug('Skipping branch to external namespace: {}'.format(id2))
        logging.debug("dag {}".format(self.dag))
        # Topological sorting
        self.top_sort()
        logging.debug("order sorted {}".format(self.order))

        if orphans:
            self.toi = np.arange(self.dag.shape[0])  # All terms, also those without parents
        else:
            self.toi = np.nonzero(self.dag.sum(axis=1) > 0)[0]  # Only terms with parents
        logging.debug("toi {}".format(self.toi))

        if ia_dict is not None:
            self.set_ia(ia_dict)

        return

    def top_sort(self):
        """
        Takes a sparse matrix representing a DAG and returns an array with nodes indexes in topological order
        https://en.wikipedia.org/wiki/Topological_sorting
        """
        indexes = []
        visited = 0
        (rows, cols) = self.dag.shape

        # create a vector containing the in-degree of each node
        in_degree = self.dag.sum(axis=0)
        # logging.debug("degree {}".format(in_degree))

        # find the nodes with in-degree 0 (leaves) and add them to the queue
        queue = np.nonzero(in_degree == 0)[0].tolist()
        # logging.debug("queue {}".format(queue))

        # for each element of the queue increment visits, add them to the list of ordered nodes
        # and decrease the in-degree of the neighbor nodes
        # and add them to the queue if they reach in-degree == 0
        while queue:
            visited += 1
            idx = queue.pop(0)
            indexes.append(idx)
            in_degree[idx] -= 1
            l = self.terms_list[idx]['adj']
            if len(l) > 0:
                for j in l:
                    in_degree[j] -= 1
                    if in_degree[j] == 0:
                        queue.append(j)

        # if visited is equal to the number of nodes in the graph then the sorting is complete
        # otherwise the graph can't be sorted with topological order
        if visited == rows:
            self.order = indexes
        else:
            raise Exception("The sparse matrix doesn't represent an acyclic graph")

    def set_ia(self, ia_dict):
        self.ia = np.zeros(self.idxs, dtype='float')
        for term_id in self.terms_dict:
            if ia_dict.get(term_id):
                self.ia[self.terms_dict[term_id]['index']] = ia_dict.get(term_id)
            else:
                logging.debug('Missing IA for term: {}'.format(term_id))
        # Convert inf to zero
        np.nan_to_num(self.ia, copy=False, nan=0, posinf=0, neginf=0)
        self.toi = np.nonzero(self.ia > 0)[0]


class Prediction:
    """
    The score matrix contains the scores given by the predictor for every node of the ontology
    """
    def __init__(self, ids, matrix, idx, namespace=None):
        self.ids = ids
        self.matrix = matrix  # scores
        self.next_idx = idx
        # self.n_pred_seq = idx + 1
        self.namespace = namespace

    def __str__(self):
        return "\n".join(["{}\t{}\t{}".format(index, self.matrix[index], self.namespace) for index, _id in enumerate(self.ids)])


class GroundTruth:
    def __init__(self, ids, matrix, namespace=None):
        self.ids = ids
        self.matrix = matrix
        self.namespace = namespace


def propagate(matrix, ont, order, mode='max'):
    """
    Update inplace the score matrix (proteins x terms) up to the root taking the max between children and parents
    """
    if matrix.shape[0] == 0:
        raise Exception("Empty matrix")

    deepest = np.where(np.sum(matrix[:, order], axis=0) > 0)[0][0]
    if deepest.size == 0:
        raise Exception("The matrix is empty")

    # Remove leaves
    order_ = np.delete(order, [range(0, deepest)])

    for i in order_:
        # Get direct children
        children = np.where(ont.dag[:, i] != 0)[0]
        if children.size > 0:
            cols = np.concatenate((children, [i]))
            if mode == 'max':
                matrix[:, i] = matrix[:, cols].max(axis=1)
            elif mode == 'fill':
                rows = np.where(matrix[:, i] == 0)[0]
                if rows.size:
                    idx = np.ix_(rows, cols)
                    if flag_correct_metric_computation_bug_found_by_Anton:
                        # Corrected way (see https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241 )
                        matrix[rows, i] = matrix[idx].max(axis=1) #  matrix[idx].max(axis=1)[0] # Correction: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241
                    else:
                        # Old way - not corrected
                        matrix[rows, i] = matrix[idx].max(axis=1)[0] # Correction: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241
                        
    return


def obo_parser(obo_file, valid_rel=("is_a", "part_of")):
    """
    Parse a OBO file and returns a list of ontologies, one for each namespace.
    Obsolete terms are excluded as well as external namespaces.
    """
    term_dict = {}
    term_id = None
    namespace = None
    name = None
    term_def = None
    alt_id = []
    rel = []
    obsolete = True
    with open(obo_file) as f:
        for line in f:
            line = line.strip().split(": ")
            if line and len(line) > 1:
                k = line[0]
                v = ": ".join(line[1:])
                if k == "id":
                    # Populate the dictionary with the previous entry
                    if term_id is not None and obsolete is False and namespace is not None:
                        term_dict.setdefault(namespace, {})[term_id] = {'name': name,
                                                                       'namespace': namespace,
                                                                       'def': term_def,
                                                                       'alt_id': alt_id,
                                                                       'rel': rel}
                    # Assign current term ID
                    term_id = v

                    # Reset optional fields
                    alt_id = []
                    rel = []
                    obsolete = False
                    namespace = None

                elif k == "alt_id":
                    alt_id.append(v)
                elif k == "name":
                    name = v
                elif k == "namespace" and v != 'external':
                    namespace = v
                elif k == "def":
                    term_def = v
                elif k == 'is_obsolete':
                    obsolete = True
                elif k == "is_a" and k in valid_rel:
                    s = v.split('!')[0].strip()
                    rel.append(s)
                elif k == "relationship" and v.startswith("part_of") and "part_of" in valid_rel:
                    s = v.split()[1].strip()
                    rel.append(s)

        # Last record
        if obsolete is False and namespace is not None:
            term_dict.setdefault(namespace, {})[term_id] = {'name': name,
                                                          'namespace': namespace,
                                                          'def': term_def,
                                                          'alt_id': alt_id,
                                                          'rel': rel}
    return term_dict


def gt_parser(gt_file, ontologies):
    """
    Parse ground truth file. Discard terms not included in the ontology.
    """
    gt_dict = {}
    with open(gt_file) as f:
        for line in f:
            line = line.strip().split()
            if line:
                p_id, term_id = line[:2]
                for ont in ontologies:
                    if term_id in ont.terms_dict:
                        gt_dict.setdefault(ont.namespace, {}).setdefault(p_id, []).append(term_id)
                        break

    gts = {}
    for ont in ontologies:
        if gt_dict.get(ont.namespace):
            matrix = np.zeros((len(gt_dict[ont.namespace]), ont.idxs), dtype='bool')
            ids = {}
            for i, p_id in enumerate(gt_dict[ont.namespace]):
                ids[p_id] = i
                for term_id in gt_dict[ont.namespace][p_id]:
                    matrix[i, ont.terms_dict[term_id]['index']] = 1
            propagate(matrix, ont, ont.order, mode='max')
            gts[ont.namespace] = GroundTruth(ids, matrix, ont.namespace)

    return gts


def pred_parser(f, ontologies, gts, prop_mode, max_terms=None):
    """
    Parse a prediction file and returns a list of prediction objects, one for each namespace.
    If a predicted is predicted multiple times for the same target, it stores the max.
    This is the slow step if the input file is huge, ca. 1 minute for 5GB input on SSD disk.
    """
    ids = {}
    matrix = {}
    ns_dict = {}  # {namespace: term}
    onts = {ont.namespace: ont for ont in ontologies}
    for ns in gts:
        matrix[ns] = np.zeros(gts[ns].matrix.shape, dtype='float')
        ids[ns] = {}
        for term in onts[ns].terms_dict:
            ns_dict[term] = ns

    for line in f:
        p_id, term_id, prob = line
        ns = ns_dict.get(term_id)
        if ns in gts and p_id in gts[ns].ids:
            i = gts[ns].ids[p_id]
            if max_terms is None or np.count_nonzero(matrix[ns][i]) <= max_terms:
                j = onts[ns].terms_dict.get(term_id)['index']
                ids[ns][p_id] = i
                matrix[ns][i, j] = max(matrix[ns][i, j], float(prob))

    predictions = []
    for ns in ids:
        if ids[ns]:
            propagate(matrix[ns], onts[ns], onts[ns].order, mode=prop_mode)
            predictions.append(Prediction(ids[ns], matrix[ns], len(ids[ns]), ns))

    if not predictions:
        raise Exception("Empty prediction, check format")

    return predictions


def ia_parser(file):
    ia_dict = {}
    with open(file) as f:
        for line in f:
            if line:
                term, ia = line.strip().split()
                ia_dict[term] = float(ia)
    return ia_dict

# Computes the root terms in the dag
def get_roots_idx(dag):
    return np.where(dag.sum(axis=1) == 0)[0]


# Computes the leaf terms in the dag
def get_leafs_idx(dag):
    return np.where(dag.sum(axis=0) == 0)[0]


# Return a mask for all the predictions (matrix) >= tau
def solidify_prediction(pred, tau):
    return pred >= tau


# computes the f metric for each precision and recall in the input arrays
def compute_f(pr, rc):
    n = 2 * pr * rc
    d = pr + rc
    return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d != 0)


def compute_s(ru, mi):
    return np.sqrt(ru**2 + mi**2)
    # return np.where(np.isnan(ru), mi, np.sqrt(ru + np.nan_to_num(mi)))

import time
from scipy.sparse import csr_matrix

def compute_metrics_(tau_arr, g, pred, toi, n_gt, wn_gt=None, ic_arr=None):

    verbose = 0;         

    if verbose >= 10:
        t0 = time.time()
    
    metrics = np.zeros((len(tau_arr), 7), dtype='float')  # cov, pr, rc, wpr, wrc, ru, mi

    if verbose >= 10:
        print('type(toi), toi', type(toi), toi )
    tmp = pred.matrix[:, toi]
    if verbose >= 10:
        print('type(tmp), tmp.shape', type(tmp), tmp.shape )
    p_s = csr_matrix(tmp )
    ic_arr_toi = ic_arr[toi]
    if verbose >= 10:
        print('type(ic_arr_toi), ic_arr_toi.shape', type(ic_arr_toi), ic_arr_toi.shape )

    
    g_s = csr_matrix( g )
    
    if verbose >= 10:
        print( 'csr_matrix done %.1f'%(time.time( ) - t0 ), 'p_s.shape, g_s.shape:', p_s.shape, g_s.shape )    


    
    for i, tau in enumerate(tau_arr):

#         p = solidify_prediction(pred_matrix_toi, tau)

#         # number of proteins with at least one term predicted with score >= tau
#         metrics[i, 0] = (p.sum(axis=1) > 0).sum()

#         # Terms subsets
#         intersection = np.logical_and(p, g)  # TP                                # SLOW PART !!!

#         # Subsets size
#         n_pred = p.sum(axis=1)
#         n_intersection = intersection.sum(axis=1)

#         # Precision, recall
#         metrics[i, 1] = np.divide(n_intersection, n_pred, out=np.zeros_like(n_intersection, dtype='float'),
#                                   where=n_pred > 0).sum()
#         metrics[i, 2] = np.divide(n_intersection, n_gt, out=np.zeros_like(n_gt, dtype='float'), where=n_gt > 0).sum()


        if verbose >= 100:
            t0 = time.time()
            print()
            print(i, tau, 'Start %.1f'%(time.time( ) - t0 ) )
        p = p_s > tau # solidify_prediction(p, tau)
        if verbose >= 100:
            print(i, tau, 'solidify done %.1f'%(time.time( ) - t0 ), 'p.shape:', p.shape,  )
#         p_s = csr_matrix(p)
#         print(i, tau, 'csr_matrix done %.1f'%(time.time( ) - t0 ), 'p.shape:', p.shape,  )
        
#         print(p.shape)
        # number of proteins with at least one term predicted with score >= tau
        metrics[i, 0] = (p.sum(axis=1) > 0).sum()

        # Terms subsets
#         intersection = np.logical_and(p, g)  # TP
        intersection = p.multiply( g_s)  # TP


        if ic_arr is not None:
            
            # Weighted precision, recall
            # wn_pred = (p * ic_arr_toi).sum(axis=1) # 
#             wn_pred = np.dot(p , ic_arr_toi)
            wn_pred = p.dot( ic_arr_toi)
            # wn_intersection = (intersection *ic_arr_toi).sum(axis=1)
#             wn_intersection = np.dot( intersection , ic_arr_toi )
            wn_intersection =  intersection.dot( ic_arr_toi )
            
            if verbose >= 100:
                print(i, tau, 'After w_pred wn_intersection  %.1f'%(time.time( ) - t0 ) )
            
            metrics[i, 3] = np.divide(wn_intersection, wn_pred, out=np.zeros( wn_intersection.shape, dtype='float'),
                                      where=wn_pred > 0).sum()
            metrics[i, 4] = np.divide(wn_intersection, wn_gt, out=np.zeros(wn_intersection.shape, dtype='float'),
                                      where=n_gt > 0).sum()
            if verbose >= 100:
                print(i, tau, 'After metrics 3,4   %.1f'%(time.time( ) - t0 ) )

#             # Terms subsets
#             remaining = np.logical_and(np.logical_not(p), g)  # FN --> not predicted but in the ground truth
#             mis = np.logical_and(p, np.logical_not(g))  # FP --> predicted but not in the ground truth

#             print(i, tau, 'After remining and miss  %.1f'%(time.time( ) - t0 ) )
            
#             # Misinformation, remaining uncertainty
#             metrics[i, 5] = (remaining * ic_arr_toi).sum(axis=1).sum()
#             metrics[i, 6] = (mis * ic_arr_toi).sum(axis=1).sum()

    return metrics


def compute_metrics(pred, gt, toi, tau_arr, ic_arr=None, n_cpu=0):
    """
    Takes the prediction and the ground truth and for each threshold in tau_arr
    calculates the confusion matrix and returns the coverage,
    precision, recall, remaining uncertainty and misinformation.
    Toi is the list of terms (indexes) to be considered
    """
    g = gt.matrix[:, toi]
    n_gt = g.sum(axis=1)
    wn_gt = None
    if ic_arr is not None:
        wn_gt = (g * ic_arr[toi]).sum(axis=1)

    # Parallelization
    if n_cpu == 0:
        n_cpu = mp.cpu_count()

    arg_lists = [[tau_arr, g, pred, toi, n_gt, wn_gt, ic_arr] for tau_arr in np.array_split(tau_arr, n_cpu)]
    if 0:
        # Original parallel way (# It does not work on Kaggle)
        arg_lists = [[tau_arr, g, pred, toi, n_gt, wn_gt, ic_arr] for tau_arr in np.array_split(tau_arr, n_cpu)]
        with mp.Pool(processes=n_cpu) as pool:
            metrics = np.concatenate(pool.starmap(compute_metrics_, arg_lists), axis=0)
    else: 
        # no-parallel: 
        metrics = compute_metrics_(tau_arr, g, pred, toi, n_gt, wn_gt, ic_arr )

    return pd.DataFrame(metrics, columns=["cov", "pr", "rc", "wpr", "wrc", "ru", "mi"])


def evaluate_prediction(prediction, gt, ontologies, tau_arr, normalization='cafa', n_cpu=0):
    dfs = []
    for p in prediction:
        ns = p.namespace
        ne = np.full(len(tau_arr), gt[ns].matrix.shape[0])

        ont = [o for o in ontologies if o.namespace == ns][0]

        # cov, pr, rc, wpr, wrc, ru, mi
        metrics = compute_metrics(p, gt[ns], ont.toi, tau_arr, ont.ia, n_cpu)

        for column in ["pr", "rc", "wpr", "wrc", "ru", "mi"]:
            if normalization == 'gt' or (column in ["rc", "wrc"] and normalization == 'cafa'):
                metrics[column] = np.divide(metrics[column], ne, out=np.zeros_like(metrics[column], dtype='float'), where=ne > 0)
            else:
                metrics[column] = np.divide(metrics[column], metrics["cov"], out=np.zeros_like(metrics[column], dtype='float'), where=metrics["cov"] > 0)

        metrics['ns'] = [ns] * len(tau_arr)
        metrics['tau'] = tau_arr
        metrics['cov'] = np.divide(metrics['cov'], ne, out=np.zeros_like(metrics['cov'], dtype='float'), where=ne > 0)
        metrics['f'] = compute_f(metrics['pr'], metrics['rc'])
        metrics['wf'] = compute_f(metrics['wpr'], metrics['wrc'])
        metrics['s'] = compute_s(metrics['ru'], metrics['mi'])

        dfs.append(metrics)

    return pd.concat(dfs)

# Tau array, used to compute metrics at different score thresholds
th_step = 0.01
tau_arr = np.arange(0.01, 1, th_step)
#Consider terms without parents, e.g. the root(s), in the evaluation
no_orphans = False
# Parse and set information accretion (optional)
ia_dict = ia_parser('/kaggle/input/cafa-5-protein-function-prediction/IA.txt')

# Parse the OBO file and creates a different graph for each namespace
ontologies = []
obo_file = '/kaggle/input/cafa-5-protein-function-prediction/Train/go-basic.obo'
for ns, terms_dict in obo_parser(obo_file).items():
    ontologies.append(Graph(ns, terms_dict, ia_dict, not no_orphans))
```

# Wrapper to call CAFA5 metric computation

Function to call CAFA5 metric computation from current notebook environment.

Pay attention - that metric computation is very slow and RAM consuming - be careful ! 

It is quite technical - no need to go into details - just use as a blacbox.

Thanks to Sergei Fironov https://www.kaggle.com/code/sergeifironov/validate-ridge  - please upvote his work.
We are based on his code. 

https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/420241 - Anton Vakhrushev - correcting error in the initial code of the metric computation - please upvote

**In [ ]:**

```python
%%time
import os.path

######################################################################################3
###############  Load trainTerms
######################################################################################3

print()
fn = '/kaggle/input/cafa-5-protein-function-prediction/Train/train_terms.tsv'
print(fn)
trainTerms = pd.read_csv(fn, sep="\t")
print(trainTerms.shape)
print('trainTerms memory_usage Mb:', trainTerms.memory_usage().sum()/1e6  )
display(trainTerms.head(3))

def get_F1_etc_scores_official_CAFA_evaluation( Y_pred, IX, cutoff_threshold_low = 0.01,    make_plots = True ,  verbose = 0 ): 
    '''
    Computation of F1-weighted scores are called here. 
    Here we prepare Y_pred, Y in format required by functions provided by organizers - see github: https://github.com/BioComputingUP/CAFA-evaluator
    Y_pred  -  predictions
    IX  - indices selecting part which correspond to Y_pred in full Y 
    Params:
    cutoff_threshold_low - predictions lower (strictly) will be dropped (effectively set to zero)
        (!) higher cutoff_threshold_low will improve  both RAM/speed. For most models 0.1 is Okay, and even 0.18. Consider using 0.1-0.15.   
    make_plots = True  - create plots of  F1,precision,recall (weighted) depending on threshold  
    verbose = 0
    
    Function uses external variables: 
    trainTerms - training labels provided by orgs: /kaggle/input/cafa-5-protein-function-prediction/Train/train_terms.tsv
    vec_train_protein_ids - ids of the proteins in the current train - should correspond to "X" - features 
    ontologies - data from: /kaggle/input/cafa-5-protein-function-prediction/Train/go-basic.obo
    tau_arr - array of thresholds 
    
    Note: pay attention - Y_true is NOT an input argument. (Unusual for metric computation). 
    We will create Y_true here from "trainTerms" cutting only those proteins which correspond to Y_pred indexes "IX".
    Thus it is highly important pass here the correct "IX" i.e. corresponding to Y_pred, otherwise results will not be correct
    '''

    t00 = time.time()
    if verbose >= 100:
        print('Scoring starts. n_samples:', len(IX) )

    ##########################################################################################
    # Prepare "ground truth" - "gt" terms(labels) in required format  
    ##########################################################################################

    # First save to file, because function "gt_parser" works with files as input 
    # Only part corresponding to providex indices IX will be generated 
    t0 = time.time()
    trainTerms[ trainTerms.EntryID.isin(vec_train_protein_ids[IX]) ].to_csv('valid.tsv', sep='\t', index=False) # Wall time: 4.11 s  for 28k samples
    if verbose >= 1000:
        print('save valid.csv %.1f'%(time.time() - t0 )) 

    # Prepare "gt" labels 
    t0 = time.time()
    gt = gt_parser('valid.tsv', ontologies) # Wall time: 1min 22s  for 28k samples
    if verbose >= 100:
        print('gt_parser %.1f'%(time.time() - t0 ))

    ##########################################################################################
    # prepare predicitons as list of triples - (protein, term(label), prediction) 
    ##########################################################################################

    t0 = time.time()
    vec_train_protein_ids_loc = vec_train_protein_ids[IX]
    preds = []
    for i in range(len(vec_train_protein_ids_loc)):
        for j in range(len(labels_to_consider)):
            if Y_pred[i,j] >= cutoff_threshold_low:
                preds.append((vec_train_protein_ids_loc[i], 
                              labels_to_consider[j],
                              Y_pred[i,j]                        ))
    if verbose >= 1000:            
        print('create preds %.1f'%(time.time() - t0 ))       

    ##########################################################################################
    # Parse predictions - propagation happens here  
    ##########################################################################################
    t0 = time.time()
    preds = pred_parser(preds, ontologies, gt, prop_mode='fill', max_terms=500) # 
    if verbose >= 1000:            
        print('pred_parser %.1f'%(time.time() - t0 ), 'len(preds)', len(preds) )            

    gc.collect()

    ##########################################################################################
    # Main scores calculations happends here: 
    ##########################################################################################
    # %%time
    t0 = time.time()
    df_metrics = evaluate_prediction(preds, gt, ontologies, tau_arr, n_cpu=1) # Wall time: 37.7 s for 28k samples
    if verbose >= 1000:            
        print('evaluate_prediction %.1f'%(time.time() - t0 ), 'got df_metrics with shape:', df_metrics.shape )            
    if verbose >= 10000:            
        display( df_metrics.head(2) )

        
    ##########################################################################################
    # Comptutations finished. Below are optional plots, output preparartions etc.  
    ##########################################################################################
    
    ##########################################################################################
    ##########################################################################################
    ##########################################################################################
    ##########################################################################################
    ##########################################################################################
    
    
    if verbose >= 100:
        _t = df_metrics.groupby('ns').agg({'wf':'max'})
        display( _t )
        print( _t.mean() ) 

    if verbose >= 100:
        print('F1-scoring finished. %.1f secs passed'%(time.time() - t00 ))

    # %%time
    if make_plots:
        try:
            list_uv = list(df_metrics['ns'].unique() )
            #print(list_uv)
            fig = plt.figure(figsize = (20,4))
            i0 = 0;
            for  col in  ['wf', 'wpr', 'wrc' ] :
                i0+=1
    #             print(i0,col)
                fig.add_subplot(1,3,i0)

                for uv in list_uv:
                    mask = df_metrics['ns'] == uv
                    v = df_metrics[mask][col]
                    plt.plot(v.values, label = uv)
                plt.title(col, fontsize  = 20)
                plt.legend()
                plt.grid()
            plt.show()        
        except:
            print('Exception in plot')
    
    ########################################################################################
    # Prepare output of scores : 
    ########################################################################################
    _t = {'cellular_component':'CCO', 'biological_process':'BPO','molecular_function':'MFO'}
    dict_scores_etc = {}
    df_s = df_metrics.groupby('ns').agg({'wf':'max'})
    dict_scores_etc['F1w'] = np.round( df_s.mean().iloc[0], 6) 
    for k in _t:
        k2 = _t[k]
        # print(k,dict_scores_etc )
        if k in  df_s.index:
            dict_scores_etc['F1 '+ k2 ] = np.round( df_s.loc[k].iat[0], 6) 
        else:
            dict_scores_etc['F1 '+ k2 ] = 0

    ########################################################################################
    # Prepare output of thresholds : 
    ########################################################################################
    for k in _t:
        k2 = _t[k]
        m = df_metrics['ns'] == k
        if m.sum()>0:
            IX = df_metrics[m]['wf'].argmax()
            thres_optimal = df_metrics[m]['tau'].iat[IX]
            dict_scores_etc['thres '+ k2 ] = thres_optimal
        else:
            dict_scores_etc['thres '+ k2 ] = 0
            
    dict_scores_etc['F-Scores Time'] = np.round( time.time() - t00   ,1)         
    if verbose >= 100:
        print('Scores: ', dict_scores_etc)        

    if os.path.isfile('valid.tsv') :
        os.remove('valid.tsv')
        
    return  dict_scores_etc
```

# Auxilliary functions compute/save scores, etc

**In [ ]:**

```python
%%time
import time 
import gc

def update_modeling_stat( df_stat, Y_pred,  Y,  flag_compute_cafa_f1 = False ,  str_model_id = '',  dict_optional_info = {}, verbose = 0):
    '''
    Compute/store/save scores/metrics/statistics on modelling.
    '''
    if verbose >= 100:
        print('Scoring starts')          

    list_folds_ix =  np.sort(list ( set(folds))  )                
    for ix_fold  in  list_folds_ix[:n_folds_to_process]:
        t0 = time.time()
        IX_df_stat = len(df_stat)+1
        mask_fold = folds == ix_fold
        IX_loc = np.where(mask_fold >  0)[0]; 
        df_stat.loc[IX_df_stat,'Model'] = str_model_id
        df_stat.loc[IX_df_stat,'Fold'] = ix_fold

        #from torchmetrics import AUROC as torch_AUCROC
        #torch_auroc = torch_AUCROC(task = 'binary')
#             s = torch_auroc(Y_pred,  Y) # auroc between flattened arguments 
#             df_stat.loc[IX_df_stat, 'AUC'] = np.round( s.item(),5)
        from sklearn.metrics import roc_auc_score
        s = roc_auc_score(Y[IX_loc,:].ravel(), Y_pred[IX_loc,:].ravel() )
        df_stat.loc[IX_df_stat, 'AUC'] = np.round( s,5)

        
        ####################################################################
        #### Call CAFA-F1 computation - slow and RAM consuming - be careful 
        ####################################################################
        if flag_compute_cafa_f1:
            IX_for_cafa_f1 = IX_loc
            if str(mode_downsample_validation_for_cafa_f1).startswith('top_'):
                nn = int(mode_downsample_validation_for_cafa_f1.split('_')[1]) # 'top_300'
                IX_for_cafa_f1 = IX_loc[:nn]
            elif str(mode_downsample_validation_for_cafa_f1).startswith('random_'):
                nn = int(mode_downsample_validation_for_cafa_f1.split('_')[1]) # 'top_300'
                IX_for_cafa_f1 = np.random.permutation(IX_loc)[:nn]
            dict_scores_etc = get_F1_etc_scores_official_CAFA_evaluation( Y_pred[IX_for_cafa_f1,:], IX_for_cafa_f1,  cutoff_threshold_low = cutoff_threshold_low ,
                                                                         make_plots = True ,  verbose = 10000 )
            for k in dict_scores_etc:
                df_stat.loc[IX_df_stat,k] = dict_scores_etc[k]

            for t in [0.2, 0.3,0.4,0.5]:
                _c = (Y_pred >= t).ravel().sum()
                df_stat.loc[IX_df_stat,'GE%.1f per prot'%(t)] = np.round(_c/Y.shape[0])
        
            log_available_ram(f'CAFA-F1 scoring fold {ix_fold} finished. Model {str_model_id}')
        
        df_stat.loc[IX_df_stat, 'n_targets'] = Y.shape[1]
        df_stat.loc[IX_df_stat, 'n_samples Val'] = Y.shape[0]       
        df_stat.loc[IX_df_stat, 'n_features'] = X.shape[1]
        df_stat.loc[IX_df_stat, 'Time scoring'] = np.round(time.time() - t0, 1 )    
        for k in dict_optional_info:
            val = dict_optional_info[k]
            df_stat.loc[IX_df_stat, k] = val   
        
        try:
            df_stat.loc[IX_df_stat, 'Features'] = str( list_features_id )    
            df_stat.loc[IX_df_stat, 'Model Features'] = str_model_id.split(' ')[-1] + ' ' + str( list_features_id )
            
        except:
            pass
        
        
        torch.cuda.empty_cache()
        gc.collect()
        df_stat.to_csv('df_stat.csv')     
        
        
    if verbose > 0:
        display(df_stat.tail(n_folds_to_process))
        print('Scoring finished. Seconds passed:  %.1f'%(time.time() - t0)  )

    return df_stat
```

**In [ ]:**

```python
print('%.1f seconds passed total '%(time.time()-t0start) )
```

# Train the model

**In [ ]:**

```python
%%time
import gc 
import time 
import datetime
# current_datetime = datetime.datetime.now();  print("Current datetime:", current_datetime)
log_available_ram('Before modeling')
```

**In [ ]:**

```python
%%time
######################### Params ##################################################3

if 0: # Code updated - now most params are specified for each model or in the top section "Key params" 
    mode_submit = True 
verbose = 0


######################### Output ##################################################
df_stat = pd.DataFrame()

if (mode_submit is not None) and ( mode_submit != False ):
    Y_submit = np.zeros( (141865, Y.shape[1] )  , dtype = np.float16 )  # Predictions for submission will be stored here 
    # Results from all models and all folds will be blended 
    print('Y_submit mbytes:', Y_submit.nbytes/1024/1024)
cnt_blend_submit = 0 ;  

if  flag_compute_oof_predictions:
    Y_pred_oof_blend  = np.zeros( ( Y.shape )  , dtype = np.float16 )
    print('Y_pred_oof_blend mbytes:', Y_pred_oof_blend.nbytes/1024/1024)
cnt_blend_oof = -1;


########################## Preparations ###########################################
log_available_ram('Right before modeling')

if flag_compute_stat_for_each_model:  # Predictions OOF for each particular model - will be rewritten for each modelling 
    Y_pred_oof = np.zeros( ( Y.shape )  , dtype = np.float16 )
    print('Y_pred_oof mbytes:', Y_pred_oof.nbytes/1024/1024)

i_model = -1 # 
i_config = -1 # conter for configurations 
i_config_processed = -1
t0modeling = time.time()
list_folds_ix =  np.sort(list ( set(folds))  )
print(); print('Start training models',datetime.datetime.now()) ; print()
########################## Main modelling  ###########################################
for main_config_model_feature_etc  in list_main_config_model_feature_etc:
    i_config += 1 
    model_config = main_config_model_feature_etc['model']
    if ('Keras' in model_config.keys() ) and ( model_config['Keras'] ): continue   # Keras models will be processed in the next cell - RAM leak problem
    i_config_processed += 1
    if 'list_features_id' in main_config_model_feature_etc.keys():
        print()
        X,vec_train_protein_ids,X_submit,  submit_protein_ids = get_features(main_config_model_feature_etc['list_features_id'], verbose = 100)
        gc.collect()
        log_available_ram(f"New features loaded:  {str(main_config_model_feature_etc['list_features_id'])}" )  
        print()
        
    mode_downsample_train = model_config.get('mode_downsample_train', mode_downsample_train_default)
    
    n_selfblend = model_config.get( 'n_selfblend' , 1)
    if verbose >= 100:
        print(); print('Starting model_config:', model_config, f'time from start: {(time.time() - t0modeling ):.1f}' )
    for i_selfblend in range( n_selfblend ): # train-predict same model several times and blend predictions - especially useful for NN, but do not fix random seed (!)
        i_model += 1 # Models count
        t0one_model_all_folds = time.time()
        for ix_fold  in  list_folds_ix[:n_folds_to_process]:
        
            model, str_model_id = get_model(model_config)
            str_model_id_pure_save =  str_model_id
            str_model_id = str( i_model) + ' ' + str_model_id
            if n_selfblend > 1:  str_model_id += ' ' + str( i_selfblend )

            ##################### Prepare train data ###################################################
            mask_fold = folds == ix_fold
            IX_train = np.where(mask_fold ==  0)[0]; 
            # IX_train = [ix for ix in IX_train if ix in  set_allowed_train_indexes]
            IX_train = get_downsampled_IX_train(IX_train, mode_downsample_train )
            X_train = X[IX_train,:]; Y_train = Y[IX_train,:]

            if verbose >= 10:
                print(f'fold {ix_fold}, model: {str_model_id},  X_train.shape: {X_train.shape}, Y_train.shape: {Y_train.shape}, time: { (time.time() - t0modeling):12.1f} ')
                print('X_train Mbytes:', X_train.nbytes/1024/1024, 'Y_train Mbytes:', Y_train.nbytes/1024/1024,  )
            ##################### Call train model ###################################################
            t0 = time.time()
            model_fit(model , X_train, Y_train, model_config , str_model_id, verbose = 0 )   
            time_fit = time.time() - t0
            if verbose >= 1000:
                print(f'time_fit {time_fit:.1f}' ) 
            del X_train, Y_train
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After Model fit. ix_fold {ix_fold}, i_selfblend, {i_selfblend}, {str_model_id}')
            
            ##################### Compute predictions for submission and blend with the previous one ###################################################
            if  mode_submit : 
                t0 = time.time()
                Y_submit = (Y_submit * cnt_blend_submit  + model_predict(model , X_submit,  model_config , str_model_id , verbose = 0 ) )/ (cnt_blend_submit + 1);  # Average predictions from different folds/models
                cnt_blend_submit += 1 
                time_pred_submit = time.time() - t0
                torch.cuda.empty_cache()
                gc.collect()

            #flag_compute_oof_predictions = True                 
            if  flag_compute_oof_predictions:
                t0 = time.time()
                IX_val = np.where(mask_fold > 0 )[0]; 
                X_val = X[IX_val,:];#  Y_val = Y[IX_val,:]
                Y_pred_val = model_predict(model , X_val,  model_config , str_model_id , verbose = 0 )
                time_pred_val = time.time() - t0
                if verbose >= 10000:
                    print('Y_pred_val.shape', Y_pred_val.shape, f'time_pred_val {time_pred_val:.1f}')
                    
                if ix_fold == 0: cnt_blend_oof += 1 
                Y_pred_oof_blend[IX_val,:] = (Y_pred_oof_blend[IX_val,:] * cnt_blend_oof  + Y_pred_val )/ (cnt_blend_oof + 1); 
            
                if  flag_compute_stat_for_each_model:
                    Y_pred_oof[IX_val,:] = (Y_pred_val ) 
                    
                del X_val, Y_pred_val                    
                torch.cuda.empty_cache()
                gc.collect()
                
            del model 
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'At fold end. Model {str_model_id}, i_selfblend {i_selfblend}, fold {ix_fold} ')

        time_one_model = np.round( time.time() - t0one_model_all_folds )
        if flag_compute_stat_for_each_model and flag_compute_oof_predictions: 
            update_modeling_stat(df_stat, Y_pred_oof,  Y, flag_compute_cafa_f1 = flag_compute_cafa_f1_for_each_model , 
                                 str_model_id = str_model_id, dict_optional_info = {'Time': time_one_model , 'i_selfblend':i_selfblend,
                                'ModelID Pure':str_model_id_pure_save, 'i_config':i_config}, verbose = 0)
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After OOF-Stat Calculation. Model {str_model_id}, i_selfblend {i_selfblend}' )
            
        if flag_compute_each_blend_stat and flag_compute_oof_predictions:
            update_modeling_stat(df_stat, Y_pred_oof_blend,  Y, flag_compute_cafa_f1 = flag_compute_cafa_f1_for_each_blend , 
                                 str_model_id = str(cnt_blend_oof )+ ' Blend'+ ' ' +str_model_id, dict_optional_info = {'Time': time_one_model, 
                                        'Blend': cnt_blend_oof , 'i_selfblend':i_selfblend}, verbose = 0)
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After Blend-Stat Calculation. Model {str_model_id}, i_selfblend {i_selfblend}' )
                
if (i_config_processed >= 0) and flag_save_numpy_Y_pred_oof_blend and flag_compute_oof_predictions:
    t0 = time.time()
    fn = 'Y_pred_oof_blend.npy'
    np.save(fn,Y_pred_oof_blend)
    print(f'File {fn} saved. Y_pred_oof_blend.shape: {Y_pred_oof_blend.shape}. Time: {(time.time()-t0):.1f}')
    t0 = time.time()
    fn = 'Y_labels.npy'
    np.save(fn,Y_labels)
    print(f'File {fn} saved. Time: {(time.time()-t0):.1f}')

if (i_config_processed >= 0) and flag_save_numpy_Y_submit and mode_submit:
    t0 = time.time()
    fn = 'Y_submit.npy'
    np.save(fn,Y_submit)
    print(f'File {fn} saved. Y_submit.shape: {Y_submit.shape}. Time: {(time.time()-t0):.1f}')
    t0 = time.time()
    fn = 'Y_labels.npy'
    np.save(fn,Y_labels)
    print(f'File {fn} saved. Time: {(time.time()-t0):.1f}')


display(df_stat)
```

**In [ ]:**

```python

```

**In [ ]:**

```python
print('%.1f seconds passed total '%(time.time()-t0start) )
log_available_ram('After Modelling 1 Finished')
```

## Modeling specific to Keras models

Keras models leak RAM in the code above - so here we try to create a specific  code 
for modelling with Keras 

The cell below is almost same as the one above, but we simplify things specifically to Keras models setup

That is not intended technical modifaction - if we will find the ways to avoid memory leak in Keras models will return to uniform code as in the previous cell.

**In [ ]:**

```python
%%time
######################### Params ##################################################3

verbose = 1000

######################### Output ##################################################

########################## Preparations ###########################################
log_available_ram('Right before Keras modeling')


i_config_keras = -1
t0modeling = time.time()
list_folds_ix =  np.sort(list ( set(folds))  )
print(); print('Start training Keras models',datetime.datetime.now()) ; print()
########################## Main modelling  ###########################################
for main_config_model_feature_etc  in list_main_config_model_feature_etc:
    model_config = main_config_model_feature_etc['model']
    if 'Keras' not in model_config.keys(): continue  
    if  model_config['Keras'] == False : continue 
    i_config_processed += 1
    i_config_keras += 1
    if 'list_features_id' in main_config_model_feature_etc.keys():
        print()
        X,vec_train_protein_ids,X_submit,  submit_protein_ids = get_features(main_config_model_feature_etc['list_features_id'], verbose = 100)
        gc.collect()
        log_available_ram(f"New features loaded:  {str(main_config_model_feature_etc['list_features_id'])}" )  
        print()
    
    mode_downsample_train = model_config.get('mode_downsample_train', mode_downsample_train_default)
        
    n_selfblend = model_config.get( 'n_selfblend' , 1)
    if verbose >= 100:
        print(); print('Starting model_config:', model_config, f'time from start: {(time.time() - t0modeling ):.1f}' )
    for i_selfblend in range( n_selfblend ): # train-predict same model several times and blend predictions - especially useful for NN, but do not fix random seed (!)
        i_model += 1 # Models count
        t0one_model_all_folds = time.time()
        for ix_fold  in  list_folds_ix[:n_folds_to_process]:
            if verbose >= 10: 
                print('---------------------------------------------- Fold', ix_fold, '----------------------------------------------')
                
            model, str_model_id = get_model(model_config)
            str_model_id_pure_save = str_model_id
            log_available_ram(f'After Keras model init. ix_fold {ix_fold}, n_selfblend, {n_selfblend}, {str_model_id}')
            str_model_id = str( i_model) + ' ' + str_model_id
            if n_selfblend > 1:  str_model_id += ' ' + str( i_selfblend )
                
            ##################### Prepare train data ###################################################
            mask_fold = folds == ix_fold
            IX_train = np.where(mask_fold ==  0)[0]; 
            # IX_train = [ix for ix in IX_train if ix in  set_allowed_train_indexes]
            IX_train = get_downsampled_IX_train(IX_train, mode_downsample_train )

            #X_train = X[IX_train,:]; Y_train = Y[IX_train,:]
            log_available_ram(f'After setting X_train. ix_fold {ix_fold}, n_selfblend, {n_selfblend}, {str_model_id}')

            if verbose >= 10:
                print(f'fold {ix_fold}, model: {str_model_id},  X_train.shape: {X[IX_train,:].shape}, Y_train.shape: {Y[IX_train,:].shape}, time: { (time.time() - t0modeling):12.1f} ')

            ##################### Call train model ###################################################
            t0 = time.time()
            #model_fit(model , X_train, Y_train, model_config , str_model_id, verbose = 0 )   
            epochs = model_config.get( 'epochs' , 15)
            batch_size = model_config.get( 'batch_size' , 128 )
            model.fit( X[IX_train,:], Y[IX_train,:] ,epochs = epochs,   batch_size = batch_size, verbose = 0  )
            time_fit = time.time() - t0
            if verbose >= 1000:
                print(f'time_fit {time_fit:.1f}' ) 
            #del X_train, Y_train
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After Model fit. ix_fold {ix_fold}, i_selfblend, {i_selfblend}, {str_model_id}')
            
            ##################### Compute predictions for submission and blend with the previous one ###################################################
            if  mode_submit : 
                t0 = time.time()
                Y_submit = (Y_submit * cnt_blend_submit  + model_predict(model , X_submit,  model_config , str_model_id , verbose = 0 ) )/ (cnt_blend_submit + 1);  # Average predictions from different folds/models
                cnt_blend_submit += 1 
                time_pred_submit = time.time() - t0
                torch.cuda.empty_cache()
                gc.collect()
                log_available_ram(f'After Predict on submit. ix_fold {ix_fold}, i_selfblend, {i_selfblend}, {str_model_id}')
                
            #flag_compute_oof_predictions = True                 
            if  flag_compute_oof_predictions:
                t0 = time.time()
                IX_val = np.where(mask_fold > 0 )[0]; 
                #X_val = X[IX_val,:];#  Y_val = Y[IX_val,:]
                Y_pred_val = model_predict(model , X[IX_val,:],  model_config , str_model_id , verbose = 0 )
                time_pred_val = time.time() - t0
                if verbose >= 10000:
                    print('Y_pred_val.shape', Y_pred_val.shape, f'time_pred_val {time_pred_val:.1f}')
                if ix_fold == 0: cnt_blend_oof += 1 
                Y_pred_oof_blend[IX_val,:] = (Y_pred_oof_blend[IX_val,:] * cnt_blend_oof  + Y_pred_val )/ (cnt_blend_oof + 1); 
            
                if  flag_compute_stat_for_each_model:
                    Y_pred_oof[IX_val,:] = (Y_pred_val ) 
                    
                del  Y_pred_val                    
                torch.cuda.empty_cache()
                gc.collect()
                log_available_ram(f'After Predict on OOF. ix_fold {ix_fold}, i_selfblend, {i_selfblend}, {str_model_id}')
            
            keras.backend.clear_session()
            del model
            gc.collect()
            keras.backend.clear_session()
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'At fold end. Model {str_model_id}, i_selfblend {i_selfblend}, fold {ix_fold} ')

        time_one_model = np.round( time.time() - t0one_model_all_folds )
        if flag_compute_stat_for_each_model and flag_compute_oof_predictions: 
            update_modeling_stat(df_stat, Y_pred_oof,  Y, flag_compute_cafa_f1 = flag_compute_cafa_f1_for_each_model , 
                 str_model_id = str_model_id, dict_optional_info = {'Time': time_one_model, 
                'i_selfblend':i_selfblend, 'ModelID Pure':str_model_id_pure_save, 'i_config':i_config }, verbose = 0)
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After OOF-Stat Calculation. Model {str_model_id}, i_selfblend {i_selfblend}' )
            
        if flag_compute_each_blend_stat and flag_compute_oof_predictions:
            update_modeling_stat(df_stat, Y_pred_oof_blend,  Y, flag_compute_cafa_f1 = flag_compute_cafa_f1_for_each_blend , 
                                 str_model_id = str(cnt_blend_oof )+ ' Blend'+ ' ' +str_model_id, dict_optional_info = {'Time': time_one_model, 
                                'Blend': cnt_blend_oof, 'i_selfblend':i_selfblend}, verbose = 0)
            torch.cuda.empty_cache()
            gc.collect()
            log_available_ram(f'After Blend-Stat Calculation. Model {str_model_id}, i_selfblend {i_selfblend}' )
                
if  (i_config_keras >= 0) and (i_config_processed >= 0) and  flag_save_numpy_Y_pred_oof_blend and flag_compute_oof_predictions:
    t0 = time.time()
    fn = 'Y_pred_oof_blend.npy'
    np.save(fn,Y_pred_oof_blend)
    print(f'File {fn} saved. Y_pred_oof_blend.shape: {Y_pred_oof_blend.shape}. Time: {(time.time()-t0):.1f}')
    t0 = time.time()
    fn = 'Y_labels.npy'
    np.save(fn,Y_labels)
    print(f'File {fn} saved. Time: {(time.time()-t0):.1f}')

if  (i_config_keras >= 0) and (i_config_processed >= 0) and  flag_save_numpy_Y_submit and mode_submit:
    t0 = time.time()
    fn = 'Y_submit.npy'
    np.save(fn,Y_submit)
    print(f'File {fn} saved. Y_submit.shape: {Y_submit.shape}. Time: {(time.time()-t0):.1f}')
    t0 = time.time()
    fn = 'Y_labels.npy'
    np.save(fn,Y_labels)
    print(f'File {fn} saved. Time: {(time.time()-t0):.1f}')
    log_available_ram(f'After Save Y_submit' )


display(df_stat)
```

**In [ ]:**

```python
if flag_compute_stat_for_each_model: 
    del Y_pred_oof
    
torch.cuda.empty_cache()    
gc.collect()

log_available_ram('After Modelling Keras Finished')
```

# Compute metrics for the final blend

**In [ ]:**

```python
%%time
if  (i_config_processed >= 0) and  flag_compute_final_model_stat and  flag_compute_oof_predictions:  
    #time_one_model = np.round( time.time() - t0one_model_all_folds )
    update_modeling_stat(df_stat, Y_pred_oof_blend,  Y, flag_compute_cafa_f1 = True , str_model_id= 'Final Blend', dict_optional_info = { }, verbose = 0)
    gc.collect()
    log_available_ram('After Final Stat Calculation')
            
display(df_stat)
```

**In [ ]:**

```python

torch.cuda.empty_cache()    
gc.collect()

log_available_ram('After Final stat computation')
```

# Show/plot modelling results

**In [ ]:**

```python
%%time
if len(df_stat) > 1:
    if ('AUC' in df_stat.columns) and ( 'F1w' in df_stat.columns ):
        print(); print('Pearson correlations:')
        display( df_stat[['AUC','F1w']].corr() )

        print(); print('Spearman correlations:')
        display( df_stat[['AUC','F1w']].corr(method = 'spearman') )
```

**In [ ]:**

```python
print(df_stat.shape)
display( df_stat )
# if 'F1w' in df_stat.columns:
#     print('Top Sorted by F1w')
#     display( df_stat.sort_values('F1w', ascending = False).head(10) )    
# if 'AUC' in df_stat.columns:
#     print('Top Sorted by AUC')
#     display( df_stat.sort_values('AUC', ascending = False).head(10) )
```

## Plots in particular Fold-averaged

**In [ ]:**

```python
%%time
if len(df_stat) > 0:
    print('Fold averaged')
    df_stat = df_stat.copy()
    df_stat['RankTmp'] = range(len(df_stat))
    if 'Model' in df_stat.columns:
        d = df_stat.groupby('Model').mean()
        d = d.sort_values('RankTmp') # Make sure ordering is the same as in the intial df_stat
        for col2 in ['F1w', 'AUC']:
            if  (col2 not in df_stat.columns ): continue 
            print(col2, 'top  data:', )
            display( d.sort_values(col2, ascending = False).head(10) )
            plt.figure(figsize = (20,5) )
            plt.suptitle(col2 + ' Fold averaged', fontsize = 20 )

            plt.subplot(1,2,1)
            m = ['Blend' not in t for t in d.index ]
            plt.plot(d[col2][m],'*-')
            plt.title('Models (no blend)', fontsize = 20)
            plt.grid()# b='on')
            plt.xticks(rotation=90)

            plt.subplot(1,2,2)
            m = ['Blend' in t for t in d.index ]
            plt.plot(d[col2][m],'*-')
            plt.title('Blend', fontsize = 20)
            plt.grid()# b='on')
            plt.xticks(rotation=90)

            plt.show()    

            d.sort_values(col2, ascending = False).to_csv(col2+'_sorted_fold_averaged.csv' )

        print()
        print('Output top and tail sorted data')    
        for col2 in ['F1w', 'AUC']:
            if  (col2 not in df_stat.columns ): continue 
            print(col2, 'top 50  data:', )
            display( d.sort_values(col2, ascending = False).head(50) )
            print(col2, 'Tail 50  data:', )
            display( d.sort_values(col2, ascending = False).tail(50) )
            print(); print(); print(); print(); print(); print();
```

## Grouping by model type and averageing (i.e. self-blend will be averaged)

**In [ ]:**

```python
%%time
if len(df_stat) > 0:
    print('Group for each model type')
    print('Beware of possible grouping models on different input features - which may not be desirable - if so look on i_config grouping - below')
    print('If all models on the same data - not at problem at all')
    df_stat['RankTmp'] = range(len(df_stat))
    if 'ModelID Pure' in df_stat.columns:
        d = df_stat.groupby('ModelID Pure').mean()
        d = d.sort_values('RankTmp') # Make sure ordering is the same as in the intial df_stat
        for col2 in ['F1w', 'AUC']:
            if  (col2 not in df_stat.columns ): continue 
            print(col2, 'top  data:', )
            display( d.sort_values(col2, ascending = False).head(10) )
            plt.figure(figsize = (20,5) )
            plt.suptitle(col2 + ' Fold averaged', fontsize = 20 )

            plt.subplot(1,2,1)
            m = ['Blend' not in t for t in d.index ]
            plt.plot(d[col2][m],'*-')
            plt.title('Models (no blend)', fontsize = 20)
            plt.grid()# b='on')
            plt.xticks(rotation=90)

    #         plt.subplot(1,2,2)
    #         m = ['Blend' in t for t in d.index ]
    #         plt.plot(d[col2][m],'*-')
    #         plt.title('Blend', fontsize = 20)
    #         plt.grid()# b='on')
    #         plt.xticks(rotation=90)

            plt.show()    

            d.sort_values(col2, ascending = False).to_csv(col2+'_sorted_groupped_by_model_type.csv' )

        print()
        print('Output top and tail sorted data')    
        for col2 in ['F1w', 'AUC']:
            if  (col2 not in df_stat.columns ): continue 
            print(col2, 'top 50  data:', )
            display( d.sort_values(col2, ascending = False).head(50) )
            print(col2, 'Tail 50  data:', )
            display( d.sort_values(col2, ascending = False).tail(50) )
            print(); print(); print(); print(); print(); print();
```

## Grouping by i_cofing (all self-blends will be averaged) , different features will be preserved

by the naming will disapped in groupped dataset - may be will update it later

**In [ ]:**

```python
%%time
print('Group for each i_config')
df_stat = df_stat.copy()
df_stat['RankTmp'] = range(len(df_stat))
if 'i_config' in df_stat.columns:
    d = df_stat.groupby('i_config').mean()
    d = d.sort_values('RankTmp') # Make sure ordering is the same as in the intial df_stat
    for col2 in ['F1w', 'AUC']:
        if  (col2 not in df_stat.columns ): continue 
        print(col2, 'top  data:', )
        display( d.sort_values(col2, ascending = False).head(10) )
        plt.figure(figsize = (20,5) )
        plt.suptitle(col2 + ' Fold averaged', fontsize = 20 )

        plt.subplot(1,2,1)
        m = np.ones( len(d) ).astype(bool) # ['Blend' not in t for t in d.index ]
        plt.plot(d[col2][m],'*-')
        plt.title('Models (no blend)', fontsize = 20)
        plt.grid()# b='on')
        plt.xticks(rotation=90)

#         plt.subplot(1,2,2)
#         m = ['Blend' in t for t in d.index ]
#         plt.plot(d[col2][m],'*-')
#         plt.title('Blend', fontsize = 20)
#         plt.grid()# b='on')
#         plt.xticks(rotation=90)

        plt.show()    

        d.sort_values(col2, ascending = False).to_csv(col2+'_sorted_groupped_by_i_config.csv' )

    print()
    print('Output top and tail sorted data')    
    for col2 in ['F1w', 'AUC']:
        if  (col2 not in df_stat.columns ): continue 
        print(col2, 'top 50  data:', )
        display( d.sort_values(col2, ascending = False).head(50) )
        print(col2, 'Tail 50  data:', )
        display( d.sort_values(col2, ascending = False).tail(50) )
        print(); print(); print(); print(); print(); print();
```

## Plots without averaging by folds

**In [ ]:**

```python
print('Plots without averaging by folds')
col = 'Model'
for col2 in ['F1w', 'AUC']:
    if ( col not in df_stat.columns) or (col2 not in df_stat.columns ): continue 
    print(col2, 'top  data:', )
    display( df_stat.sort_values(col2, ascending = False).head(5) )
    plt.figure(figsize = (20,5) )
    plt.suptitle(col2, fontsize = 20 )
    
    plt.subplot(1,2,1)
    m = ['Blend' not in t for t in df_stat[col]]
    plt.plot(df_stat[col2][m],'*-')
    plt.title('Models (no blend)', fontsize = 20)
    plt.grid()# b='on')
    plt.xticks(rotation=90)

    
    plt.subplot(1,2,2)
    m = ['Blend' in t for t in df_stat[col]]
    plt.plot(df_stat[col2][m],'*-')
    plt.title('Blend', fontsize = 20)
    plt.grid()# b='on')
    plt.xticks(rotation=90)
    
    plt.show()    
    
    
print()
```

**In [ ]:**

```python
if 'AUC' in df_stat.columns:
    plt.plot(df_stat['AUC'].values,'*-')
    plt.show()
```

**In [ ]:**

```python
%%time
col = 'AUC' 
col2 = 'Fold'
if (col in df_stat.columns) and ( col2 in df_stat.columns ):
    d2 = df_stat.groupby(col2).mean()
    display(d2)
    d2.to_csv('df_stat_folds_mean.csv')
    plt.plot(d2[col].values,'*-')
    plt.xlabel(col2,fontsize = 20 )
    plt.title(col,fontsize = 20)
    plt.show()

col2 = 'Model'
if (col in df_stat.columns) and ( col2 in df_stat.columns ):
    d3 = df_stat.groupby(col2).mean()
    display(d3)
    d3.to_csv('df_stat_models_mean.csv')
    plt.plot(d3[col].values,'*-')
    plt.title(col,fontsize = 20)
    plt.xlabel(col2,fontsize = 20 )
    plt.show()
    display()
```

**In [ ]:**

```python
%%time
if len(df_stat) > 0:
    if 'Model' in df_stat.columns:
        m = df_stat['Model'] == 'Final Blend'
        if m.sum() == 0:
            m = ( df_stat['Model'] == 'Final' )
        if m.sum() == 0:
            m =  ( df_stat['Model'] == 'FinalKeras Blend' )
        if m.sum() == 0:
            m = ( df_stat['Model'] == 'Final1 Blend' )


        display(df_stat[m] )
        display(df_stat[m].mean() )
        if 'F1w' in df_stat.columns:
            print( df_stat[m].mean().loc['F1w']  )
        df_stat[m].mean().to_csv('final_means.csv')
```

# Prepare submission

**In [ ]:**

```python
%%time
import gc
if 0:
    del X_train,Y_train, X_val, Y_val, train_dataset, train_dataloader, X, Y
gc.collect()
torch.cuda.empty_cache()

log_available_ram()
```

## Prepare submission tsv file

**In [ ]:**

```python
%%time

mode_submit_prepare = 'slow_less_RAM_consuming'
# 'slow_less_RAM_consuming' - works slower but consumes less RAM

import time 
t0 = time.time()

print( mode_submit_prepare , mode_submit)
if (mode_submit ) and ( flag_save_final_submit_file ):
    print(Y_submit.shape)
    if mode_submit_prepare == 'slow_less_RAM_consuming':


        file_path = "submission.tsv"
        cc = 0
        cc2 = 0
        with open(file_path, 'w') as file:
            for i in range(Y_submit.shape[0]):
                for j in range(Y_submit.shape[1]):
                    val = Y_submit[i,j]
                    if val >= cutoff_threshold_low:
                        str_go_term = str(Y_labels[j])
                        str_protein_id = str( submit_protein_ids[i] )
                        str_save = str_protein_id+'\t'+str_go_term + '\t' + '%.3f'%val + '\n'
                        file.write(str_save)   
                        cc2 +=1
                        if cc2 <= 10:
                            if cc2 == 1: print('First 10 examples of the saved data:')
                            print(str_save)
                    cc += 1
                    if cc % 30_000_000  == 0: 
                        sz = Y_submit.shape[0]*Y_submit.shape[1]
                        print(cc, 'out of',sz, 'percent %.2f'%(cc/sz*100), 'saved:'  ,cc2, 'time %.1f'%(time.time() - t0 ))

        print(cc2,'results saved to submission file', 'time  %.1f'%(time.time() - t0 )  )                

    else:

        # That is widely used way to preparase submission , but it might crash by RAM 

        df_submission = pd.DataFrame(columns = ['Protein Id', 'GO Term Id','Prediction'])

        n_targets_predicted = Y_submit.shape[1]
        n_samples_predicted = Y_submit.shape[0]
        print('n_samples_predicted, n_targets_predicted',  n_samples_predicted, n_targets_predicted )


        protein_list = []
        for k in list(submit_protein_ids):
            protein_list += [k] * n_targets_predicted
        df_submission['Protein Id'] = protein_list

        df_submission['GO Term Id'] = list(Y_labels) * n_samples_predicted
        df_submission['Prediction'] = Y_submit.ravel()

        df_submission = df_submission.round(3)
        df_submission = df_submission[ df_submission['Prediction'] >= cutoff_threshold_low  ]

        memory_usage_per_column = df_submission.memory_usage(deep=True)
        total_memory_usage = memory_usage_per_column.sum()
        print("\nTotal memory usage:", total_memory_usage/1e6, "Megabytes")

        print(df_submission.shape)
        display(df_submission)

        import gc
        if 0:
            del preds 

        gc.collect()

        df_submission.to_csv("submission.tsv",header=False, index=False,sep='\t')


    log_available_ram('After saving submission')
```

## Plot histograms on submission predictions

**In [ ]:**

```python
%%time
try:
    print(df_submission.shape)
    plt.figure(figsize = (15,4))
    plt.hist(df_submission['Prediction'].values, bins = 1000 )
    plt.show()
    print(df_submission.shape)
    display(df_submission.describe())

    for t in [0.1,0.2, 0.25,0.28, 0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]:
        m = df_submission['Prediction'] > t
        print(t, m.sum(), m.sum()/ (n_samples_predicted * n_targets_predicted ) )

    print()    
    try:
        print( Y.sum(),  Y.sum()/ (Y.shape[0] * Y.shape[1]) )
    except:
        pass    

    print('Here is fast rationale why we should think of threshold for F1 is around 0.28 - number of 1 in that case corresponds to train data')
except:
    pass
```

# Exercises. Take home messages. Check yourself questions

## Exercises

**In [ ]:**

```python

```

**In [ ]:**

```python

```

**In [ ]:**

```python
print('%.1f seconds passed total '%(time.time()-t0start) )
```

**In [ ]:**

```python

```

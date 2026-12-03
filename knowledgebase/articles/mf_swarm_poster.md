# MF Swarm: A Hierarchical Ensemble Classifier Using Protein Language Models for Enhanced Functional Annotation

**Authors:** Pitágoras de Azevedo Alves Sobrinho¹, Tetsu Sakamoto¹, Wilfredo Blanco Figuerola¹,²

**Affiliations:**
1. Bioinformatics Multidisciplinary Environment (BioME), Programa de Pós-Graduação em Bioinformática, Universidade Federal do Rio Grande do Norte (UFRN)
2. Universidade do Estado do Rio Grande do Norte (UERN)

**Event / Sponsors (Poster Footer):** Natal Bioinformatics Forum · PPG BioInfo UFRN · BioME · Instituto Metrópole Digital (IMD) Bioinformatics Multidisciplinary Environment · Núcleo de Processamento de Alto Desempenho (NPAD)

## Introduction

- Inspired by the success of large language models in areas like natural language processing, researchers have applied similar architectures, notably the Transformer, to protein sequences. Thanks to these developments, Protein Language Models (PLMs) have become important resources for diverse tasks such as predicting protein family, function, solubility, cellular location, molecular interactions and remote homology;
- While recent breakthroughs have largely solved protein structure prediction, the task of identifying precise molecular functions still presents a significant bottleneck for bioinformatics;
- This task is complicated by the hierarchical, multi-label nature of the Gene Ontology (GO) and a severe class imbalance, where most functions are associated with very few proteins;
- Current computational tools often struggle with low precision or sensitivity;
- We introduce Molecular Function (MF) Swarm, a new tool (currently in development) that addresses these challenges by combining multi-modal inputs with a hierarchical classification strategy;
- The architecture is an ensemble of 27 classifiers, each trained as a 5-fold cross-validation committee, implementing an adapted "Local Classifier Per Level" strategy. This segmented approach groups functions by both their depth in the GO hierarchy and annotation frequency, creating specialized classifiers to manage the "long-tail" data imbalance;

## Deep Learning Architecture of MF Swarm

### Overview

- **Base DNN Models:** The models are Deep Neural Networks (DNNs), which use the results of Protein Language Models and the taxonomic identifier of the sequence as inputs. Batch Normalization and Dropout layers are used to prevent overfitting. The final output is a probability for each molecular function.
- **5-Fold Cross-Validation Ensembles:** The process of 5-fold Cross-Validation creates five models. They are used to make an ensemble, which averages the results of each individual model (Soft Voting Ensemble Model).
- **Complete Swarm:** The complete swarm of models is made of 27 ensembles, each one specialized in a different set of molecular functions.

### Architecture Diagram Summary

1. **Multi-modal Inputs & Feature Branches:**
   - Protein sequence (e.g., `CHYENCHY`) encoded via two PLMs: **Ankh Base** and **ESM2 T33**.
   - Taxonomic identifier (e.g., `TAXID: 9606`) encoded via **Taxa OneHot 256**.
   - Each of the three input branches passes through:
     `InputLayer` → `Dense 1 (Relu)` → `BatchNormalization` → `LeakyReLU` → `Dropout` → `Dense 2 (Relu)`.
2. **Fusion & Classification Head:**
   - `Concatenate` → `BatchNormalization` → `Dense 3 (Relu)` → `Dense 4 (Sigmoid)`.
   - Outputs probability scores in `0.0–1.0` per Molecular Function GO term (e.g., `GO:000641: 0.08`, `GO:000003: 0.92`, `...`).
3. **Soft Voting Ensemble Model:**
   - 5 `Model Instance`s (from 5-fold cross-validation) combined via `Soft Voting`.
4. **Hierarchical Swarm Structure (GO Levels 1–7):**
   - 27 specialized ensembles distributed across Gene Ontology Levels 1 through 7, with individual validation set $F_{\max}$ ranging from `0.7306` to `0.9445`.

## Results

### Statistics and Total of Molecular Functions of Functional Annotation Software

| Software | AUPRC | $F_{\max}$ | Molecular Functions |
| :--- | ---: | ---: | ---: |
| AnnoPRO | 39.16 | 49.19 | 939 |
| TALE+ | 41.8 | 52.63 | 6026 |
| InterProScan | 35.67 | 53.35 | 1662 |
| DeepGO SE | 56.35 | 64.23 | 6773 |
| **MF Swarm** | **79.81** | **84.01** | **1320** |

*(Note: Original poster table uses comma decimal separators, e.g., `79,81` and `84,01`.)*

### Key Findings

- Preliminary results for the prediction of 1320 molecular functions show state-of-the-art performance, achieving an AUPRC of 79% and an $F_{\max}$ of 84%;
- We also tested normalization strategies and found that applying a graph-based post-processing step can push precision to 90%. Although this comes at a cost of sensitivity, it provides a valuable, flexible trade-off for researchers who may require high-confidence predictions;
- MF Swarm significantly outperforms existing, publicly available tools like DeepGO SE, TALE+, AnnoPRO and InterProScan in validation tests;
- As development continues, MF Swarm aims to provide an accurate, accessible, and easily executable tool to aid functional annotation, biomedical research, and the pharmacological analysis of novel proteins.

### Precision vs. Recall Plot Summary

*Plot title:* **Molecular Function Prediction: Precision VS Recall** (Precision % on horizontal axis 40–100%, Recall % on vertical axis 40–100%):
- `MF SWARM`: highest overall balance (~84% precision, ~81% recall).
- `MF SWARM + GRAPH NORM.`: highest precision (~90% precision, ~72% recall).
- `DEEPGOSE`: ~62% precision, ~67% recall.
- `INTERPRO`: ~72% precision, ~51% recall.
- `ANNOPRO`: ~52% precision, ~56% recall.
- `TALE`: ~53% precision, ~54% recall.


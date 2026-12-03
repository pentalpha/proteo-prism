# Effects of Evidence Representation, Pooling Strategies and Protein Language Models on Automated Function Prediction

**Authors:** Pitágoras de Azevedo Alves Sobrinho¹ (ORCID: 0009-0001-1830-8965), Tetsu Sakamoto¹ (ORCID: 0000-0003-3023-0117), and Wilfredo Figuerola Blanco¹,²,* (ORCID: 0000-0002-2981-1291)

**Affiliations:**
1. Bioinformatics Post-graduate Program, Digital Metropolis Institute, Federal University of Rio Grande do Norte (`bioinfo@imd.ufrn.br`)
2. State University of Rio Grande do Norte (`natal@uern.br`)

**Correspondence:** `wilfredoblanco@uern.br`

**Status:** Submitted to *Biology* (MDPI), 2026

## Abstract

Constrained by the scarcity of explicit negative annotations, Automated Function Prediction (AFP) of proteins inherently faces a positive-unlabeled learning problem. This scarcity has led to the widespread adoption of a Closed World Assumption (CWA), which conflicts with the Open World Assumption (OWA) underlying the Gene Ontology (GO). To investigate how evidence representation, sequence pooling, and encoder selection affect AFP, we generated embeddings for all 574,627 UniProtKB/Swiss-Prot proteins across 13 open-weight Protein Language Models (PLMs) from four families. These representations, alongside evidence-grouped GO annotations, were made available as Release 2 of the Protein Dimension DB, a data lake for protein representation learning. Benchmarking across GO classification tasks demonstrated that explicitly modeling unknown functions and heterogeneous evidence types substantially improves AFP. Specifically, our proposed soft labeling strategy, combining evidence-weighted annotations with conditional and randomly sampled virtual negatives, shows that OWA-oriented models can match classic CWA-trained baselines on CWA metrics while outperforming them on OWA metrics. Regarding sequence aggregation, PoolPaRTI outperformed classical pooling functions such as mean pooling, with composite concatenations yielding additional task-dependent gains. Finally, PLM comparisons show that larger models do not consistently improve performance; within several families, smaller variants outperformed or matched larger counterparts with lower computational overhead.

**Keywords:** automated function prediction; protein language models; Gene Ontology; open world assumption; soft labeling; positive-unlabeled learning; sequence pooling; protein representation learning

## 1. Introduction

Tens of thousands of distinct proteins are produced by the human body, each composed of an amino acid sequence that determines its three-dimensional structure and, ultimately, its function [1]. Unraveling protein function is essential for understanding the fundamental mechanisms of life. This great challenge has been the focus of many research groups, which led to the creation of competitions such as the Critical Assessment of Function Annotation (CAFA) [2]. In CAFA, the task of Automated Function Prediction (AFP) is formulated as, given protein sequences, performing the prediction of Gene Ontology (GO) terms [3]. This includes the prediction of the protein's Molecular Function (MF), Biological Process (BP) and Cellular Component (CC).

In this work, we empirically explore several strategies for representing proteins and the evidence associated with their functions, measuring their impacts on the performance of the AFP task. To this end, we generated fixed-length embeddings for all UniProtKB/Swiss-Prot proteins using the main Protein Language Models (PLMs) and published them as Release 2 of the Protein Dimension DB (PDDB) [4], a data lake for protein representation learning. We begin by discussing the main challenges in AFP, followed by an overview of the current state of the art in the field. We then present our methodology, results, and conclusions.

### 1.1. Main Challenges in Automated Function Prediction

Protein structures are the richest source of information that could be used to infer protein functions. Recent breakthroughs have greatly advanced the task of predicting protein structures from sequences [5, 6]. However, AlphaFold and similar structure prediction models are computationally expensive to run, requiring high computing resources and specialized hardware [7], thus making them impractical for many research groups.

The task is also complicated by the hierarchical, multilabel nature of GO and a severe class imbalance: most functions are associated with very few proteins, resulting in extremely sparce positive signals for the vast majority of GO terms [8, 9]. Consequently, current computational tools often struggle with low precision or sensitivity [2, 10], especially for the prediction of BP, which has the most terms, and for proteins belonging to poorly characterized families [11, 12].

Furthermore, the available annotations used as "ground truth" for training and evaluating models are not all equal. The assignment of GO terms to proteins in databases such as UniProtKB-GOA [13] is accompanied by evidence codes that indicate the underlying methodology used to infer the functional annotation. These include experimental evidence, phylogenetically inferred annotations, manually curated statements, annotations inferred through computational analyses, and those generated automatically via electronic pipelines. Consequently, AFP projects must reconcile evidence coming from very different methods, which have very different levels of reliability and accuracy.

### 1.2. Protein Language Models: The Engine Behind the Latest Advances in Function Prediction

With the success of the Transformer-based [14] large language models in natural language processing (NLP), researchers have been using this same architecture for protein sequences, modeling them as a language where the alphabet is composed of the standard amino acids. Given a protein sequence, these protein language models can encode numerical representations (embeddings) for each amino acid (token-level representation) or for the entire sequence (sequence-level representation). These embeddings can then be used for several downstream tasks, such as protein function prediction. A key advantage of PLMs is that they are single-sequence models, avoiding the time-consuming database searches and multiple sequence alignments required by structure predictors such as AlphaFold 2 and RoseTTAFold [5, 6, 7].

There are many small PLM options available with fewer than 2 billion parameters [15], which makes them suitable for use on standard hardware. Previous works have pointed out that these protein encoders do not need to scale as much as models for human languages (commonly referred as LLMs) to achieve good performance [16, 17]. This is due to the distinct evolutionary nature of biological sequences and the limitations of the masked language modeling training objective. Extreme parameter scaling causes overly large models to overfit by strictly memorizing specific target training sequences rather than learning functionally valid sequence variations (consensus synonyms). Consequently, careful curation of training data - such as preserving natural redundancy to better represent the biological fitness landscape - has been shown to be vastly more effective for maximizing model performance than simply increasing parameter count [16].

In the latest editions of the CAFA challenge, all the top-ranking teams have been using PLMs as part of their solutions [2, 18]. The protein embeddings are being used as base inputs for a diverse range of machine learning models, such as regular deep neural networks, graph neural networks, Gradient Boosting Decision Trees (GBDTs) and linear regression models [19, 20].

#### 1.2.1. Embedding Pooling Methods

To convert the token embeddings into a single vector that represents the entire sequence, different pooling strategies can be used. The most common one is mean pooling, where the token embeddings are averaged. But there are other strategies available, such as max pooling, L2 normalization pooling and softmax pooling.

Several recent works have developed new pooling strategies that were designed specifically for the results of PLMs. One of them is PoolPaRTI [21], which uses Google's PageRank algorithm to calculate weights for each token, using the attention scores as "connections". Another is the approach by NaderiAlizadeh & Singh [22], which uses optimal transport to derive query protein embeddings that are geometrically informed by homologous sequence embeddings. The choice of pooling strategy can have a significant impact on the performance of the model, but this has not been extensively studied in the context of function prediction.

### 1.3. Closed World and Open World Assumptions

A fundamental challenge in AFP is interpreting the absence of a GO annotation. Because only a subset of positive cases is known and very few confirmed negative cases exist [23, 24], AFP models inherently face a positive-unlabeled learning problem. Many computational approaches introduce negative examples by treating unannotated protein-GO term pairs as definitive negative, adopting a computationally convenient but biologically flawed Closed World Assumption (CWA). This is the case in the CAFA challenge itself [10], which has become the gold standard for AFP evaluation. However, GO annotations are explicitly designed under an Open World Assumption (OWA) [25]. Under the OWA, the absence of an annotation does not imply the absence of the function; it often merely reflects incomplete experimental characterization or a delay in database curation [25]. Consequently, a lack of positive evidence must not be conflated with evidence of absence.

This mismatch has profound consequences for both training and model evaluation. When unannotated pairs are treated as definitive negatives, genuine but undiscovered functions may be incorrectly penalized as false positives. This systematic evaluation bias was highlighted as early as 2013 in critiques of the CAFA challenge, where Dessimoz et al. argued that the benchmark's primary metrics failed to account for the OWA, leading to a systematic overestimation of false-positive rates and an underestimation of model precision [23]. To meaningfully falsify computational predictions, they advocated for the usage of explicit negative annotations [23] (designated by the `NOT` qualifier in GO). Despite these early warnings, the problem remains largely untackled due to the severe scarcity of explicit negative data. Dessimoz et al. initially observed that less than 0.5% of experimental annotations were negative [23], and years later, Warwick and Dessimoz reported that still only 2.5% of experimentally annotated proteins possessed a negatively qualified GO term [24]. Extreme taxonomic annotation bias further compounds the issue, with over 80% of directly supported experimental GO annotations concentrated in just seven species [24], meaning that for most organisms, the absence of an annotation almost certainly reflects a lack of characterization rather than a true negative.

While some studies have attempted to generate robust negative datasets to establish OWA-compliant frameworks [24, 26, 27], these resources have seen surprisingly low adoption in the AFP community and are rarely utilized during model training [28]. Because ignoring the OWA during testing continues to yield misleading performance evaluations [28], there is a critical need to explore alternative strategies for handling missing or uncertain functional evidence. The following subsections examine modern approaches to address this gap, including explicit negative annotations, conditional negatives, random negative sampling and soft labeling.

#### 1.3.1. Negative Annotations

To overcome the limitations of the classic CWA and truly support OWA models, it is crucial to source robust negative annotations. The Warwick and Dessimoz study [24] addressed this critical gap by introducing an OWA-compliant benchmark that significantly expanded the availability of negative annotations. By deriving negative statements from expert-curated annotations of protein families mapped across phylogenetic trees, their approach successfully generated a balanced set of positive and negative annotations. This phylogenetic derivation not only increased the sheer volume of available negatives but also substantially raised their average information content, providing a more rigorous, OWA-compliant framework for training and evaluating AFP methods. A combination of these derived negatives with the existing explicit negatives from UniProtKB-GOA has the potential to significantly improve the performance of AFP models.

#### 1.3.2. Conditional Negatives

In the 6th CAFA challenge [18], two of the top-performing teams (*protein_team* and *yuanlao153*) used a methodology that can be described as "Conditional Negatives". The objective of this approach was to: 1) handle the extreme positive / negative imbalance present in the CAFA CWA approach; 2) enable the inclusion of Not-a-Number (NaN) values during the training process to represent the unknown.

Just like on other solutions which treat AFP as a multilabel classification problem, the objective of the models is to predict a matrix of labels, where each row corresponds to a protein and each column to a GO term. When a protein-GO pair has sufficient positive evidence, it is marked as a one. But unlike in other solutions, not all protein-GO pairs without positive evidence are treated as zeros in the matrix of labels. These solutions propose an additional condition to consider them as zeros: there must be at least one parent GO term with positive evidence. All other protein-GO terms are treated as NaN values. This means that the zeros "surround" the ones, marking the limit of the universe of known functions.

Given a generic term A and a more specific child term B, this approach assumes that if A is confirmed while B remains unannotated, then the protein does not have the more specific function B. However, it is entirely possible for the experiments on the functions of A to have been too generic, unable to explore B. Therefore, this modeling still has characteristics of the closed world assumption. Yet, since it considers the protein's entire annotation hierarchy when making decisions to assume negatives and includes the unknown concept through NaN values, it is a step towards models more aligned with the open world assumption.

These models with conditional labeling for negatives were not employed alone by the teams. In addition, they also trained models following the standard CWA approach, whose results were stacked using a Graph Convolutional Network [29]. This may mean that such models are not yet mature enough to be used alone, which encourages further investigation on their performance.

#### 1.3.3. Random Negative Sampling

In machine learning formulations dealing with extreme sparsity, treating the entire unannotated space as a definitive negative introduces severe bias. Instead, sampling pseudo-negatives from the unannotated "background" provides a statistically sound method to approximate a negative class distribution [26]. While conditional negatives select these pseudo-negatives based on the GO hierarchy, they can also be sampled randomly.

To balance the training dataset without artificially skewing the validation metrics, we employed a Random Negative Sampling (RNS) strategy. This statistical technique, originally popularized in representation learning and NLP [30, 31], involves randomly sampling a subset of unannotated terms and artificially assigning them as negative examples (0.0). By imputing these random false values exclusively during the training phase, the model is exposed to a sufficient volume of negative signals to prevent overprediction, while the integrity of the OWA is strictly preserved during validation.

#### 1.3.4. Soft Labeling

Some studies have also questioned representing annotations strictly as binary zeros or ones. Llewellyn and Eisenberg [32] used linked proteins to estimate confidence rates for different types of GO evidence. In their analysis, traceable author statements, molecular profiles, direct assays and genetic interactions were the most trustworthy types of evidence. Sequence similarity and reviewed computational analysis showed less confidence, with expression profiles ranking lowest.

Meanwhile, the software Blast2GO has default weights for each evidence code [33]. The highest score (1.0) is given to direct assays, mutant phenotypes, genetic interactions, physical interactions and expression patterns. Annotations inferred by curators or author statements, sequence/structural similarity and reviewed computational analysis represent the next tier, with a 0.9 score. Figure 1 illustrates how the annotation of a protein with different evidence codes could be treated using a "Classic" CWA approach, Conditional Negatives or Weighted Labels (soft labeling).

> **Figure 1.** Biological Processes of protein P18858 (DNA ligase 1 from *Homo sapiens*), using different evidence representation approaches for machine learning. This is a simplified GO graph, with some terms omitted for brevity. Very long GO term names have been truncated. Annotations extracted from UniProtKB-GOA [13].
> *(Source figure: `figs/lib1_bp.drawio.png`)*

Currently, the CAFA evaluation pipeline only considers experimental evidence codes, all of which are given the same value [2, 18]. This heavily limits the amount of training data available for validation and training. The creation of a weighting scheme for treating the different evidence codes has the potential to significantly expand the size of training datasets and improve the performance of AFP models, as it would allow the inclusion of a much larger number of annotations that are currently being ignored. Beyond just increasing the volume of data, it could also allow for more nuanced predictions that better reflect the biological reality of different evidence types.

## 2. Materials and Methods

### 2.1. Annotation Sources

GO annotations of UniProtKB/Swiss-Prot proteins were obtained from the UniProtKB-GOA [13] database. The GO evidence codes were then categorized into specific groups based on their source and reliability (Table 1).

**Table 1.** List of GO evidence code groups

| Evidence Group | Evidence Codes | Description |
| :--- | :--- | :--- |
| Experimental | EXP, IDA, IPI, IMP, IGI, IEP, HTP, HDA, HMP, HGI, HEP | This group contains highly reliable annotations derived directly from *in vivo* or *in vitro* laboratory experiments and high-throughput assays. |
| Phylogenetic | IBA, IBD, IKR and IRD | This category relies on evolutionary relationships. Functions are inferred from the biological aspects of ancestors and descendants or by rapid functional divergence. |
| Curated | IC and TAS | This group encompasses annotations manually reviewed by human experts or traced to literature, including Inferred by Curator (IC) and Traceable Author Statements (TAS). |
| Derived Nots | (does not apply) | The "NOT" annotations from the Warwick 2020 database [24]. |
| Computational | ISS, ISO, ISA, ISM, IGC and RCA | These annotations are inferred through *in silico* computational analyses, such as sequence similarity or structural modeling. |
| Electronic | IEA | Represents annotations inferred using electronic annotation software, which are generated automatically without manual curation. |

*Note:* Based on the official guide to GO evidence codes and its official grouping (https://geneontology.org/docs/guide-go-evidence-codes/). The original "Author statement" and "Curator Statement" groups have been merged into a single "Curated" group in this study. The following evidence codes were not included: Non-traceable Author Statement (NAS) and No biological Data available (ND).

During evaluation, these evidence groups follow a strict hierarchy of importance - prioritizing direct experimental evidence over phylogenetic, curated, derived, computational, and electronic inferences (in this order). This order was used to remove redundancies, because the same protein can have the same annotation coming from different evidence groups. Furthermore, each group contains both positive and negative statements (e.g. "Protein A is NOT associated with Process X"), with the exception of the "Derived NOTs" group which contains only negative statements.

The computational and electronic annotations come from various software tools. The main objective of the present study is to compare different strategies and models for AFP, so using these could result in an unfair comparison between different methods, which could bias the evaluation process. Because of this, the two groups were not included for training or validation.

In addition to labels from GO's Molecular Function, Biological Process and Cellular Component graphs, we also included labels from the DeepLoc 2.1 dataset [34]. This includes annotations for both subcellular locations and membrane protein types, curated from Swiss-Prot by the authors. Both were merged into a single multilabel classification dataset, including the following 15 categories for the proteins (which can be True or False): Membrane, Cytoplasm, Nucleus, Extracellular, Cell membrane, Mitochondrion, Plastid, Endoplasmic reticulum, Lysosome/Vacuole, Golgi apparatus, Peroxisome, Peripheral, Transmembrane, Lipid anchor and Soluble.

### 2.2. Dataset Generation

The dataset generation procedure is separated into three Nextflow pipelines [35]: the data collection pipeline, the inference pipeline and the dataset export pipeline. The data collection starts with obtaining the GO graph, GO annotations from the UniProtKB-GOA [13] database and obtaining taxonomic information from Taxallnomy [36]. The protein sequences from UniProtKB/Swiss-Prot [37] are then downloaded and processed to avoid very long sequences. Since both VRAM usage and processing requirements increase with sequence length, some very long sequences have to be truncated to allow embedding generation on limited hardware. For these datasets, we reduced sequences longer than 1,800 amino acids. Sequences longer than this were represented by the first 900 and the last 900 amino acids, concatenated together. The collection ends with the parsing of the UniProtKB-GOA annotations, keeping only Swiss-Prot annotations and saving them separated by evidence group.

Since most of the available GPUs were not compatible with the Brain Float16 format [38], the embeddings were computed using Float32 precision. Even though the pipeline was used on machines with over 200 GB of DRAM, it was not feasible to save the embeddings into single files including all proteins and all pooling methods. This was solved by using the Parquet [39] data format, which allows treating chunked files as a single indexed dataset, to store the embeddings of each PLM as individual datasets. In addition, it also saves the dataset with good levels of compression and provides easy integration with the HuggingFace platform, where the datasets were exported to.

### 2.3. Evaluation Metrics

To evaluate the parameter optimization and rank the models, we combined a selection of established evaluation metrics to compute a final sorting score. The metrics were divided into two categories to capture both the traditional CWA performance and the robustness of the models under the OWA framework.

#### 2.3.1. CWA Metrics

For the classic evaluation, we utilized standard metrics that treat unannotated terms as negative labels. The CWA Fmax was calculated according to the CAFA challenge definition [40], which computes a row-wise (protein-centric) maximum F-score across thresholds. In this calculation, the GO terms are weighted according to their Information Accretion (IA) to penalize the misprediction of highly specific biological functions. These weights were obtained from the CAFA 6 dataset [18].

Since it is based on precision and recall, the calculation of Fmax considers True Positives (TP), False Positives (FP) and False Negatives (FN). True Negatives (TN) are not considered, which is why we also included a metric that utilizes all four quadrants of the confusion matrix: the Matthews Correlation Coefficient (MCC) metric [41]. Similarly to Fmax, MCC also measures the binary classification quality at an optimal threshold, with the final macro-average also weighted by the IA of each term to emphasize harder-to-predict categories. Because of the addition of IA weights, this will be referred to as the Weighted MCC metric.

Fmax and MCC are threshold-centric metrics. To include a threshold-free metric, we calculated the Area Under the Precision-Recall Curve (AUPRC). It is a common metric for multilabel classification that is generally preferred for problems involving imbalanced learning [42].

#### 2.3.2. OWA Metrics

To accommodate datasets containing missing values (*NaNs*), the ProtBoost framework introduced a masked variant of the Binary Cross Entropy (BCE) loss that strictly excludes *NaNs* from the loss computation [19]. Inspired by this methodology, we implemented specialized evaluation metrics that similarly mask unannotated terms, facilitating a rigorous performance assessment under the OWA paradigm.

The principal metric employed in the CAFA challenges is the Fmax score. However, applying this metric to datasets with masked *NaNs* introduces significant computational challenges. The primary obstacle is the extreme imbalance between positive and negative annotations, as numerous GO terms possess very few or practically no explicit negative labels. Consequently, the detectable occurrences of FPs and TNs remain exceedingly low under both standard row-wise and column-wise averaging strategies. This sparsity means that many classes completely lack the detectable FPs necessary for a mathematically stable F1 score calculation.

To resolve this limitation, we applied a micro-averaging approach, wherein the confusion matrices across all columns are aggregated to form a single global confusion matrix.
Because standard micro-averaging inherently biases the final score toward the most densely annotated terms, we also introduced a corrective weighting mechanism. 
Prior to the global summation, our method creates a separate confusion matrix for each label (e.g., one confusion matrix for each GO term). 
These label-specific TP, TN, FP and FN values are multiplied by an inverse weight. 
This weight is calculated as inversely proportional to the total number of valid annotations for that specific term (1 divided by the total number of valid, non-NaN items in that column), thereby amplifying the relevance of sparsely annotated classes and reducing the relevance of very frequent classes. 
After this weighting step, they are aggregated into a single confusion matrix and the final F1 of the threshold is computed as usual, ensuring a balanced evaluation.

This Inverse-Weighted Micro Fmax will be referred to simply as the OWA Fmax, which has the following formal definition. Let $w_j$ be the weight of term $j$, $M$ be the total number of GO terms and $TP_j(\tau)$ be the count of TP of term $j$ at threshold $\tau$.The quantities $FP_j(\tau)$ and $FN_j(\tau)$ are similarly defined. The global, inverse-weighted precision ($Pr$) and recall ($Rc$) at threshold $\tau$ are computed by aggregating the weighted confusion matrix elements:

$$
Pr(\tau) = \frac{\sum_{j=1}^{M} w_j TP_j(\tau)}{\sum_{j=1}^{M} w_j (TP_j(\tau) + FP_j(\tau))}
$$

$$
Rc(\tau) = \frac{\sum_{j=1}^{M} w_j TP_j(\tau)}{\sum_{j=1}^{M} w_j (TP_j(\tau) + FN_j(\tau))}
$$

Finally, the OWA Fmax is obtained by identifying the threshold $\tau$ that maximizes the harmonic mean of these global metrics:

$$
OWA\_F_{max} = \max_{\tau} \left( \frac{2 \cdot Pr(\tau) \cdot Rc(\tau)}{Pr(\tau) + Rc(\tau)} \right)
$$

Since it includes TN in the formula, MCC can be more easily adapted to the OWA paradigm than Fmax. The only distinction between the CWA and the OWA versions of Weighted MCC is that *NaN* values are masked out, only using the explicit annotations to constitute the confusion matrix.

Our OWA implementation of AUPRC used the scikit-learn function `average_precision_score`, which is equivalent to a non-interpolated AUPRC [43]. By calling it with a *NaN* mask, it becomes an OWA-aware version of AUPRC. To ensure mathematical validity, the function only evaluates classes that retain at least one positive and one explicit negative sample after masking.

#### 2.3.3. Scoring System

Here, we mentioned six distinct metrics for AFP. Our final scoring system gives equal weight to all metrics. The CWA Score and the OWA Score are defined as averages of the three CWA metrics and of the three OWA metrics, respectively. The task-specific scores for MF, BP, CC and DeepLoc are calculated as averages of all six metrics. The Overall Score is defined as the average of the four task-specific scores.

### 2.4. Benchmarking AFP Methods and Models

Our workflow for benchmarking a certain method or model can be generalized as the following pipeline:

1. Creation of targets matrix (Proteins $\times$ Labels)
2. Inference for calculating features
3. Creation of input matrix (Proteins $\times$ Features)
4. Training of model using input and targets matrix
5. Evaluation of model

To create the targets matrix, we must choose an evidence representation strategy for the GO labels. Generating features requires selecting a encoding model to represent the proteins, and in the case of regular transformer models, it is necessary to select a pooling strategy to aggregate token-level representations into sequence representations (feature vectors). Finally, training a model requires selecting parameters. Hence, this pipeline involves several different types of choices, evaluated in separate benchmarks.

**Table 2.** Parameter values for Random Negative Sampling, Soft Labeling and GBDT

| Parameter | Values | Used For |
| :--- | :--- | :--- |
| `max_depth` | 4, 5, 6, 7, 8, 9 | GBDT |
| `min_data_in_leaf` | 1, 3, 5, 10, 20, 50 | GBDT |
| `ntrees` | 4k, 5k, 6k, 7k, 8k, 10k, 12k, 16k, 18k, 22k, 26k, 28k, 30k, 32k | GBDT |
| `lr` | 0.1, 0.08, 0.05, 0.03, 0.01, 0.0075, 0.005 | GBDT |
| `min_gain_to_split` | 0.1, 0.25, 0.5, 1.0, 2.0, 4.0 | GBDT |
| `max_bin` | 64, 96, 128, 192, 255 | GBDT |
| `lambda_l2` | 0.5, 1, 25, 50, 75, 100, 150 | GBDT |
| `gd_steps` | 1, 2 | GBDT |
| `colsample` | 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8 | GBDT |
| `subsample` | 0.6, 0.75, 0.9 | GBDT |
| Random Negatives Min. Perc. | (10%, 35%) | RNS |
| Random NOT | (0.1, 0.4) | Soft Labeling + RNS |
| Conditional NOT | (0.1, 0.4) | Soft Labeling |
| Curated NOT | (0.01, 0.4) | Soft Labeling |
| Derived NOT | (0.01, 0.4) | Soft Labeling |
| Phylogenetic NOT | (0.01, 0.4) | Soft Labeling |
| Curated | (0.8, 0.99) | Soft Labeling |
| Phylogenetic | (0.8, 0.99) | Soft Labeling |

*Note:* Lists and ranges of parameter values for GBDT training, random negative sampling and soft labeling. Inclusive ranges (used for random selection of values) are represented as (Min, Max).

These tests used the Py-Boost GBDT algorithm [44], employed by the second-place team in the CAFA5 challenge [2] and the second- and third-placed teams in the CAFA6 challenge [18]. This model was chosen because of its ability to handle *NaN* values through a masked BCE loss function [45]. In addition, its fast training and inference times enabled us to optimize for each strategy by testing many different combinations of parameters.

Since the GBDT is less parametric than neural networks, we performed a very simple optimization strategy. The experiments consisted of one or more optimizations, one for every method/model analyzed. Each optimization consisted of $N$ tests, where the only difference was the set of parameters used for training the GBDT and for representing the label types. Each test consisted of using these parameters for training separate classifiers for the selected classes of MF, BP and CC. Training for all three gene ontologies enabled us to see how different parameters affected different classification tasks. Some experiments also included training a fourth classifier for subcellular locations (DeepLoc dataset [34]).

Lists of possible values were established for each relevant parameter (Table 2). Some parameters had predefined lists as options, while others had ranges. For each list of parameter values, we created a random list of $N$ values (one per test, allowing repetitions) using the `numpy.random.choice` method. For the parameters with ranges, we used `random.uniform` to generate values within the specified range, as indicated in the table. Hence, each test had its own list of parameter values, obtained from random independent choices.

#### 2.4.1. Sampling

The sampling process started by filtering out GO terms with very few annotations. Only terms with frequency larger than 120 in UniProtKB/Swiss-Prot and with information accretion larger than zero were kept for the analysis. Only proteins assigned to any of these GO terms or to DeepLoc categories were kept for training/validation. From this list of proteins, 35% were randomly selected to compose the validation set. The percentage is high because the objective here was not to create the most powerful classifier possible, but instead to have a very large validation set that would allow our metrics to yield more statistically reliable estimates.

Unlike DeepLoc, GO contains thousands of terms. Training models on all terms would require very large computational resources, preventing extensive parameter exploration. To mitigate this issue, the previous release of PDDB trained MF prediction models on a set of 24 terms [4]. In the current analysis, we were able to optimize on 96 terms - 32 from MF, 32 from BP and 32 from CC. This sampling of categories selected a representative set of terms across the GO hierarchy, with varying degrees of frequency and information content. The terms of each ontology (MF, BP, CC) were sorted according to $IA \times Frequency$ in descending order. We selected the first and last terms, as well as 30 terms distributed evenly across the ordered list.

#### 2.4.2. Empirical Exploration Experiments

Each experiment (Table 3) focuses on investigating a certain aspect of automated function prediction by attempting different methods and parameters. We started by analyzing the impact of different evidence representations (EXP1), followed by a deeper investigation of soft labeling (EXP2), an analysis of pooling methods (EXP3) and finally we used the best evidence representation and pooling methods to benchmark a wide range of PLMs (EXP4).

**Table 3.** Summary of Empirical Experiments.

| Experiment Name | Alternative Methods/Models Tested | Inherited Choices | Randomized Parameters | Number of Tests |
| :--- | :--- | :--- | :--- | :--- |
| EXP1: Evidence Representation Strategies | Classic CWA Labeling, Conditional Negatives, Conditional Negatives + RNS, Soft Labeling and Soft Labeling + RNS | From previous studies: Ankh-Base Model and Mean Pooling | GBDT, RNS, and Soft Labels | 360: 72 per method |
| EXP2: Exploration of Soft Labeling + RNS | None | From EXP1: Evi. Rep. Strategy and GBDT parameters | Soft Labels (Permissive) | 100: 50 fully random, 47 with (Neg < 0.45 and Pos > 0.55), 3 with highest performances of EXP1 |
| EXP3: Pooling Methods | Pooling with L2 Norm, Max, Mean, Softmax or PoolPaRTI. Additional tests with concatenation of Std and Max. | From EXP1: Evi. Rep. Strategy and GBDT parameters. From EXP2: Soft Labels. | None | 9: one per method |
| EXP4: Protein Language Models | Protein Language Models: Ankh (-Base, -Large, 2-Large, 3-Large), ESM (2-150, 2-650, C-300, C-600), E1 (150, 300, 600) and Amplify (120, 350) | From EXP1: Evi. Rep. Strategy. From EXP2: Soft Labels. From EXP3: Pooling Methods. | GBDT | 832: 64 per model |

**Experiment 1: Evidence Representation Strategies**

The matrix of multilabel targets (Proteins $\times$ Terms) represents the expected output for the models, guiding all of the learning process. Being such a fundamental choice, it was the first subject of investigation in our study. The representation chosen here would be used in all subsequent benchmarks.

The Classic approach, used in the CAFA evaluation process and in many previous studies, is to consider only the positive annotations, assigning a value of 1.0 to these. All other items in the matrix are treated as implicitly false, assigned the value 0.0. Another strategy present in the literature is the Conditional Negatives approach, which is composed of the positive annotations (1.0), the Conditional Negative annotations (0.0) and the *NaN*s, representing the unknown information.

The next strategy is an attempt to create an evidence-based representation by assigning soft labels - values in $(0, 1)$ - to the non-experimental evidence groups, while keeping the experimental annotations as 1 (Experimental) and 0 (Experimental NOT). This involved trying many different combinations of weights, which was modeled by including additional random parameter choices for this benchmark (Table 2).

Lastly, we also tested RNS, which required defining a minimum percentage of the targets matrix to be filled with negatives (also listed in Table 2). This strategy was paired with the latter two strategies, resulting in two more alternatives: Conditional Negatives + RNS and Soft Labeling + RNS. When paired with Soft Labeling, it also required a soft label value for the random negatives.

Features were generated using the Ankh-base model [46], because of its combination of moderate size (0.7B parameters and embedding width of 768 values) with high performance [4, 47], and mean pooling. All five evidence representation strategies were tested on the same list of 72 distinct parameter configurations, resulting in 360 tests.

**Experiment 2: Exploration of Soft Labeling + RNS**

The variation in Soft Labeling performance in Experiment 1 depended on both the GBDT parameters and the soft label parameters. The ranges of these soft labels also followed some assumptions: values close to 1.0 for positive labels and low values of up to 0.4 for negative labels (with an elevated minimum of 0.1 for virtual negatives). In this second experiment, we explored the consequences of using the top-performing GBDT configurations from Experiment 1 and varying the soft label parameters. We also allowed for more extreme and random values. 47 sets consisted of values between 0.01 and 0.45 for negative labels, while positive labels had values between 0.55 and 0.99. We also included three sets of soft labels from Experiment 1 - the ones with best overall performance for MF, BP and CC. The other half was fully random, consisting of random values between 0.0 and 1.0 for all types of labels. In total, 100 soft label sets were tested, which allowed us to explore what patterns, if any, result in elevated performance.

Since each soft label set was evaluated across MF, BP, and CC (300 tests in total) and the range of achievable scores varies by ontology, the Overall Score of each test was min-max normalized within its respective ontology (0% to 100%) to allow cross-ontology comparisons. Using these scores, we measured the monotonic association between soft label configurations and classification performance via Spearman rank correlations, computed both across all pooled tests (using normalized scores) and individually per ontology (using raw scores). In addition to the individual soft label values, this correlation analysis included engineered continuous features representing group-level margins and central tendencies between positive, virtual negative, and explicit negative labels. All correlation $p$-values were adjusted for multiple testing using the Benjamini-Hochberg (BH) procedure.

Guided by the score distributions and the most strongly correlated features, we designed a set of binary (true/false) features capturing atomic ordering and separation rules between soft labels and label groups. To identify combinations of these atomic rules associated with "Elite" performance (normalized Overall Score $\geq$ 90%), we applied the Apriori association rule mining algorithm (`mlxtend`; minimum support 0.07, minimum confidence 0.74, maximum of four rules per combination). Enrichment for Elite configurations was evaluated across all atomic and mined composite rules using a one-sided Fisher's exact test, with $p$-values jointly adjusted via the BH procedure. All statistical analyses were performed in Python using the `scipy` library [48].

**Experiment 3: Pooling Methods**

As noted by Tartici et al. [21], pooling methods that are heavily parameterized or that require additional inputs (such as auxiliary models) may fail to adapt across different tasks and model architectures. In our selection of pooling methods for testing and comparison, we favored methods without the need for additional trainable parameters or auxiliary models. We implemented and evaluated five pooling strategies: Mean, Maximum ("max"), L2 normalized ("norm"), Softmax and PoolPaRTI ("parti"). These were based on the implementations included in the FastPLMs project [49]. We also calculated the standard deviation along the sequence length dimension. This, along with the max embedding, was concatenated to other embeddings (mean, softmax, parti and norm) to help capture the variance of the feature signals. This resulted in 9 different pooling strategies to evaluate.

Embeddings for pooling were also from the Ankh-base model. As in Experiment 2, the GBDT test models were trained using the parameters from the best-performing configurations of Experiment 1. The soft label configurations used were the ones with best overall performance for MF, BP and CC in Experiment 2. In addition to the three gene ontologies, test models were also created for predicting DeepLoc categories.

**Experiment 4: Protein Language Models**

The final benchmark in our analysis was evaluating a wide range of PLMs. Models were selected based on open availability on the Hugging Face platform [50] and having a maximum of 2 billion parameters. The resulting list included variants of four PLM families: ESM (versions 2 and C), Ankh (versions 1 to 3), E1 and Amplify [16, 46, 51, 52, 53, 54]. A total of 13 models, with embedding widths ranging from 120 to 1,536 values, were evaluated.

They were evaluated on their ability to predict DeepLoc, MF, CC and BP terms, using the top-performing evidence representation and pooling strategies. These models have very different sizes and embedding widths, which required another round of optimizations. We generated a new set of 64 GBDT parameter combinations (Table 2), which were tested using each PLM as input.

## 3. Results

Before the evaluations of different strategies, methods and models started, a data lake was generated with embeddings of all UniProtKB/Swiss-Prot proteins (as of April 26, 2026), totaling 574,627 sequences, using 13 different PLMs. GO annotations from UniProtKB-GOA were also downloaded and then grouped according to evidence types. These datasets were made available as a collection on the Hugging Face platform (https://huggingface.co/collections/pitagoras-alves/protein-dimension-db-release-2). This platform allows the datasets to be consulted in complex queries, using subsets of sequences, specific pooling methods or GO evidence types. As a result, researchers with interest in specific information do not need to download the entire data lake or even an entire dataset, saving computational resources and time. Since the entire data lake occupies 137 GB, this is a crucial feature.

Compared with the previous release of PDDB, the largest improvement is in the variety of PLM families. In addition, while the previous release only included mean pooling, the current release includes several high-performance pooling strategies. The GO annotation datasets have also been upgraded, which now provide separate columns for different evidence types. We also included the previously unused "Derived NOT" annotations from Warwick and Dessimoz [24], as well as negative evidence annotations from UniProtKB-GOA. Despite not being used in the current study, the computational and electronic evidence types were kept in the dataset, so that other researchers can use them in their own studies.

> **Figure 2.** Mosaic map showing the proportions of different evidence types across the three gene ontologies. Blue corresponds to positive evidence, while red represents negative evidence ("NOT"s in UniProtKB-GOA database entries and the Warwick and Dessimoz study).
> *(Source figure: `figs/evidence_mosaic_small.png`)*

Certain types of evidence vastly dominate the current set of GO annotations (Figure 2). Most of the annotations (74.9%) are based solely on automated electronic methods (IEA) or on computational analysis. Experimental, phylogenetic and curated annotations constituted only 11.6%, 10% and 1.4% of the annotations, respectively. Across all evidence types, only 2.9% of the GO annotations were negative statements, a very small fraction. The majority of these negative annotations (59.6%) were not obtained via UniProtKB-GOA, but by parsing the database of derived annotations from Warwick and Dessimoz [24].

The protein sampling resulted in a set of 113,985 sequences, with 74,091 used for training and 39,894 for validation. The full list of classification targets used for the different ontologies and the train/validation split are available in Appendix A. These samples and categories were first used to investigate the effects of evidence representation strategies on AFP performance.

### 3.1. Modeling the Landscape of Unknown Functions and Different Evidence Types Provides Large Improvements to Function Prediction

Experiment 1 was conducted as an empirical exploration of the different methods, using a variety of different parameter combinations. The exploration of parameter combinations yielded relevant gains in the first 40 sets of parameters, after which the gains diminished (Appendix B). Because of the diminishing returns, the experiment was stopped after only 72 tests.

The strategies were evaluated both on the CWA and OWA Scores (Section 2.3), as proposed in our methods section. To make clearer which strategies can achieve high performance, we compiled the top 5% of models for each ontology (by each criterion) and counted the frequencies of strategies in these lists (Table 4). This percentile was chosen because it presented little variation in overall performance (between 0.7% and 3.3%) and was still heterogeneous enough to include different strategies.

**Table 4.** Evidence Representation Strategies Most Frequent in the Set of $P_{95}$ Models, by Task and Evaluation Criteria

| Task | Criterion | Mode | 2nd Most Freq. | Range of Values in $P_{95}$ |
| :--- | :--- | :--- | :--- | :--- |
| MF | Overall Score | Soft + RNS (78%) | Soft (22%) | 72.32% – 75.29% |
| MF | OWA Score | Soft (78%) | Soft + RNS (22%) | 86.16% – 87.91% |
| MF | CWA Score | Classic (56%) | Conditional Negatives + RNS (42%) | 63.29% – 64.03% |
| BP | Overall Score | Soft + RNS (100%) | None | 67.83% – 70.04% |
| BP | OWA Score | Soft (50%) | Soft + RNS (50%) | 87.0% – 90.33% |
| BP | CWA Score | Classic (72%) | Conditional Negatives + RNS (14%) | 50.8% – 51.66% |
| CC | Overall Score | Soft (60%) | Soft + RNS (40%) | 67.38% – 69.47% |
| CC | OWA Score | Soft (63%) | Soft + RNS (37%) | 82.34% – 85.66% |
| CC | CWA Score | Classic (97%) | Soft + RNS (3%) | 53.95% – 55.43% |

*Note:* Since different strategies reached similar levels of classification performance, we examined the composition of the top 5% of the models (at or above the $P_{95}$ threshold) to understand which strategies more commonly lead to higher performance. The three evaluation criteria were applied to the three ontologies, leading to 9 sets. Most of them were dominated by just one or two strategies.

The Classic approach resulted in noticeably larger CWA scores for BP and CC, when compared with other strategies (Figure 3.E and 3.F). For MF (Figure 3.D), its best CWA scores were close to the ones obtained by the Conditional Negatives + RNS strategy. But even in this case, the Classic approach was slightly more frequent in the top 5% of models (Table 4). This is expected, since the CWA evaluation is precisely what the Classic approach was designed to optimize. The scenario is more complex when we consider the OWA scores. These metrics do not treat all unknown functions as 0. they focus on the cases where there are explicit annotations available - either positive or negative. In this more evidence-centric evaluation, the Classic strategy has the lowest scores (Figure 3.D to 3.F), which made it not appear in any of the Overall or OWA top 5% lists (Table 4).

In the open world framework, the Conditional Negatives approach resulted in substantial gains, but with notable losses on the closed world metrics. This advantage came mostly from CWA MCC (Figure 3.A), where it surpassed the Classic approach. When combined with RNS, which added more negatives to the training labels, the Conditional Negatives models presented higher Fmax scores, which closed most of the gap with the Classic models (Figure 3.C). This was enough to make Conditional Negatives + RNS achieve the same CWA performance as the Classic strategy in the MF ontology (Figure 3.D).

The results for Soft Labeling are similar to Conditional Negatives, but with a much larger advantage on the open world metrics. It also received a gain in CWA performance when combined with RNS. In its best-performing MF, BP and CC models, the ratio of training negatives targeted by RNS was set to 10%, 19% and 28%, respectively. When we consider the OWA metrics, either alone or averaged with the CWA metrics, the Soft Labeling strategies (with or without RNS) are the only ones present in the top 5% of models (Table 4).

> **Figure 3.** Performance of the evidence representation strategies. Shapes represent different ontologies and colors represent different strategies. Each of the three metrics (MCC, AUPRC and Fmax) has a CWA and an OWA variant, which are represented on the vertical and horizontal axes, respectively. The plots in the second row represent the differences in performance between GO sub-ontologies. Dashed lines denote the start of the $P_{95}$ threshold. Full results are available in Appendix C. **A:** CWA MCC and OWA MCC. **B:** CWA AUPRC and OWA AUPRC. **C:** CWA Fmax and OWA Fmax. **D:** Overall CWA and OWA scores for MF models. **E:** Overall CWA and OWA scores for BP models. **F:** Overall CWA and OWA scores for CC models.
> *(Source figure: `figs/evi_rep_quality_small.png`)*

From the 72 combinations of soft labeling values tried, it was not clear if this higher performance resulted simply from having different values for different evidence types, or also from having relative weights that followed certain patterns. This motivated an additional experiment, focusing on what patterns in soft label values lead to better model performance.

### 3.2. Soft Labeling Schemes with a Clear Polarity Split Between Positive/Negative Annotations and Distinct Values for Virtual Negatives Result in Higher Performance

> **Figure 4.** Exploration of the effects of different soft labeling schemes on AFP tasks. **A:** Every soft label tested is a circle, with values shown on the horizontal axis. Different colors indicate different evidence types. The results for the different ontologies (MF, BP, CC) are in this same plot, but with Min-Max scaling applied to the Overall Score; **B:** The soft labeling schemes with the highest performance on the three ontologies; **C:** Evidence types and margins between them most correlated with AFP performance. Each feature has 3 bars, one per ontology. Benjamini-Hochberg adjusted $p$-values are also displayed; **D:** Lesser/Greater/Equal relationships between soft label values with the largest statistical significance (Normalized P-Value). Blue boxplots display Overall Score when the rule is true, orange represents when it is not. At the bottom, patterns found using the Apriori algorithm.
> *(Source figure: `figs/soft_optimization_relationships_small.png`)*

When we look at the distribution of all 300 tests (100 soft label configurations evaluated across MF, BP, and CC) in Figure 4.A, it becomes clear that the choice of soft label values has a strong impact on classification performance. In the lower portion of the plot (normalized scores below 40%), the different evidence types are heavily mixed across the entire 0.0 to 1.0 interval. As performance increases, a clear boundary emerges around the 0.5 midpoint, separating negative labels on the left from positive labels on the right. In the "Elite" tier (43 tests with normalized Overall Score $\geq$ 90%), this separation becomes almost complete: positive annotations remain above 0.5, with PHY+ concentrated closer to 1.0, while negative annotations stay below 0.5. However, simply keeping negatives below 0.5 and positives above 0.5 is not enough to guarantee high performance, as many configurations following this split still span a wide range of intermediate scores (roughly between 40% and 90%). This suggests that high performance relies on other patterns too. For example, within the negative side of this top-performing region, an internal grouping becomes visible, with evidence-based negatives (especially DE- and PHY-) clustered closer to 0.0 and virtual negatives (RF- and CD-) shifted toward higher intermediate values.

The analysis of correlation between soft label values and classification performance (Figure 4.C) indicates that the most important characteristics of a good configuration are: 1) low values for evidence-based negative annotations (especially the Derived Nots); 2) a large margin between virtual negatives (conditional or randomly sampled) and the positive annotations; 3) high values for phylogenetic and curated positive annotations; 4) a margin between evidence-based and virtual negative annotations. Having PHY+ and DE- as the most relevant labels is not a surprise, since they are the most frequent non-experimental evidence types for positive and negative annotations used in training (Figure 2), respectively.

When we look at the values of the Conditional Negative label, despite the low correlation between its values and the AFP performance, we see that CD-'s relative value (compared with other soft labels) is very significant (Figure 4.D). Several patterns show how important it is for CD- to be higher than other negative evidence types individually (A, D, H) or together with the Random Negatives (G, B). Another significant characteristic in this relative analysis is the split between negative and positive annotations (C, F), which is the most easily recognizable pattern in Figure 4.A, where the "Elite" tier tends to have purple/blue circles on the right side and other colors on the left.

When these atomic rules are combined through the Apriori algorithm, four minimal composite rules (R1 to R4, bottom of Figure 4.D) emerge, all showing strong statistical significance ($p$ between $1.5 \times 10^{-30}$ and $4.5 \times 10^{-15}$) and much higher, more consistent scores across all three ontologies. Taken together, these rules can be summarized by the general ordering: Experimental- (0.0) $<$ Real- $<$ RF- $<$ CD- $<$ 0.5 $<$ Pos $<$ Experimental+ (1.0). This scheme demonstrates the advantage of combining different evidence types along an ordered gradient of confidence, rather than treating them as equally valid or using soft label values without a clear semantic meaning.

### 3.3. PoolPaRTI and Composite Poolings Outperform Classical Functions

**Table 5.** Comparison of different pooling methods on DeepLoc and GO targets

| Pooling Method | DeepLoc | MF | CC | BP |
| :--- | :--- | :--- | :--- | :--- |
| Parti | 61.3% (+0.02) | 65.5% (+0.8) | 55.8% (+0.7) | 64.4% (+1.7) |
| Parti + Std + Max | 62.9% (+1.7) | 65.8% (+1.0) | 54.9% (-0.2) | 63.2% (+0.5) |
| Softmax + Std + Max | 62.7% (+1.5) | 65.8% (+1.1) | 54.6% (-0.5) | 62.2% (-0.5) |
| Mean + Std + Max | 62.8% (+1.5) | 65.3% (+0.6) | 54.8% (-0.2) | 61.9% (-0.8) |
| Softmax | 61.1% (-0.1) | 64.9% (+0.2) | 55.2% (+0.2) | 62.9% (+0.2) |
| *Mean (Baseline)* | *61.3% (-)* | *64.7% (-)* | *55.1% (-)* | *62.7% (-)* |
| Norm + Std + Max | 58.4% (-2.9) | 62.7% (-2.0) | 53.3% (-1.7) | 58.7% (-4.0) |
| Max | 56.6% (-4.6) | 62.9% (-1.8) | 53.3% (-1.7) | 59.8% (-2.9) |
| Norm | 52.8% (-8.4) | 57.1% (-7.6) | 47.5% (-7.6) | 58.2% (-4.5) |

*Note:* Values are the Overall Scores of each task. The values in parentheses indicate the difference relative to Mean Pooling (in percentage points). Mean Pooling is used as the baseline because of its widespread use in AFP projects.

Our evaluation of pooling methods directly challenges the widespread, uncritical adoption of Mean Pooling in AFP projects (Table 5). We identified large decreases in prediction performance when using L2 Normalization and Max pooling. Softmax pooling, one of the most common alternatives, was only 0.2% above the baseline on the GO tasks and -0.1% on DeepLoc. However, other strategies resulted in higher gains.

Combining either Mean, Softmax or PoolPaRTI with a concatenation of standard deviation and maximum embeddings increased performance, depending on the task. This concatenation method provided a more complete description of the distribution of residue values, capturing both the central tendency (Mean), the variability (standard deviation), and the most extreme values (Max). This extra information was particularly effective in increasing DeepLoc and MF prediction performance. In contrast, the usage of Std and Max poolings had little effect on the BP and CC performances. For BP and CC, PoolPaRTI (without additional concatenated features) showed itself to be a more robust method.

These findings strongly suggest that preserving the variance (Std) and extreme activation signals (Max) or creating smartly weighted poolings (PoolPaRTI) can provide better representations of residue-level protein features. In the published versions of the embedding datasets, because of storage limitations and computational costs, we only included four pre-computed poolings: Mean, PoolPaRTI, Std, and Max. These were kept as distinct columns, so that downstream users could combine them in the desired way, such as Mean, PoolPaRTI, (Mean + Std + Max) or (PoolPaRTI + Std + Max).

### 3.4. Larger Language Models Do Not Always Win: In Several PLM Families, Smaller Variants Matched or Outperformed Larger Ones

> **Figure 5.** Benchmarking of AFP tasks using different PLMs. **A:** Timeline of the progress of GBDT model performance across the 64 attempted parameter configurations. The line goes up when a parameter configuration results in an improvement over the previous best performance and stays horizontal when the new attempts do not result in improvement; **B:** An Efficiency Frontier plot. It shows the trade-off between the computational cost (Number of parameters) and the overall performance. This overall score is the average of the scores on the four tasks (DeepLoc, MF, CC, and BP), displayed on the vertical axis; **C:** The heatmap shows the performances of each model on each specific task. The "Embedding Width" and "Million Parameters" columns showcase the scale of such models. Each column of the heatmap is on its own color scale. Indigo indicates "worse" values and yellow indicates "better" values. Since larger embedding widths and parameter counts require more memory and computational time, more compact models are shown in bright orange and larger ones in purple.
> *(Source figure: `figs/plm_benchmarking_panel_light.png`)*

Similarly to what happened with the Evidence Representation experiment, the optimization of GBDT parameters converged very fast (Figure 5.A), with very few modifications in the ranking after 40 steps. The models were more successful at predicting molecular functions and the most difficult task was biological process prediction (Figure 5.C). In our selection of PLMs under 2 billion parameters, the Ankh family presented the highest performance on all prediction tasks, with Ankh-2 Large showing the best performance overall (Figure 5.B). When it comes to the smallest PLMs, ESM2 150 showed the highest performance.

In some families, such as E1 and ESMC, the larger variants performed the same or a little worse than the 300 million parameter variants. Newer versions of the same family did not always result in improvements. The ESM2 models had a slightly better performance than the ESMC models. In the Ankh family, the Ankh-2 Large model performed better than the Ankh Large model, but the Ankh3 Large model performed worse than all other models in the family.

Notably, the difference in overall performance between the ESM2 model of 149 million parameters and the Ankh-2 Large model of 1150 million parameters was just 4% in the overall score. This difference has a lot of variation between tasks. For predicting DeepLoc, the difference between them was just 2% and the Ankh Base model of just 737 million parameters had the same performance as Ankh Large 2. The analysis definitely shows a tendency for larger models to perform better, but there are exceptions to this trend and the difference in overall performance can be very small.

## 4. Discussion

The usage of Transformer-based language models in projects raises two main questions: which model to use and, since the output length increases with the number of tokens, how to pool fixed-length embeddings. In Automated Function Prediction, these input choices are paired with an equally important third question: how to represent incomplete and heterogeneous functional evidence in the target labels.

### 4.1. Rethinking Input Representations: Compact PLMs and Informative Pooling

The results of comparing the performance of larger PLMs with smaller PLMs were very counter-intuitive at first glance. One would expect that larger models with more parameters would always perform better, with significant differences. However, the larger models did not always perform better than the smaller models. In some cases, the larger models performed worse than the smaller models. Fournier et al. [16] (authors of the Amplify family of models) explored this question and they found that larger models tend to memorize the training data (overfitting effect) and lose the ability to generalize to new data. Their results suggest that PLMs have a tendency to saturate at masked language modeling when reaching around 350 million parameters. In Figure 5.B, this could describe what happens to Amplify, E1 and ESMC models. A notable exception is the Ankh family, where Ankh Large and Ankh-2 Large have higher performance than the smaller Ankh Base model, making it a good example of how to increase model size while avoiding the overfitting effect.

But we also have the case of Ankh-3 Large that showed worse results than smaller models on DeepLoc, MF and BP. Along with the results of ESMC (which succeeded ESM2), it is also clear that sometimes the new generation of models can be worse than the previous one on certain tasks. Instead of blindly increasing scale and costs, the quality of PLMs could instead be increased with better curation of training data and with improvements in overfitting prevention methods [16].

This effect may have been amplified in our experiments because of the classification algorithm used. Instead of training a classification head on top of the PLMs, we used a Gradient Boosting Decision Tree (GBDT) algorithm to create robust classifiers optimized for each different model, with more capacity than a single classification head to capture complex relationships between features. Smaller models also tend to have another advantage: since their embeddings are shorter, they create more compact representations, which can help downstream tasks. In addition, these compact representations reduce the memory and computational cost of any task using these embeddings. The Ankh-2 Large model, for example, has 1536 values in its embedding. The Ankh Base model has only 768 values, requiring half the memory, while providing almost the same performance in function prediction (Figure 5.C).

When experimenting with different pooling methods for the Ankh Base model, we found two main ways to increase performance beyond just averaging. The first one was to concatenate other features representing the variability and extreme values in the embeddings. The second one was to employ a pooling method designed with PLMs in mind, PoolPaRTI. The gains are relevant, but not groundbreaking - at around 0.7% to 1.7% depending on the task. These methods also come with additional computational costs. Concatenating the standard deviation and maximum features triples the size of the feature vector. PoolPaRTI needs access to attention weights, which are not always easily accessible depending on the framework being used. In our implementation we were only able to access these weights for all models by dropping flash-attention inference [55] and using classical "eager" inference, which requires more memory and has lower throughput. So, when resources are very limited, mean and softmax pooling remain solid choices.

### 4.2. Bridging Closed World and Open World Function Prediction Through Soft Labeling

PLM and pooling choices define the input data that is fed to the classification models. Our explorations in experiments 1 and 2 showed that smartly defining the other half, the representation of the output labels (evidence representation strategies), is also very important to AFP. The current standard framework for AFP evaluation revolves around closed-world assumptions. In these evaluations, unlabeled = negative evidence and actual negative evidence is ignored. This leads to a scenario where models are trained on very unbalanced datasets and are rewarded for making very conservative predictions (mostly assigning "negative" to everything). In the CWA metrics, the Classic evidence representation showed itself superior to the other approaches (especially for BP and CC). This is the expected behavior, given that the training labels perfectly match the assumptions of the evaluation.

With the Conditional Negatives strategy, which instead of considering all unlabeled Protein-Function pairs as negative makes only the "boundary" of known functions into virtual negatives, we saw that it is possible to improve on the OWA metrics, but with some losses in the CWA metrics. This was partly fixed by randomly sampling more negatives - which worked well for MF, but did not make much difference for CC (Figure 3.D, 3.E and 3.F).

With our proposal of the Soft Labeling strategy, we have shown that not only is it possible to create OWA-oriented models, but that these models can be better, because they reach nearly the same level of quality as classic models on CWA metrics and vastly surpass them on OWA evaluation metrics. This strategy is a way to train models that combine rule-based creation of balanced virtual negative statements (Conditional Negatives and RNS) with a semantically meaningful representation of different evidence types.

But this strategy depends on well-defined soft labels. Experiment 2 has shown that entirely random soft label values result in very poor models (Figure 4.A). Good labelings follow certain patterns, such as higher values for positive evidence, lower values for negative evidence, and margins between virtual negative statements and other evidence types. In the soft labeling schemes observed here, closeness to 0 indicates greater certainty of negative evidence, closeness to 1 indicates greater certainty of positive evidence, and values near 0.5 reflect greater uncertainty. We believe this is directly related to how Binary Cross Entropy operates on probabilities in $[0, 1]$: BCE is minimized when the predicted probability matches the target, so values near 0.5 balance positive and negative penalties toward a neutral decision boundary (logit 0), whereas values closer to 0 or 1 drive stronger class confidence. If another loss function were used, such as Mean Squared Error on signed targets, optimal labelings would likely involve centering soft labels around 0, with more extreme negative or positive values indicating greater certainty.

## 5. Conclusions

We looked at how three choices affect Automated Function Prediction: how functional evidence is represented, how token embeddings are pooled, and which protein language model is used. The tests covered the three GO ontologies and subcellular localization. Alongside the experiments, we released Release 2 of the Protein Dimension DB, which has fixed-length embeddings of all 574,627 UniProtKB/Swiss-Prot proteins from 13 open-weight PLMs, together with GO annotations grouped by evidence type. This means that others can reproduce and build on this work, but this dataset was also made available to power the training of new and better AFP tools.

Three things stand out for anyone building an AFP pipeline. The first is that leaving the Closed World Assumption behind is possible, and it pays off. Soft labeling combined with conditional and randomly sampled virtual negatives performed about the same as classic CWA training on closed-world metrics, and did much better on Open World metrics. But this only worked when the soft labels kept a coherent confidence gradient across positive, negative and virtual negative annotations. Arbitrary weights did not give the same result. The second is that the pooling method changes the results. Mean pooling is still a reasonable fallback when computing resources are tight, but PoolPaRTI and the concatenations that add standard deviation and maximum values captured more of the residue-level signal, with the best choice depending on the ontology. The third is that bigger PLMs are not automatically better. Among the models under two billion parameters that we tested, several of the smaller ones came close to the best overall performance while using less memory and producing smaller embeddings.

In short, better protein annotation depends as much on how we model the biological evidence as on how good the language model is.

These conclusions come with clear boundaries. The soft label values were picked empirically, for this dataset and this learning setup, so they should not be read as universal or as calibrated measures of how reliable each evidence type is. The lack of explicit negative annotations also continues to limit OWA evaluation. And because we trained over a thousand models to test so many configurations, the benchmarks used only a representative sample of 96 GO terms, plus the DeepLoc categories.

Next steps would be to apply OWA-oriented soft labeling to the whole Gene Ontology hierarchy, to test it with other loss functions and with classifiers other than gradient boosting trees, and to improve training data curation so that models generalize better for poorly characterized protein families. This would show how general these approaches really are, and would help make AFP benchmarks more faithful to the underlying biological evidence. We also hope the AFP community starts treating negative evidence, evidence representation and pooling as important modeling decisions, which have a tremendous impact on model performance.

## Author Contributions

- Pitágoras de Azevedo Alves Sobrinho: Conceptualization, methodology, software, validation, formal analysis, investigation, data curation, writing—original draft preparation, writing—review and editing, visualization;
- Tetsu Sakamoto: Conceptualization, methodology, resources, writing—review and editing;
- Wilfredo Figuerola Blanco: Conceptualization, methodology, resources, writing—review and editing, supervision;

All authors have readand agreed to the published version of the manuscript.

## Funding

This research received no external funding.

## Data Availability Statement

The input datasets used in this study are publicly available in the Protein Dimension DB 2 collection at HuggingFace: https://huggingface.co/collections/pitagoras-alves/protein-dimension-db-release-2. The code used to generate the datasets can be found at https://github.com/pentalpha/protein_dimension_db/tree/release_2. The benchmarking and analysis code can be found at https://github.com/pentalpha/plm_benchmarking. Tables with full results can be found in the Appendix sections.

## Acknowledgments

We thank the High-Performance Computing Center (NPAD) at UFRN for providing computational resources. The authors also acknowledge the use of Google Gemini 4 models for assistance in formatting and styling the illustrations (Figures 1 to 4), as well as the Gemini Notebooks feature for organizing and consulting reference articles. These tools were used strictly for visualization support and literature retrieval; all analyses, interpretations, and manuscript writing were performed solely by the authors.

## Conflicts of Interest

The authors declare no conflicts of interest.

## Abbreviations

The following abbreviations are used in this manuscript:

| Abbreviation | Definition |
| :--- | :--- |
| AFP | Automated Function Prediction |
| AUPRC | Area Under the Precision-Recall Curve |
| BCE | Binary Cross Entropy |
| BP | Biological Process |
| CAFA | Critical Assessment of Function Annotation |
| CC | Cellular Component |
| CWA | Closed World Assumption |
| FN | False Negative |
| FP | False Positive |
| GBDT | Gradient Boosting Decision Tree |
| GO | Gene Ontology |
| IA | Information Accretion |
| IC | Inferred by Curator |
| IEA | Inferred from Electronic Annotation |
| MCC | Matthews Correlation Coefficient |
| MF | Molecular Function |
| NaN | Not-a-Number |
| NAS | Non-traceable Author Statement |
| ND | No biological Data available |
| NLP | Natural Language Processing |
| OWA | Open World Assumption |
| PDDB | Protein Dimension DB |
| PLM | Protein Language Model |
| RNS | Random Negative Sampling |
| STD | Standard Deviation |
| TAS | Traceable Author Statement |
| TN | True Negative |
| TP | True Positive |
| TSNE | t-Distributed Stochastic Neighbor Embedding |

## Appendix A: Sampling of Proteins and Categories

The file *Appendix_A-Sampling_of_proteins_and_categories.xlsx* lists the target classes and protein train/test split used across the benchmarks in three sheets:

- *Sampled Classes*: the 111 target categories (32 MF, 32 BP, and 32 CC GO terms, plus 15 DeepLoc classes).
- *Sampled Train Proteins*: the 74,091 UniProt IDs assigned to the training set.
- *Sampled Test Proteins*: the 39,894 UniProt IDs assigned to the validation set.

## Appendix B: Evidence Representation: Timeline and TSNE Visualization

The file *Appendix_B-Evidence_Representation-timeline.png* presents the parameter optimization timeline and t-SNE projection of the evaluated configurations from Experiment 1 (Figure A1).

> **Figure A1.** **A1 to A3**: Vertical axis represents performance achieved (maximum since Config 1) and horizontal axis represents the number of configurations tried (from 0 to 72). Lines go up when a configuration improves upon the previous best one and stay flat when it does not. **B1 to B3:** TSNE dimensions were reduced from the parameter configuration used by each model, so that models with similar parameters are grouped together. The grayscale represents CWA (B1), OWA (B2) and Overall (B3) performance. Darker clusters represent higher performance.
> *(Source figure: `figs/Appendix_B-Evidence_Representation-timeline.png`)*

## Appendix C: Evidence Representation: All Statistical Results

The file *Appendix_C-Evidence_Representation-results.xlsx* contains the full benchmark outputs from Experiment 1 across two sheets:

- *Evi. Rep. Results by Ont.*: the best-performing parameter configuration and summary scores (Overall, OWA, and CWA) for each of the five strategies across MF, BP, and CC.
- *Evi. Rep. Results*: all 1,080 evaluated runs (360 per ontology), detailing individual OWA and CWA metrics (Fmax, MCC, AUPRC), aggregated scores, evaluation order, t-SNE coordinates, and parameter configurations.

## Appendix D: Soft Label Exploration: Statistical Analysis and Rule Mining

The file *Appendix_D-Soft_Label_Exploration.xlsx* reports the statistical and rule-mining results from Experiment 2 across four sheets:

- *1_Continuous_Features*: Spearman rank correlations and Benjamini–Hochberg adjusted $p$-values for raw soft labels and engineered group features (pooled and per ontology).
- *2_Boolean_Rules*: Mann–Whitney U test results, rank-biserial effect sizes, median score comparisons, and Elite-tier recall for each atomic ordering and separation rule.
- *3_All_300_Tests*: complete evaluation metrics, soft label weights, engineered margins, and rule flags for all 300 runs (100 soft-label sets across MF, BP, and CC).
- *4_Mined_Composite_Rules*: Apriori-mined composite rules with support, confidence, recall, lift, F1 score, and Benjamini–Hochberg adjusted Fisher's exact test $p$-values.

## Appendix E: Protein Language Model Benchmarking Results

The file *Appendix_E-PLM_Model_Tests.xlsx* provides the benchmark results for all 13 evaluated PLMs from Experiment 4 across two sheets:

- *results_best*: the highest-scoring GBDT configuration and Overall Score for each PLM across all four tasks (MF, BP, CC, and DeepLoc; 52 rows), along with model size and embedding/input dimensions.
- *results_all*: complete per-run records across evaluated parameter configurations, including model metadata, GBDT parameters, and all individual OWA, CWA, and overall performance metrics.

## References

1. Verli, H. *Bioinformática: da biologia à flexibilidade molecular*; Sociedade Brasileira de Bioquímica e Biologia Molecular, 2014.
2. Friedberg, I.; Radivojac, P.; Paolis, C.; Piovesan, D.; Joshi, P.; Reade, W.; Howard, A. CAFA 5 Protein Function Prediction, 2023.
3. The Gene Ontology Consortium. The Gene Ontology knowledgebase in 2026. *Nucleic Acids Research* 2026, 54, D1779–D1792. https://doi.org/10.1093/nar/gkaf1292
4. Alves Sobrinho, P.d.A.; Sakamoto, T.; Figuerola, W.B. Protein Dimension DB: A Unified Protein Repository for Representation Learning and Functional Analysis. In *Proceedings of the Bioinformatics and Computational Biology: 21st Brazilian Conference, X-Meeting 2025*, João Pessoa, Brazil, June 3–6, 2025; Springer, 2025.
5. Jumper, J.; Evans, R.; Pritzel, A.; Green, T.; Figurnov, M.; Ronneberger, O.; Tunyasuvunakool, K.; Bates, R.; Žídek, A.; Potapenko, A.; et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 2021, 596, 583–589.
6. Mansoor, S.; Baek, M.; Juergens, D.; Watson, J.L.; Baker, D. Accurate mutation effect prediction using RoseTTAFold. *bioRxiv* 2022, 2022–11.
7. Lee, C.; Su, B.H.; Tseng, Y.J. Comparative studies of AlphaFold, RoseTTAFold and Modeller: a case study involving the use of G-protein-coupled receptors. *Briefings in Bioinformatics* 2022, 23, bbac308.
8. Vu, T.T.D.; Jung, J. Protein function prediction with gene ontology: from traditional to deep learning models. *PeerJ* 2021, 9, e12019.
9. Tiittanen, H.; Holm, L.; Törönen, P. Optimizing InterProScan representation generates a surprisingly good protein function prediction method. *bioRxiv* 2022, 2022–08.
10. Ramola, R.; De Paolis Kaluza, M.C.; Piovesan, D.; Peng, Y.; Joshi, P.; Mehdiabadi, M.; Quaglia, F.; Pancsa, R.; Chemes, L.B.; Ahmadi, M.; et al. On the state of protein function prediction: a report on the fourth CAFA challenge. *bioRxiv* 2026.
11. Heinzinger, M. *How to speak protein? — Representation learning for protein prediction*. PhD thesis, Technische Universität München, 2022.
12. Jeffery, C.J. Current successes and remaining challenges in protein function prediction. *Frontiers in Bioinformatics* 2023, 3, 1222182.
13. Huntley, R.P.; Sawford, T.; Mutowo-Meullenet, P.; Shypitsyna, A.; Bonilla, C.; Martin, M.J.; O'Donovan, C. The GOA database: gene ontology annotation updates for 2015. *Nucleic Acids Research* 2015, 43, D1057–D1063.
14. Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A.N.; Kaiser, Ł.; Polosukhin, I. Attention is all you need. *Advances in Neural Information Processing Systems* 2017, 30.
15. Wang, L.; Li, X.; Zhang, H.; Wang, J.; Jiang, D.; Xue, Z.; Wang, Y. A comprehensive review of protein language models. *arXiv preprint arXiv:2502.06881* 2025.
16. Fournier, Q.; Vernon, R.M.; Van Der Sloot, A.; Schulz, B.; Chandar, S.; Langmead, C.J. Protein language models: is scaling necessary? *bioRxiv* 2024, 2024–09.
17. Vieira, L.C.; Handojo, M.L.; Wilke, C.O. Medium-sized protein language models perform well at transfer learning on realistic datasets. *Scientific Reports* 2025, 15, 21400.
18. Friedberg, I.; Radivojac, P.; Thomas, P.D.; Phan, A.; Kaluza, M.C.D.P.; Piovesan, D.; Joshi, P.; Mungall, C.; Plomecka, M.; Reade, W.; et al. CAFA 6 Protein Function Prediction. https://www.kaggle.com/competitions/cafa-6-protein-function-prediction, 2025. Kaggle.
19. Chervov, A.; Vakhrushev, A.; Fironov, S.; Martignetti, L. ProtBoost: protein function prediction with Py-Boost and Graph Neural Networks–CAFA5 top2 solution. *arXiv preprint arXiv:2412.04529* 2024.
20. Chua, Z.M.; Rajesh, A.; Sinha, S.; Adams, P.D. PROTGOAT: Improved automated protein function predictions using Protein Language Models. *bioRxiv* 2024, 2024–04.
21. Tartici, A.; Nayar, G.; Altman, R.B. Pool PaRTI: a PageRank-based pooling method for identifying critical residues and enhancing protein sequence representations. *Bioinformatics* 2025, 41, btaf330. https://doi.org/10.1093/bioinformatics/btaf330
22. NaderiAlizadeh, N.; Singh, R. EvoPool: Evolution-Guided Pooling of Protein Language Model Embeddings. *bioRxiv* 2026. https://doi.org/10.64898/2026.02.02.703349
23. Dessimoz, C.; Škunca, N.; Thomas, P.D. CAFA and the open world of protein function predictions. *Trends in Genetics* 2013, 29, 609–610.
24. Warwick Vesztrocy, A.; Dessimoz, C. Benchmarking gene ontology function predictions using negative annotations. *Bioinformatics* 2020, 36, i210–i218.
25. Thomas, P.D.; Wood, V.; Mungall, C.J.; Lewis, S.E.; Blake, J.A.; Consortium, G.O. On the use of gene ontology annotations to assess functional similarity among orthologs and paralogs: a short report. *PLoS Computational Biology* 2012, 8, e1002386.
26. Youngs, N.; Penfold-Brown, D.; Bonneau, R.; Shasha, D. Negative example selection for protein function prediction: the NoGO database. *PLoS Computational Biology* 2014, 10, e1003644.
27. Fu, G.; Wang, J.; Yang, B.; Yu, G. NegGOA: negative GO annotations selection using ontology structure. *Bioinformatics* 2016, 32, 2996–3004.
28. Makrodimitris, S.; Van Ham, R.C.; Reinders, M.J. Automatic gene function prediction in the 2020s. *Genes* 2020, 11, 1264.
29. yuanlao153. 3rd place solution. Kaggle Competition Writeup, 2026. CAFA 6 Protein Function Prediction.
30. Mikolov, T.; Chen, K.; Corrado, G.; Dean, J. Efficient estimation of word representations in vector space. *arXiv preprint arXiv:1301.3781* 2013.
31. Yang, Z.; Ding, M.; Huang, T.; Cen, Y.; Song, J.; Xu, B.; Dong, Y.; Tang, J. Does negative sampling matter? A review with insights into its theory and applications. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 2024, 46, 5692–5711.
32. Llewellyn, R.; Eisenberg, D.S. Annotating proteins with generalized functional linkages. *Proceedings of the National Academy of Sciences* 2008, 105, 17700–17705.
33. Götz, S.; García-Gómez, J.M.; Terol, J.; Williams, T.D.; Nagaraj, S.H.; Nueda, M.J.; Robles, M.; Talón, M.; Dopazo, J.; Conesa, A. High-throughput functional annotation and data mining with the Blast2GO suite. *Nucleic Acids Research* 2008, 36, 3420–3435.
34. Ødum, M.T.; Teufel, F.; Thumuluri, V.; Almagro Armenteros, J.J.; Johansen, A.R.; Winther, O.; Nielsen, H. DeepLoc 2.1: multilabel membrane protein type prediction using protein language models. *Nucleic Acids Research* 2024, 52, W215–W220.
35. Langer, B.E.; Amaral, A.; Baudement, M.O.; Bonath, F.; Charles, M.; Chitneedi, P.K.; Clark, E.L.; Di Tommaso, P.; Djebali, S.; Ewels, P.A.; et al. Empowering bioinformatics communities with Nextflow and nf-core. *Genome Biology* 2025, 26, 228. https://doi.org/10.1186/s13059-025-03673-9
36. Sakamoto, T.; Ortega, J.M. Taxallnomy: an extension of NCBI Taxonomy that produces a hierarchically complete taxonomic tree. *BMC Bioinformatics* 2021, 22, 388. https://doi.org/10.1186/s12859-021-04304-3
37. Boutet, E.; Lieberherr, D.; Tognolli, M.; Schneider, M.; Bairoch, A. UniProtKB/Swiss-Prot. In *Plant Bioinformatics: Methods and Protocols*; Edwards, D., Ed.; Humana Press: Totowa, NJ, 2008; Vol. 406, pp. 89–112. https://doi.org/10.1007/978-1-59745-535-0_4
38. Kalamkar, D.; Mudigere, D.; Mellempudi, N.; Das, D.; Banerjee, K.; Avancha, S.; Vooturi, D.T.; Jammalamadaka, N.; Huang, J.; Yuen, H.; et al. A Study of BFLOAT16 for Deep Learning Training, 2019, arXiv:1905.12322. https://doi.org/10.48550/arXiv.1905.12322
39. Vohra, D. Apache Parquet. In *Practical Hadoop Ecosystem: A Definitive Guide to Hadoop-Related Frameworks and Tools*; Springer, 2016; pp. 325–335.
40. Piovesan, D.; Zago, D.; Joshi, P.; De Paolis Kaluza, M.C.; Mehdiabadi, M.; Ramola, R.; Monzon, A.M.; Reade, W.; Friedberg, I.; Radivojac, P.; et al. CAFA-evaluator: a Python tool for benchmarking ontological classification methods. *Bioinformatics Advances* 2024, 4, vbae043.
41. Chicco, D.; Jurman, G. The Matthews correlation coefficient (MCC) should replace the ROC AUC as the standard metric for assessing binary classification. *BioData Mining* 2023, 16, 4.
42. Saito, T.; Rehmsmeier, M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE* 2015, 10, e0118432.
43. Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* 2011, 12, 2825–2830.
44. Iosipoi, L.; Vakhrushev, A. Sketchboost: Fast gradient boosted decision tree for multioutput problems. *Advances in Neural Information Processing Systems* 2022, 35, 25422–25435.
45. Vakhrushev, A.; Iosipoi, L.; Kupriyanov, S. Py-Boost Tutorial 4: Handle Null Targets. https://github.com/sb-ai-lab/Py-Boost/blob/master/tutorials/Tutorial_4_Handle_null_targets.ipynb, 2025. Py-Boost version 0.5.2. Accessed: 2026-10-07.
46. Elnaggar, A.; Essam, H.; Salah-Eldin, W.; Moustafa, W.; Elkerdawy, M.; Rochereau, C.; Rost, B. Ankh: Optimized protein language model unlocks general-purpose modelling. *bioRxiv* 2023, 2023–01.
47. Heinzinger, M.; Weissenow, K.; Sanchez, J.G.; Henkel, A.; Mirdita, M.; Steinegger, M.; Rost, B. Bilingual language model for protein sequence and structure. *NAR Genomics and Bioinformatics* 2024, 6, lqae150.
48. Gommers, R.; Virtanen, P.; Haberland, M.; Burovski, E.; Reddy, T.; Weckesser, W.; Oliphant, T.E.; Cournapeau, D.; Nelson, A.; Roy, P.; et al. scipy/scipy: SciPy 1.15.0. *Zenodo* 2024. https://doi.org/10.5281/zenodo.14593523
49. Hallee, L.; Bichara, D.; Gleghorn, J.P. FastPLMs: Fast, efficient protein language model inference from Hugging Face AutoModel, 2024. https://doi.org/10.57967/hf/3726
50. Wolf, T.; Debut, L.; Sanh, V.; Chaumond, J.; Delangue, C.; Moi, A.; Cistac, P.; Rault, T.; Louf, R.; Funtowicz, M.; et al. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 2020, pp. 38–45.
51. Lin, Z.; Akin, H.; Rao, R.; Hie, B.; Zhu, Z.; Lu, W.; Smetanin, N.; Verkuil, R.; Kabeli, O.; Shmueli, Y.; et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 2023, 379, 1123–1130.
52. Alsamkary, H.; Elshaffei, M.; Elkerdawy, M.; Elnaggar, A. Ankh3: Multi-task pretraining with sequence denoising and completion enhances protein representations. *arXiv preprint arXiv:2505.20052* 2025.
53. Jain, S.; Beazer, J.; Ruffolo, J.A.; Bhatnagar, A.; Madani, A. E1: Retrieval-augmented protein encoder models. *bioRxiv* 2025, 2025–11.
54. Candido, S.; Hayes, T.; Derry, A.; Rao, R.; Lin, Z.; Verkuil, R.; Wu, B.Z.; Lee, J.S.; Bruguera, E.S.; Keval, J.A.; et al. Language modeling materializes a world model of protein biology. *bioRxiv* 2026, 2026–06.
55. Dao, T.; Fu, D.; Ermon, S.; Rudra, A.; Ré, C. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems* 2022, 35, 16344–16359. https://doi.org/10.52202/068431-1189

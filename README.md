# Proteo-Prism

Evolução modular do **MF-Swarm** para predição automatizada de funções de proteínas (Gene Ontology — MF, BP, CC — e localização subcelular DeepLoc) a partir dos embeddings e anotações do **Protein Dimension DB (PDDB 2)**.

## Ambiente

Interpretador Python do projeto:

```bash
./env/bin/python
```

## Estrutura do Projeto

- `bin/` — Scripts CLI executáveis e o pacote interno `bin/proteo_prism/`
- `experiment_scripts/` — Scripts de alto nível que orquestram chamadas aos utilitários em `bin/`
- `data/` — Dados locais baixados do PDDB 2 (`data/pddb2/*.parquet`), grafo GO (`data/go-basic.obo`), tabela de Information Accretion (`data/go_ia.tsv`), datas de publicação Swiss-Prot (`data/swissprot_dates.parquet`) e mapeamento/clusters UniRef90 sem sequências (`data/swissprot_idmapping.parquet`, `data/uniref90_clusters.parquet`)
- `external_tools/` — Ferramentas externas integradas (`external_tools/InformationAccretion`)
- `knowledgebase/` — Artigos de referência (`articles/`) e código legado para consulta (`projects/`)
- `outputs/` — Artefatos gerados (`go_clusterings/`, `splits/`, `experiments/`, `reports/`)

## Pipeline Atual

### Clustering de termos GO no espaço `Freq × IA` (FuncA)

O script `experiment_scripts/generate_go_clustering.sh` garante o download dos dados do PDDB 2 (`bin/download_data.py`), o cálculo do Information Accretion (`bin/compute_ia.py`) e a execução do agrupamento (`bin/cluster_go_terms.py`):

```bash
bash experiment_scripts/generate_go_clustering.sh 40 64 128
```

Ou chamando diretamente o CLI Python:

```bash
./env/bin/python bin/cluster_go_terms.py \
  --min-proteins 40 \
  --min-cluster-size 64 \
  --max-cluster-size 128
```

Saídas geradas em `outputs/go_clusterings/clustering-{MIN_PROTEINS}-{MIN_C_SIZE}-{MAX_C_SIZE}/`:
- `clusters.json` — Definição completa dos clusters por ontologia (lista de termos, `ia_min`, `ia_mean`, `ia_max`, estatísticas de frequência e cobertura de proteínas)
- `clustering_overview.png` — Mapa comparativo `Freq × IA` das ontologias avaliadas
- `clustering_mf.png`, `clustering_bp.png`, `clustering_cc.png` — Mapas individuais `Freq × IA` e perfil de tamanho/IA por cluster
- `clustered_terms.parquet` e `eligible_proteins.parquet` — Tabelas auxiliares em Parquet para consumo direto nas etapas seguintes

### Amostragem temporal e divisão por homologia UniRef90 (Funcb)

O script `experiment_scripts/generate_protein_split.sh` baixa/reutiliza os metadados de publicação Swiss-Prot e o arquivo `idmapping_selected.tab.gz` (cache em `/tmp/proteo_prism/idmapping_selected.tab.gz`, salvando apenas os registros Swiss-Prot filtrados em `data/`), realiza o *time-split* cronológico entre Treino e Teste e particiona o Treino em `N_SPLITS` folds disjuntos por cluster UniRef90 usando `StratifiedGroupKFold` (`scikit-learn`):

```bash
bash experiment_scripts/generate_protein_split.sh 0.10 5
```

Saídas geradas em `outputs/splits/protein_split-test_perc={TEST_PERC}-splits={N_SPLITS}-{DATE}/`:
- `protein_splits.parquet` — Tabela completa por proteína (`id`, `partition`, `split_id`, `date_created`, `uniref90_id`, flags de presença em MF/BP/CC/DeepLoc e evidências negativas)
- `train_ids.txt`, `test_ids.txt` e `split_0_ids.txt` .. `split_{N_SPLITS-1}_ids.txt` — Listas de IDs UniProt por partição
- `split_summary.json` — Parâmetros, data de corte cronológico, contagens por ontologia/cluster e checagens de integridade (vazamento inter-fold = 0)
- `split_mosaic.png` — Figura mosaico (Marimekko) explicando a composição funcional, o corte temporal Swiss-Prot e a distribuição dos clusters UniRef90 entre todas as partições

### Clusters significativos, datasets semi-prontos e Treinamento — Fase 1

1. **Seleção de clusters significativos (`significant<k>.json`):** seleciona $k$ clusters representativos via PAM $k$-Medoids no espaço padronizado `log10(freq_mean) × ia_mean`, salvando diretamente na pasta do clustering:

```bash
./env/bin/python bin/select_significant_clusters.py \
  --clustering-dir outputs/go_clusterings/clustering-40-24-32 \
  --n-select 1
```

2. **Preparação de features e targets semi-prontos (`prepared_features/` e `prepared_targets/`):** materializa Parquets por split (`fold_0..4_{train,val}.parquet` e `test.parquet`) contendo os embeddings `esm2_150` (`mean`, `parti`, `std`, `max`) e matrizes de targets alinhadas na mesma ordem de proteínas:

```bash
./env/bin/python bin/prepare_training_datasets.py \
  --clustering-dir outputs/go_clusterings/clustering-40-24-32 \
  --significant-k 1
```

3. **Pipeline de Treinamento — Fase 1 (`MF`, `BP`, `CC` e `DEEPLOC`):** executa o treinamento 5-fold com Py-Boost (GPU), *soft labeling*, *conditional negatives*, subamostragem de linhas `all-NaN` no treino (`0.05 × n_not_all_nan`) seguida de RNS com semente fixa (mantendo 100% das linhas em validação e teste), salvamento incremental por split, gráficos de progresso em tempo real e geração automática de `stats.json` e relatório Markdown em `outputs/reports/`:

```bash
bash experiment_scripts/run_phase1_training.sh
```

### Inferência em CPU (`bin/predict.py`) e Empacotamento de Model Release (`bin/build_model_release.py`)

1. **Predição completa em CPU (`bin/predict.py`):** executa extração de embeddings do PLM (`ESM2` / `Ankh2`), autoencoders de contexto biológico (`InterPro` e `Taxallnomy`), features físico-químicas discretizadas na sequência completa, inferência nos meta-modelos ONNX (`MF`, `BP`, `CC`, `DEEPLOC`) e propagação hierárquica no grafo GO, gerando o arquivo `predictions.tsv` de 8 colunas (`protein_id`, `prediction_score`, `task`, `class_code`, `class_name`, `class_overall_score`, `class_owa_score`, `class_cwa_score`, filtrável via `--min-overall-score`) e Parquets por tarefa:

```bash
~/.conda/envs/pprism_cpu/bin/python bin/predict.py \
  --fasta my_proteins.fasta \
  --interpro-input my_interproscan.tsv \
  --taxid-input my_taxids.tsv \
  --onnx-models-dir outputs/experiments/<experimento>/onnx_models \
  --output-dir outputs/my_predictions \
  --min-overall-score 0.50 \
  --local-files-only
```

2. **Empacotamento de Model Release auto-encapsulada (`outputs/releases/`):** copia apenas o conjunto mínimo de arquivos Python necessários para inferência em CPU, definições de ambiente (`env/environment.yml` e `env/requirements.txt`), modelos ONNX, PLM, autoencoders, arquivos de referência (`refs/`) e exemplos (`examples/`):

```bash
~/.conda/envs/pprism_cpu/bin/python bin/build_model_release.py \
  --experiment-dir outputs/experiments/<experimento> \
  --release-name proteo-prism-base \
  --release-line base
```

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
- `data/` — Dados locais baixados do PDDB 2 (`data/pddb2/*.parquet`), grafo GO (`data/go-basic.obo`) e tabela de Information Accretion (`data/go_ia.tsv`)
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

# Adaptação para NPAD (Slurm) — Guia Técnico & Handoff para a Fase B

Este documento registra tudo o que foi implementado na **Fase A (preparação local)** da adaptação do **Proteo-PRISM** para execução distribuída no supercomputador **NPAD** (Slurm), explicando a arquitetura, as garantias de concorrência/retomada e o passo a passo exato de validação para o agente que atuará diretamente no NPAD (**Fase B**).

---

## 1. Visão Geral da Arquitetura

A pipeline de treinamento da Fase 1 foi adaptada para operar em **três estágios desacoplados**, permitindo paralelizar o treinamento das diferentes ontologias/tarefas (`MF`, `BP`, `CC`, `DEEPLOC`) em **jobs Slurm separados** (cada um com 1 GPU de 16 GB na partição `gpu-8-v100`) compartilhando com segurança a **mesma pasta de experimento** (`outputs/experiments/<experiment_name>/`):

```text
[Nó de Login NPAD — dentro de tmux/screen]
  │
  ├─ 1) Preparação única (`train_phase1_classifiers.py --prepare-only`)
  │     • Verifica/baixa dados PDDB 2 + `go-basic.obo` + `emb.physic_features.parquet`
  │     • Garante split (`protein_splits.parquet`), clustering (`clustering-40-24-48`)
  │       e `significant_rep_*.json`
  │     • Gera Parquets semi-prontos (`prepared_features/` e `prepared_targets/`)
  │     • Grava `<exp_dir>/experiment_config.json` (contrato congelado do experimento)
  │
  ├─ 2) Supervisão paralela (`bin/npad_slurm_orchestrator.py`)
  │     Submete até 4 jobs Slurm independentes em paralelo (`gpu-8-v100`):
  │       ├── sbatch ... phase1_ontology_worker.slurm <exp_dir> MF
  │       ├── sbatch ... phase1_ontology_worker.slurm <exp_dir> BP
  │       ├── sbatch ... phase1_ontology_worker.slurm <exp_dir> CC
  │       └── sbatch ... phase1_ontology_worker.slurm <exp_dir> DEEPLOC
  │
  │     Em cada job GPU:
  │       • Pré-diagnóstico rápido de `nvidia-smi` + `cupy` (se falhar → grava nó em
  │         `<exp_dir>/bad_nodes.jsonl` e sai com código `42` em <5s)
  │       • Executa `train_phase1_classifiers.py --experiment-dir <exp_dir> --tasks <TASK> --skip-download`
  │       • Pula clusters e splits já concluídos no disco (`[resume-skip]`)
  │
  └─ 3) Finalização unificada (`train_phase1_classifiers.py --experiment-dir <exp_dir> --finalize-only`)
        • Agrega todos os `validation_metrics/<cluster_id>_cluster_summary.json` das 4 tarefas
        • Gera `stats.json`, `figures/phase1_metrics_summary.png`, `figures/perf_ia_freq_*.png`,
          relatório em `outputs/reports/<experiment_name>.md` (e `--export-onnx` opcional)
```

---

## 2. O Que Foi Implementado na Fase A

### 2.1. Integração Completa de `data/refs/best_extra_features.json`
Complementar a `data/refs/best_poolings.json`, o novo arquivo `data/refs/best_extra_features.json` define quais blocos de features auxiliares são concatenados **por tarefa** após os poolings do PLM:

| Tarefa | Poolings (`best_poolings.json`) | Features Extras (`best_extra_features.json`) |
|---|---|---|
| **MF** | `parti`, `std`, `max` | `interpro`, `taxid` |
| **BP** | `parti` | `interpro`, `taxid` |
| **CC** | `parti` | `interpro`, `taxid`, `physic_core6_5bins` |
| **DEEPLOC** | `parti`, `std`, `max` | `[]` *(apenas embeddings do PLM)* |

Arquivos atualizados para consumir `best_extra_features.json` automaticamente:
- `bin/proteo_prism/phase1_data.py`: função `load_best_extra_features(...)`.
- `bin/train_phase1_classifiers.py`: aplica a receita por tarefa quando `--extra-features` não é passado explicitamente e grava `extra_features_by_task` em `experiment_config.json` e `stats.json`.
- `bin/prepare_training_datasets.py`: inclui automaticamente a união de todas as colunas listadas em `best_extra_features.json` ao gerar `prepared_features/`.
- `bin/proteo_prism/hf_pddb2.py`, `bin/proteo_prism/gpu_metamodel.py`, `bin/proteo_prism/onnx_metamodel.py`: suportam `physic_core6_5bins` / `physic_core8_4bins` e usam `best_extra_features.json` como fallback padrão na inferência/exportação.

### 2.2. Compatibilidade com Nomenclatura de Embeddings no NPAD
No projeto `plm_benchmarking` no NPAD, os embeddings da release 2 em `/home/pdaasobrinho/scratch/release_2/` seguem o padrão `emb.<plm_tag>_<pooling>.parquet` (ex.: `emb.esm2_150_parti.parquet`), enquanto o download do Hugging Face gera `<plm_tag>.<pooling>.parquet`.
Os módulos abaixo agora resolvem **transparentemente** ambos os padrões (nesta ordem: `<plm_tag>.<col>.parquet` → `emb.<plm_tag>_<col>.parquet` → `emb.<plm_tag>.<col>.parquet`):
- `bin/proteo_prism/prepared_datasets.py`
- `bin/proteo_prism/hf_pddb2.py`
- `bin/download_data.py` (também ganhou suporte a `--data-dir`)

Isso permite criar symlinks de `/home/pdaasobrinho/scratch/release_2/emb.esm2_150_*.parquet` (e `emb.interpro_autoencoded.parquet`, `emb.taxid_autoencoded.parquet`) diretamente para `data/pddb2/` sem precisar baixar 5 GB novamente do Hugging Face.

### 2.3. Retomada Idempotente (Split & Cluster) e Concorrência Segura em Disco
Alterações em `bin/train_phase1_classifiers.py`, `bin/train_single_split_gbdt.py` e `bin/proteo_prism/progress_tracker.py`:
- **Novas flags CLI em `bin/train_phase1_classifiers.py`**:
  - `--experiment-dir <path>`: usa/retoma uma pasta específica de experimento. Se `<path>/experiment_config.json` já existir, os parâmetros congelados (clustering, splits, `extra_features_by_task`, `planned_tasks`, etc.) são carregados automaticamente dele — evitando qualquer divergência entre jobs Slurm.
  - `--resume`: busca automaticamente o experimento incompleto mais recente em `outputs/experiments/` (tem `experiment_config.json`, não tem `stats.json`) com a mesma assinatura de parâmetros.
  - `--planned-tasks MF BP CC DEEPLOC`: declara o conjunto completo de tarefas do experimento compartilhado.
  - `--prepare-only`: prepara tudo no nó de login (inclusive rodando `bin/build_physic_features.py` se `emb.physic_features.parquet` faltar para `CC`) e encerra sem importar CuPy/Py-Boost.
  - `--finalize-only`: agrega todos os clusters concluídos em `stats.json`, gráficos e relatório Markdown.
  - `--skip-download`: impede tentativas de rede em nós computacionais offline (e mesmo sem a flag, se todos os arquivos locais já existirem, `download_data.py` é pulado automaticamente).
- **Retomada em dois níveis**:
  - **Cluster concluído**: se `validation_metrics/<cid>_cluster_summary.json`, `predictions/<cid>_{val,test}_preds.parquet` e os `models/<cid>/fold_<k>.joblib` existem → `[resume-skip] Group ...`.
  - **Split concluído dentro de cluster interrompido por timeout**: se `runs/<cid>/split_<k>/split_summary.json`, `val_ids.json`, `val_pred.npy`, `test_pred.npy` e `fold_<k>.joblib` existem → `[resume-skip] Split ...`, recarregando do disco e treinando apenas os splits restantes.
- **Zero colisões em Lustre/NFS entre jobs concorrentes**:
  - Todas as escritas atômicas usam nomes temporários únicos por `.<nome>.<hostname>.<pid>.<tid>.tmp` antes de `os.replace`.
  - Logs de workers concorrentes vão para arquivos disjuntos: `training_prepare.log`, `training_MF.log`, `training_BP.log`, `training_CC.log`, `training_DEEPLOC.log`, `training_finalize.log`.
  - Cada cluster salva seu próprio resumo independente em `validation_metrics/<cluster_id>_cluster_summary.json`.
  - `OverallProgressTracker.sync_from_disk(...)` e `rebuild_incremental_val_metrics(...)` reconstroem `overall_progress.{json,txt,png}` e `validation_metrics_incremental.json` lendo os artefatos disjuntos do disco — nenhum worker sobrescreve o progresso de outra ontologia.
  - Enquanto outras ontologias ainda estiverem rodando, o worker que terminar grava `stats_partial.json` e libera a GPU; `stats.json` + relatório só são gerados quando 100% dos clusters de todas as `planned_tasks` estiverem no disco.

### 2.4. Worker Slurm e Orquestrador no Nó de Login
- **`experiment_scripts/npad/phase1_ontology_worker.slurm`**:
  - Padrão `#SBATCH`: `--partition=gpu-8-v100`, `--gpus-per-node=1`, `--cpus-per-task=10`, `--mem=42G`, `--time=10:00:00`, `--output=logs/%x_%j.out` (todos sobrescrevíveis pelo orquestrador).
  - Carrega `module load ${NPAD_CUDA_MODULE:-compilers/nvidia/cuda/12.6}` e resolve Python na ordem: `NPAD_PYTHON_BIN` → `NPAD_CONDA_ENV` → `./env/bin/python` → `conda activate pyboost`.
  - **Pré-diagnóstico rápido de GPU/`nvidia-smi`**: executa `timeout 20s nvidia-smi` e um teste curto de `subprocess.check_output(["nvidia-smi", "-L"])` + alocação CuPy na GPU 0. Se falhar, registra timestamp/job/nó em `<exp_dir>/bad_nodes.jsonl` e `<exp_dir>/bad_nodes.txt` e encerra imediatamente com **exit code `42`** antes de tocar nos arquivos de treinamento.
- **`bin/npad_slurm_orchestrator.py`** *(inspirado em `plm_benchmarking/launch_npad.py`)*:
  - Executa `--prepare-only` (com auto-resume por padrão; use `--fresh` para forçar novo experimento) no nó de login.
  - Submete e monitora cada ontologia **independentemente** (se `MF` falhar em 5s num nó ruim enquanto `BP` está rodando há 3h num nó bom, `MF` é re-enfileirado sem esperar `BP` terminar).
  - **Falha rápida (`nvidia-smi` / <120s sem progresso)**: aplica cooldown exponencial (`120s`, `180s`, `270s`, ..., teto `600s`), inclui `--exclude=<últimos_nós_ruins>` (limitado a `--max-excluded-nodes 3` para nunca travar a partição) e possui circuit-breaker (`--max-fast-fails-per-task 15`) caso haja erro real de código/ambiente.
  - **Timeout normal de parede (`10:00:00`)**: detecta que o job saiu do `squeue` com progresso (ou rodou >=120s), zera o contador de falhas rápidas e re-submete imediatamente na mesma `<exp_dir>`.
  - **Finalização**: quando todas as tarefas chegam a 100%, roda `--finalize-only` no nó de login.
- **Wrappers prontos**:
  - `experiment_scripts/npad/launch_phase1_npad.sh`: lançamento padrão (`24-48`, `rep_perc=0.08`, `MF BP CC DEEPLOC`, `best_extra_features.json`).
  - `experiment_scripts/npad/smoke_test_npad.sh`: teste ponta a ponta rápido (`rep_perc=0.005`, 1 cluster por ontologia, `--time=01:00:00`).

---

## 3. Checklist Passo a Passo para o Agente da Fase B (no NPAD)

Execute os passos abaixo **no nó de login do NPAD**, na raiz do repositório `proteo-prism`:

### Passo 1 — Conferir Ambiente, Módulos, Partições e Dados
```bash
# 1. Verificar partições GPU disponíveis e nomes de nós no NPAD
sinfo -p gpu-8-v100,gpu-4-a100,gpu-4-h200 -o "%P %a %l %D %t %N"

# 2. Verificar módulo CUDA e ambiente Python/Conda (`pyboost` ou `./env`)
module avail compilers/nvidia/cuda 2>&1 | head -n 30
conda env list || true
ls -la env/bin/python 2>/dev/null || true

# 3. Verificar se o ambiente Python no NPAD tem todas as dependências (polars, py_boost, cupy, biopython, scikit-learn, matplotlib, joblib)
conda activate pyboost   # ou source env/bin/activate
python -c "import polars, numpy, scipy, sklearn, matplotlib, joblib, Bio; print('CPU deps OK')"
```
> **Nota**: No nó de login normalmente **não** há GPU — não se preocupe se `cupy`/`py_boost` só funcionarem dentro do nó computacional GPU. Confirme apenas que `py_boost` e `cupy` estão instalados no ambiente (`pip list | grep -E "py-boost|cupy|polars|biopython"`).

### Passo 2 — Reaproveitar Dados PDDB 2 do Scratch do NPAD (se disponíveis)
Antes de baixar dados da internet, verifique se os arquivos da release 2 já existem no NPAD (como em `/home/pdaasobrinho/scratch/release_2` ou `/home/pdaasobrinho/data/dimension_db/release_2`):
```bash
ls -lh /home/pdaasobrinho/scratch/release_2/ 2>/dev/null || true
mkdir -p data/pddb2

# Se `emb.esm2_150_{mean,parti,std,max}.parquet`, `emb.interpro_autoencoded.parquet`
# ou `emb.taxid_autoencoded.parquet` já estiverem no scratch, crie symlinks em `data/pddb2/`:
for f in /home/pdaasobrinho/scratch/release_2/emb.esm2_150_*.parquet \
         /home/pdaasobrinho/scratch/release_2/emb.interpro_autoencoded.parquet \
         /home/pdaasobrinho/scratch/release_2/emb.taxid_autoencoded.parquet; do
    [ -e "$f" ] && ln -sf "$f" data/pddb2/
done
```
> **Importante**: `emb.physic_features.parquet` (usado por `CC` via `best_extra_features.json`) será gerado automaticamente no nó de login durante o `--prepare-only` chamando `bin/build_physic_features.py` (que baixa `uniprot_sprot.fasta.gz` de `ucrania.imd.ufrn.br` se não existir em `data/pddb2/`). Se o arquivo já foi copiado via `scp`/`rsync` da máquina local para `data/pddb2/emb.physic_features.parquet`, essa etapa é pulada instantaneamente.

### Passo 3 — Rodar Dry-Run no Nó de Login (Sem Submeter Jobs)
```bash
DRY_RUN=1 bash experiment_scripts/npad/smoke_test_npad.sh
```
Verifique na saída:
1. `[prepare-only] Workspace ready at outputs/experiments/...` sem erros.
2. `Extra features : {'MF': ['interpro', 'taxid'], 'BP': ['interpro', 'taxid'], 'CC': ['interpro', 'taxid', 'physic_core6_5bins'], 'DEEPLOC': []}`.
3. Os 4 comandos `sbatch` gerados para `MF`, `BP`, `CC` e `DEEPLOC` com os caminhos corretos.

### Passo 4 — Executar Smoke Test Real no Slurm (`rep_perc=0.005`)
Dentro de uma sessão `tmux` ou `screen` no nó de login:
```bash
tmux new -s pprism_smoke
bash experiment_scripts/npad/smoke_test_npad.sh
```
Valide os 4 pontos críticos no NPAD real:
1. Os 4 jobs (`MF`, `BP`, `CC`, `DEEPLOC`) sobem em paralelo no `squeue -u $USER`.
2. Inspecione `logs/pprism_*_<jobid>.out`: confirme que `module load` + ativação do ambiente Python + `[Pre-Flight OK] CuPy verified GPU 0: ...` funcionaram.
   - Se o módulo CUDA no NPAD tiver outro nome (ex.: `cuda/12.6`), ajuste via `export NPAD_CUDA_MODULE=<nome>` antes de lançar (e atualize o default em `phase1_ontology_worker.slurm`).
   - Se o conda env tiver outro nome, passe `export NPAD_CONDA_ENV=<nome>` ou `export NPAD_PYTHON_BIN=/caminho/python`.
3. Se algum nó `gpu-8-v100` falhar no `nvidia-smi`, confirme que o job sai com `42`, registra o nó em `<exp_dir>/bad_nodes.jsonl`, e o orquestrador aguarda o cooldown e re-submete com `--exclude=<nó>`.
4. Ao final (~3–5 min), confirme que `<exp_dir>/stats.json`, `<exp_dir>/figures/phase1_metrics_summary.png`, `<exp_dir>/figures/perf_ia_freq_*.png` e `outputs/reports/<exp_name>.md` foram gerados com todas as 4 tarefas.

### Passo 5 — Validar Retomada Pós-Timeout (Opcional, Altamente Recomendado)
Antes de rodar um experimento de vários dias, teste uma interrupção controlada:
1. Durante um experimento em andamento, cancele apenas 1 job (ex.: `scancel <job_id_BP>` após ele terminar o `split_0`).
2. Observe o orquestrador detectar a saída da fila, re-submeter `BP`, e no novo `logs/pprism_*_BP_<new_id>.out` confirmar `[resume-skip] Split <cid>/split_0 already completed on disk`.

### Passo 6 — Lançar Treinamento Completo da Fase 1 no NPAD
Dentro de `tmux`/`screen`:
```bash
tmux new -s pprism_phase1
# Exemplo padrão (24-48, rep_perc=0.08, splits 0 e 4, 4 GPUs V100 em paralelo):
bash experiment_scripts/npad/launch_phase1_npad.sh

# Ou para rodar todos os 5 splits (`all`):
SPLITS_MODE=all EXPERIMENT_TYPE=phase1_npad_24_48_all5splits \
  bash experiment_scripts/npad/launch_phase1_npad.sh
```

---

## 4. Diagnóstico Rápido de Problemas Comuns no NPAD

| Sintoma | Onde Checar | Ação |
|---|---|---|
| Job morre em <10s com exit `42` | `<exp_dir>/bad_nodes.txt` e `logs/<job>_<id>.out` | Comportamento esperado em nó V100 com NVML/`nvidia-smi` quebrado. O orquestrador aplica cooldown e exclui o nó automaticamente. |
| Job morre em <10s com exit `1` ou `3` | `logs/<job>_<id>.out` | Provável erro de `module load` ou `conda activate`. Ajuste `NPAD_CUDA_MODULE`, `NPAD_CONDA_ENV` ou `NPAD_PYTHON_BIN`. |
| `sbatch` rejeita partição/memória/tempo | Saída do orquestrador no `tmux` | Cheque limites com `sinfo` / `sacctmgr show qos` e sobrescreva `PARTITION=... MEM=... TIME_LIMIT=... CPUS=...`. |
| Orquestrador pausou tarefa (`[✗] Pausado`) | `logs/<job>_<id>.out` | Atingiu `--max-fast-fails-per-task` (padrão 15). Corrija a causa raiz e relance `launch_phase1_npad.sh` (ele retomará a mesma `<exp_dir>` automaticamente). |
| Nó computacional sem acesso à internet | `logs/<job>_<id>.out` | Workers sempre rodam com `--skip-download`. Se acusar arquivo faltando, execute `train_phase1_classifiers.py --experiment-dir <exp_dir> --prepare-only` no nó de login. |


# Adaptação para NPAD (Slurm) — Guia Técnico, Mudanças em Produção & Status

**Última atualização:** 2026-12-23 *(Fase B validada em produção nas Fases 1 e 2; atualizado com ajustes reais do cluster NPAD)*

Este documento registra a arquitetura de execução distribuída do **Proteo-PRISM** no supercomputador **NPAD** (UFRN / Slurm), cobrindo o que foi planejado na **Fase A**, os **desvios críticos descobertos na validação real em produção (Fase B)** e a operação atual tanto da **Fase 1** quanto da **Fase 2**.

---

## 1. Visão Geral da Arquitetura

A pipeline de treinamento (Fases 1 e 2) opera em **três estágios desacoplados**, permitindo paralelizar as diferentes ontologias/tarefas (`MF`, `BP`, `CC`, `DEEPLOC`) em **jobs Slurm separados** (cada um com 1 GPU Tesla V100-16GB na partição `gpu-8-v100`, walltime padrão `06:00:00`) compartilhando com segurança a **mesma pasta de experimento** (`outputs/experiments/<experiment_name>/`):

```text
[Nó de Login NPAD — dentro de `screen` (`tmux` não está instalado)]
  │
  ├─ 1) Preparação única (`--prepare-only`, local ou via `--offload-cpu-steps` em nó de CPU)
  │     • Verifica/baixa dados PDDB 2 + `go-basic.obo` + `emb.physic_features.parquet`
  │     • Garante split (`protein_splits.parquet`), clustering (`clustering-40-24-48`)
  │       e seleções de clusters representativos (`significant_rep_*.json` / R1→R2→R3)
  │     • Gera Parquets semi-prontos (`prepared_features/` e `prepared_targets/`)
  │     • Grava `<exp_dir>/experiment_config.json` (contrato congelado do experimento)
  │
  ├─ 2) Supervisão paralela (`bin/npad_slurm_orchestrator.py --phase {1,2}`)
  │     Submete até 4 jobs Slurm independentes em paralelo (`gpu-8-v100`, `--time=06:00:00`):
  │       ├── sbatch ... phase{1,2}_ontology_worker.slurm <exp_dir> MF
  │       ├── sbatch ... phase{1,2}_ontology_worker.slurm <exp_dir> BP
  │       ├── sbatch ... phase{1,2}_ontology_worker.slurm <exp_dir> CC
  │       └── sbatch ... phase{1,2}_ontology_worker.slurm <exp_dir> DEEPLOC
  │
  │     Em cada job GPU:
  │       • Pré-diagnóstico rápido de `nvidia-smi` + `cupy` (se falhar → grava registro em
  │         `<exp_dir>/bad_nodes.jsonl` e sai com código `42` em <5s)
  │       • Executa `train_phase{1,2}_classifiers.py --experiment-dir <exp_dir> --tasks <TASK> --skip-download`
  │       • Pula tentativas, clusters e splits já concluídos no disco (`[resume-skip]`)
  │       • Reconstroi `overall_progress.{json,txt,png}` (e figuras da Fase 2) a partir do disco
  │
  └─ 3) Finalização unificada (`--finalize-only`, local ou via `--offload-cpu-steps` em nó de CPU)
        • Agrega todos os `validation_metrics/<cluster_id>_cluster_summary.json` das 4 tarefas
        • Gera `stats.json`, figuras finais, relatório em `outputs/reports/<experiment_name>.md`
          e exportação/verificação ONNX (`--export-onnx`, com threads limitadas ao cgroup Slurm)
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

### 2.4. Workers Slurm, Runner de CPU e Orquestrador no Nó de Login
- **`experiment_scripts/npad/phase1_ontology_worker.slurm` e `phase2_ontology_worker.slurm`**:
  - Padrão `#SBATCH`: `--partition=gpu-8-v100`, `--gpus-per-node=1`, `--cpus-per-task=10`, `--mem=42G`, **`--time=06:00:00`** *(reduzido de `10:00:00` após validação do limite real da partição)*, `--output=logs/%x_%j.out`.
  - Carrega `module load ${NPAD_CUDA_MODULE:-compilers/nvidia/cuda/12.6}` e resolve Python na ordem: `NPAD_PYTHON_BIN` → `NPAD_CONDA_ENV` → `./env/bin/python` → `conda activate pyboost`.
  - **Pré-diagnóstico rápido de GPU/`nvidia-smi`**: executa `timeout 20s nvidia-smi` e um teste curto de `subprocess.check_output(["nvidia-smi", "-L"])` + alocação CuPy na GPU 0. Se falhar (ex.: slot com `infoROM is corrupted`), registra timestamp/job/nó em `<exp_dir>/bad_nodes.jsonl` e `<exp_dir>/bad_nodes.txt` e encerra imediatamente com **exit code `42`** antes de tocar nos arquivos de treinamento.
- **Runner Dinâmico de CPU (`bin/npad_cpu_runner.py`, `experiment_scripts/npad/cpu_runner.slurm`, `experiment_scripts/npad/run_cpu_npad.sh`)**:
  - Consulta `sinfo`/`squeue` e escolhe automaticamente a partição de CPU menos carregada (excluindo partições GPU e **`3tb`**, pois `amd-3tb`/`fat07` sofre gargalo grave de NFS/I/O).
  - Limita `POLARS_MAX_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` e `NUMEXPR_NUM_THREADS` a `SLURM_CPUS_PER_TASK`.
  - Integrado ao orquestrador via `--offload-cpu-steps` para tirar `--prepare-only` e `--finalize-only --export-onnx` do nó de login.
- **`bin/npad_slurm_orchestrator.py`** *(suporta `--phase 1` e `--phase 2`)*:
  - Executa `--prepare-only` (local ou via `--offload-cpu-steps` em nó de CPU, com auto-resume por padrão; use `--fresh` para forçar novo experimento).
  - Submete e monitora cada ontologia **independentemente** (se `MF` falhar em 5s num slot ruim enquanto `BP` está rodando há 3h num slot bom, `MF` é re-enfileirado sem esperar `BP` terminar).
  - **Exclusão de nós desabilitada por padrão (`exclude_bad_nodes=False`):** como `gpu-8-v100` só tem 2 nós (`gpunode0`, `gpunode1`) e as falhas são por **GPU individual** dentro deles, `--exclude` de nós inteiros foi desativado por padrão (disponível apenas sob demanda via `--exclude-bad-nodes` ou `--exclude-nodes`).
  - **Falha rápida & throttling em cluster ocupado:**
    - Com `< 2` tarefas em execução (`R`): aplica cooldown exponencial (`120s`, `180s`, `270s`, ..., teto `600s`) e circuit-breaker (`--max-fast-fails-per-task 15`).
    - Com `≥ 2` tarefas em execução (`--busy-running-threshold 2`): aplica cooldown longo (`--busy-retry-cooldown-sec 7200` = **2h**) entre retentativas de tarefas com falha rápida e não pausa permanentemente por falhas `bad_node`. Assim que o número de tarefas em `R` cai abaixo de 2, tarefas já fora do cooldown normal acordam imediatamente para ocupar a GPU liberada.
  - **Timeout normal de parede (`06:00:00`)**: detecta que o job saiu do `squeue` com progresso (ou rodou ≥120s), zera o contador de falhas rápidas e re-submete imediatamente na mesma `<exp_dir>`.
  - **Finalização**: quando todas as tarefas chegam a 100%, roda `--finalize-only` (local ou offloaded para nó de CPU).
- **Wrappers prontos**:
  - Fase 1: `experiment_scripts/npad/launch_phase1_npad.sh` e `experiment_scripts/npad/smoke_test_npad.sh`.
  - Fase 2: `experiment_scripts/npad/launch_phase2_npad.sh` e `experiment_scripts/npad/smoke_test_phase2_npad.sh`.

---

## 3. Mudanças em Relação ao Plano Inicial (Lições da Fase B no NPAD)

Todos os itens planejados da Fase B foram validados no cluster real do NPAD entre **2026-12-14 e 2026-12-23** (`smoke_test` + ONNX parity + Fase 1 8% concluída em 3h01m + Fase 2 completa de 3 rodadas em andamento com `40.2%` / `622/1422` modelos concluídos). Os principais desvios em relação ao desenho original da Fase A foram:

| Planejamento Inicial (Fase A) | Realidade Encontrada no NPAD (Fase B) | Ajuste Aplicado |
|---|---|---|
| `--time=10:00:00` na `gpu-8-v100` | Partição V100-16GB impõe limite de **6 horas** (`06:00:00`). | Default alterado para `06:00:00` no orquestrador, workers e launchers. |
| `--exclude=<bad_nodes>` ativo por padrão | `gpu-8-v100` tem só 2 nós (`gpunode0`, `gpunode1`) e o defeito (`infoROM is corrupted`) é em **GPUs individuais** dentro deles. Excluir nós inteiros bloqueou ambos os nós e paralisou a fila em 16/12. | `exclude_bad_nodes=False` por padrão; `bad_nodes.jsonl` mantido para telemetria e detecção de falha rápida. |
| Retentativas rápidas (`120s–600s`) sempre, pausando em 15 falhas | Com apenas 1–2 tarefas rodando estáveis por vez, retentar uma 3ª tarefa a cada poucos minutos bombardeava slots quebrados e pausou `CC`. | Throttling automático de **2h** (`--busy-retry-cooldown-sec 7200`) quando `≥ 2` tarefas estão em `R`, sem halt em falhas de GPU durante período ocupado, com wakeup imediato quando uma GPU libera. |
| `--prepare-only` e `--finalize-only` no nó de login | Carga pesada de CPU no nó de login; além disso `onnxruntime` travava (>20 min) criando 64–384 threads em cgroup de 8 CPUs, e `amd-3tb` (`fat07`) levou 104s só para `import numpy`. | Criado `npad_cpu_runner.py` (excluindo `3tb`), adicionada `--offload-cpu-steps` ao orquestrador e limitadas threads no `_SplitONNXRunner` (`intra_op_num_threads` ≤ `SLURM_CPUS_PER_TASK`, `inter_op_num_threads=1`). |
| Sessão persistente via `tmux` | `tmux` não está instalado no nó de login do NPAD. | Uso padronizado de **`screen`** (`screen -dmS pprism_phase2 ...`). |
| Dashboard `overall_progress.png` com painel `Current Task` | Com 4 jobs Slurm paralelos, `Current Task` não faz sentido e não mostrava o estágio de cada rodada da Fase 2. | Removido `Current Task`; criadas 3 barras `0–100%` por rodada (`R1`, `R2`, `R3`) + coluna `Task ETA` apenas para tarefas rodando em `squeue` (`unknown` para pausadas), auto-atualizando também `phase2_optimization_progression.png` e `phase2_hyperparameter_spaces.png`. |

---

## 4. Comandos Operacionais Atualizados no NPAD

### Ambiente e Verificação Rápida
```bash
# Verificar partições GPU disponíveis e fila ativa
sinfo -p gpu-8-v100,gpu-4-a100,gpu-4-h200 -o "%P %a %l %D %t %N"
squeue -u "$USER" -o "%10i %32j %4t %10M %12R"

# Listar partições de CPU ranqueadas (exclui GPU e 3tb por padrão)
bash experiment_scripts/npad/run_cpu_npad.sh --list-partitions
```

### Lançamento e Retomada (usando `screen`)
```bash
# Fase 1 (24-48, rep_perc=0.08, 4 GPUs V100 em paralelo, walltime 6h)
screen -dmS pprism_phase1 bash -lc 'bash experiment_scripts/npad/launch_phase1_npad.sh 2>&1 | tee -a logs/orchestrator_phase1.log'

# Fase 2 (3 rodadas, offload de etapas CPU para nó de CPU, retomada automática na mesma pasta)
screen -dmS pprism_phase2 bash -lc 'bash experiment_scripts/npad/launch_phase2_npad.sh 2>&1 | tee -a logs/orchestrator_phase2.log'

# Anexar / desanexar sem encerrar (Ctrl+A, D)
screen -r pprism_phase2
```

---

## 5. Diagnóstico Rápido de Problemas Comuns no NPAD

| Sintoma | Onde Checar | Ação |
|---|---|---|
| Job morre em <10s com exit `42` | `<exp_dir>/bad_nodes.jsonl` e `logs/<job>_<id>.out` | Esperado ao cair em slot V100 com `infoROM is corrupted` / NVML quebrado. Com `< 2` tarefas em `R`, retenta após `120s–600s`; com `≥ 2` em `R`, aguarda `2h` (ou acorda assim que uma GPU libera). |
| `Requested node configuration is not available` | Saída do orquestrador / `squeue` | Confirme que `--exclude-bad-nodes` **não** está ativo (excluir `gpunode0` e `gpunode1` simultaneamente esvazia a `gpu-8-v100`). |
| Job morre em <10s com exit `1` ou `3` | `logs/<job>_<id>.out` | Provável erro de `module load` ou ambiente `./env` (`pyboost`). Ajuste `NPAD_CUDA_MODULE`, `NPAD_CONDA_ENV` ou `NPAD_PYTHON_BIN`. |
| `sbatch` avisa/rejeita limite de tempo | Saída do orquestrador | `gpu-8-v100` tem limite de **`06:00:00`**. Use `TIME_LIMIT=06:00:00` (já é o padrão atual). |
| Orquestrador pausou tarefa (`[✗] Pausado`) | `logs/<job>_<id>.out` | Atingiu `--max-fast-fails-per-task` (15) em período não ocupado (ou em versão anterior do orquestrador). Inspecione o log e relance apontando para a mesma `--experiment-dir` (retomada automática). |
| Job de CPU extremamente lento (`import numpy` > 60s) | `logs/<cpu_job>_<id>.out` | Provavelmente caiu em `amd-3tb` (`fat07`). Use sempre `bin/npad_cpu_runner.py` com exclusão padrão de `3tb`. |
| Nó computacional sem acesso à internet | `logs/<job>_<id>.out` | Workers sempre rodam com `--skip-download`. Se faltar arquivo base, rode `--prepare-only` no nó de login (ou via `npad_cpu_runner.py` se os arquivos locais já estiverem no scratch). |


# Síntese Técnica & Progresso — Integração NPAD (Fase B), Pipeline Fase 2 e Visualizações

**Data de registro:** 2026-12-16  
**Objetivo deste documento:** Consolidar todo o conhecimento arquitetural, decisões de implementação, *gotchas* do ambiente HPC **NPAD (UFRN / Slurm)**, benchmarks concluídos e estado das execuções realizadas nesta sessão (que operou desconectada do servidor `ai-memory`), servindo como fonte canônica para continuidade humana e de futuros agentes.

---

## 1. Resumo Executivo do Progresso

1. **Validação Ponta a Ponta no NPAD (Fase B concluída):**
   - **Smoke Test GPU + ONNX (`BP` + `DEEPLOC`, 1 cluster cada):** Experimento `2026-12-14_16-02-55_phase1_npad_smoke_bp_deeploc` treinou em paralelo em 2 GPUs Tesla V100-16GB (`gpunode1`), gerou predições de validação/teste e exportou modelos canônicos `.onnx` em nó de CPU com paridade numérica GPU vs. CPU aprovada (`max_abs_diff = 1.37e-6` em `bp_c092` e `1.74e-6` em `deeploc_all`, tolerância `1e-4`).
   - **Fase 1 Completa com 8% de Representantes (4 tarefas):** Experimento `2026-12-15_16-37-44_phase1_npad_24_48_best_features` (`clustering-40-24-48`, splits `0, 4`, `MF + BP + CC + DEEPLOC`, 20 clusters / 40 modelos / 648 categorias) concluiu 100% em **`3h 01m 28s`** de tempo de parede (**Macro OOF Validation Overall = 66.16%**, **Macro Time-Split Test Overall = 62.0%**). Validou em produção a detecção automática de nó GPU defeituoso (`exit 42` + cooldown + `--exclude=gpunode0`).
2. **Runner Dinâmico de CPU para o NPAD:**
   - Criados `bin/npad_cpu_runner.py`, `experiment_scripts/npad/cpu_runner.slurm` e `experiment_scripts/npad/run_cpu_npad.sh` para consultar `sinfo`/`squeue` em tempo de execução e despachar tarefas intensivas de CPU (`--prepare-only`, `--finalize-only`, exportação ONNX, testes) para a partição de CPU menos utilizada, evitando carga pesada no nó de login.
3. **Pipeline de Treinamento — Fase 2 (Otimização em Duas Rodadas + 3ª Rodada Completa):**
   - Implementados `bin/proteo_prism/sample_metaparameters.py` (expansão completa), `bin/proteo_prism/phase2_optimization.py`, `bin/train_phase2_classifiers.py`, atualização do peso de duração/ETA em `bin/proteo_prism/progress_tracker.py`, suporte a avaliação de teste em scores `raw` em `bin/proteo_prism/optimization_utils.py`, integração ao `bin/npad_slurm_orchestrator.py` (`--phase 2 --offload-cpu-steps`), workers/launchers em `experiment_scripts/npad/` e suíte `tests/test_phase2_optimization.py` (9/9 testes unitários aprovados).
   - **Validação Completa da Fase 2 em Execução:** Experimento `2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct` (`rep_perc=4%` → `8%` na R2 → `100%` na R3, `n_random_configs=8`, `n_rounds=3`, `--export-onnx`, `--offload-cpu-steps`) rodando sob supervisão persistente na sessão `screen` `pprism_phase2`.
4. **Redesign dos Gráficos de Performance (`perf_ia_freq_oof.png` e `perf_ia_freq_test.png`):**
   - Refatorado `generate_performance_ia_freq_plots` em `bin/proteo_prism/reporting.py` para uma figura limpa de **2 painéis** (`Freq × IA Landscape` e `CWA vs. OWA Score`), ambos coloridos por `Overall Score (%)`, sem outline nos marcadores, tamanho proporcional ao número de categorias do cluster e formas específicas por tarefa incluindo **DeepLoc** (`● MF`, `■ BP`, `▲ CC`, `◆ DeepLoc`).

---

## 2. Descobertas Críticas & *Gotchas* de Ambiente no NPAD

| Tema | Causa / Comportamento Observado no NPAD | Solução Implementada |
|---|---|---|
| **Lentidão severa na partição `amd-3tb` (`fat07`)** | Ao submeter jobs pequenos de CPU para `amd-3tb` (`fat07`), apenas `import numpy` levou **104,4s** e o job estourou timeout de 5 min em `import polars` (gargalo severo de I/O/NFS nos nós *fat*). Na partição `intel-512`, o mesmo diagnóstico rodou em **12s** e `--finalize-only --export-onnx` concluiu em **99s**. | `DEFAULT_EXCLUDE_REGEX` em `bin/npad_cpu_runner.py` exclui automaticamente partições GPU e `3tb` (`r"(?i)(gpu\|v100\|a100\|h100\|h200\|rtx\|cuda\|3tb)"`), priorizando `intel-512`, `intel-256`, `intel-128` e `amd-512` (sobrescrevível via `--partition` ou `--include-partitions`). |
| **Travamento do ONNX Runtime em nós multi-core com cgroup Slurm** | Sem `SessionOptions` explícitas (ou ao passar por `py_boost.ONNXPredictor.from_onnx`), o `onnxruntime.InferenceSession` cria threads igual ao total físico do nó (64–384 cores), causando contenção massiva e travamento (>20 min) dentro de alocações Slurm de 8 CPUs ou no nó de login. | `_SplitONNXRunner` em `bin/proteo_prism/onnx_metamodel.py` agora detecta ambientes Slurm/HPC e fixa `sess_opts.intra_op_num_threads` conforme `SLURM_CPUS_PER_TASK` / `OMP_NUM_THREADS` (teto padrão `8`) e `sess_opts.inter_op_num_threads = 1`. |
| **Carga de CPU no nó de login** | `--prepare-only` (expansão Polars de matrizes GO/features) e `--finalize-only --export-onnx` usam múltiplos cores intensivamente. | Adicionada flag `--offload-cpu-steps` ao `bin/npad_slurm_orchestrator.py` (ativa por padrão no `launch_phase2_npad.sh`), que delega automaticamente `--prepare-only` e `--finalize-only` a um nó computacional de CPU via `npad_cpu_runner.py --wait` (walltime padrão `04:00:00`). |
| **Nós V100 com `nvidia-smi` quebrado (`gpunode0`)** | Alguns slots/GPUs na `gpu-8-v100` falham no diagnóstico NVML/`nvidia-smi` exigido pelo Py-Boost. | Confirmado em produção nas Fases 1 e 2: o pré-voo do worker sai em <5s com código `42`, grava `bad_nodes.jsonl`, e o orquestrador aplica cooldown de `120s+` e re-submete com `--exclude=gpunode0` sem interromper jobs saudáveis em execução. |
| **Persistência do orquestrador no nó de login** | `tmux` não está instalado no nó de login do NPAD, mas **`/usr/bin/screen`** está disponível. | Para treinamentos de múltiplos dias (múltiplos ciclos de 10h no Slurm), sempre rodar o orquestrador dentro de `screen -dmS <nome> ...` com `tee` para `logs/`. |
| **Pacotes do ambiente `./env` (`pyboost`)** | Faltavam `matplotlib`, `biopython`, `pyarrow` e `requests` (dependência de `external_tools/InformationAccretion`). | Todos instalados em `/home/pdaasobrinho/.conda/envs/pyboost` (`pip install matplotlib biopython pyarrow` + `pip install -e external_tools/InformationAccretion`). `bin/compute_ia.py` e `bin/proteo_prism/go_data.py` também receberam importação *lazy* de `ia`. |

---

## 3. Funcionamento Detalhado das Novas Funcionalidades

### 3.1. Seletor Dinâmico de Partição de CPU (`bin/npad_cpu_runner.py`)
- Consulta `sinfo -h -o "%P|%a|%l|%D|%t|%C|%m|%c"` e `squeue -h -t PD -o "%P"` em tempo real.
- Filtra partições `up` compatíveis com `--cpus`, `--mem` e `--time` solicitados.
- Ordena candidatas por: `(1)` presença de CPUs livres (`idle > 0`), `(2)` menor fila de jobs `PD`, `(3)` menor taxa de utilização `alloc / (alloc + idle)`, `(4)` maior total de CPUs livres.
- Submete `experiment_scripts/npad/cpu_runner.slurm`, que ativa `./env/bin/python` e limita `POLARS_MAX_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` e `NUMEXPR_NUM_THREADS` a `SLURM_CPUS_PER_TASK`.
- Com `--wait`, faz *streaming* incremental do arquivo `logs/<job>_<id>.out` e consulta `sacct` ao término, retornando código `!= 0` inclusive em estados `TIMEOUT`, `FAILED` ou `CANCELLED`.

### 3.2. Espaço de Hiperparâmetros & Refinamento (`bin/proteo_prism/sample_metaparameters.py`)
Consome `base_hyperparameter_space`:
- **Tipos suportados:**
  - `int`: amostragem uniforme inclusiva `[low, high]`. Na Rodada 2, expande `min_top` e `max_top` em `±10% * (max_top - min_top)`, arredonda para inteiro e aplica clamp em `HARD_PARAM_BOUNDS`.
  - `float`: amostragem uniforme contínua arredondada a **no máximo 3 casas decimais**. Na Rodada 2, aplica expansão `±10%`, arredonda a 3 casas e aplica clamp em `HARD_PARAM_BOUNDS`.
  - `discrete_choice` (`max_bin`, `lambda_l2`, `gd_steps`): escolha aleatória da lista. Na Rodada 2, filtra opções originais dentro de `[min_top, max_top]` **sem** aplicar expansão `±10%`.
- **Parâmetros derivados e de rótulo:**
  - `lr = round(lr_base * (10 ** (-lr_exponent)), 6)` (com `lr_base` mantido em `[1, 9]` e `lr_exponent` em `[1, 5]`).
  - `Random Falses Min Perc`: injetado dinamicamente em memória no `soft_cfg` de cada tentativa GO (antes de `add_random_false_values` no `train_single_split_gbdt.py`), sem precisar regenerar os Parquets de `prepared_targets/`. Ignorado em `DEEPLOC`.

### 3.3. Motor Multi-Rodadas da Fase 2 (`bin/proteo_prism/phase2_optimization.py` & `bin/train_phase2_classifiers.py`)
Controlado por `--n-rounds {1, 2, 3}` (o treinamento completo de todos os splits/clusters só ocorre quando `--n-rounds 3`):

1. **Rodada 1 — Exploração Ampla (Apenas Validação):**
   - Gera `--n-random-configs` combinações compartilhadas (`r1_cfg_000 .. r1_cfg_{N-1}`, mesma seed base) para permitir comparação justa entre tarefas.
   - Seleciona clusters representativos GO via `--rep-perc` (ex.: `0.08` ou `0.04`) no plano padronizado `log10(freq_mean) × ia_mean` (PAM k-Medoids) + `deeploc_all`.
   - Treina cada combinação nos splits rápidos (`--opt-splits-mode first_last` → `[0, 4]`), com `predict_test=False` e `save_model_path=None` (evitando centenas de GB de `.joblib` descartáveis). Avalia **exclusivamente OOF Validation**.

2. **Ranking Independente por Tarefa & Rodada 2 — Refinamento Focado (Apenas Validação):**
   - Assim que uma tarefa conclui 100% da Rodada 1, ranqueia as combinações `r1_cfg_*` **separadamente naquela tarefa** pela média do `Overall Score` de validação OOF nos clusters representativos da tarefa.
   - Seleciona os **top 20%** (`ceil(0.20 * N)`), calcula os novos ranges específicos da tarefa e grava o ranking completo + ranges em `<exp_dir>/optimization/round2_space_<TASK>.json`.
   - Seleciona `rep_perc * 2` clusters representativos GO (`deeploc_all` permanece único) e amostra `N // 2` novas combinações do espaço refinado da tarefa.
   - **Regra de transferência da Rodada 1:** como PAM k-Medoids com `2k` clusters livres pode deslocar medoids da Rodada 1 (ou adicionar novos clusters), qualquer cluster participante da Rodada 2 que **não** tenha participado da Rodada 1 recebe **+1 combinação extra**: a combinação de maior `Overall Score` de validação na Rodada 1 do representante da Rodada 1 mais próximo (`r1_nearest_map[cid]`). Se o cluster já participou da Rodada 1 (como `deeploc_all` ou medoids mantidos), essa combinação já foi testada nele e não é duplicada.

3. **Rodada 3 — Treinamento Completo em Todos os Splits & Teste `raw` (`--n-rounds 3`):**
   - Para **todos** os clusters da tarefa (`43` MF, `140` BP, `26` CC, `1` DEEPLOC):
     - Clusters já treinados na Rodada 1 e/ou Rodada 2 usam sua **própria combinação de maior `Overall Score` de validação OOF** (entre R1 e R2).
     - Clusters ainda não treinados herdam a **combinação de maior `Overall Score` de validação OOF do representante da Rodada 2 mais próximo** (`r2_nearest_map[cid]`).
   - Treina **todos os 5 splits (`0..4`)**, salva modelos completos em `<exp_dir>/models/<cid>/fold_<0..4>.joblib` e predições por split em `<exp_dir>/predictions/`.
   - **Avaliação de Teste `raw`:** calcula as métricas no conjunto de teste cronológico (`time-split`) usando os **scores em sua forma `raw`** (`normalize_go=False`), tanto por cluster (`test_ensemble_raw`) quanto concatenando horizontalmente todos os clusters da ontologia (`statistics.full_ontology_test_raw[<TASK>]` em `stats.json`), servindo de baseline direto para a futura etapa de **Regularização Hierárquica no grafo GO**.
   - Se `--export-onnx` estiver ativo, converte e verifica todos os clusters treinados em `<exp_dir>/onnx_models/<cid>/`.

4. **Tabela Consolidada de Tentativas (`optimization_trials.{tsv,csv,parquet}`):**
   - Reconstruída atomicamente a cada tentativa concluída a partir dos arquivos disjuntos `<exp_dir>/optimization/trials/<TASK>/<trial_id>_summary.json` (zero colisão entre jobs Slurm paralelos).
   - Colunas principais: `round`, `trial_id`, `task` (`mf`, `bp`, `cc`, `deeploc`), `cluster_id`, `ia_mean`, `freq_mean`, `n_terms`, `config_id`, `config_source`, `source_cluster_id`, `param_combination` (JSON completo) + colunas individuais de cada hiperparâmetro, `active_splits`, `n_splits_trained`, `mean_valid_proteins_per_split`, `total_valid_proteins_all_splits`, `duration_weight`, `total_fit_time_sec`, `mean_best_trees`, métricas OOF de validação (`val_oof_*`) e métricas de teste raw na R3 (`test_raw_*`).

5. **Novo Cálculo de Peso de Duração e ETA (`bin/proteo_prism/progress_tracker.py`):**
   - Cada modelo (split) tem peso de duração pré-calculado deterministicamente desde o `--prepare-only`:
     $$\text{weight}(c, k) = n_{\text{proteinas\_validas}}(c, k) \times (n_{\text{categorias}}(c) \times 0.2)$$
   - O percentual de progresso e o tempo restante (`Task ETA` e `Total ETA`) usam a razão de peso concluído / planejado, mantendo a contagem informativa `Models: treinados / planejados` em `overall_progress.{json,txt}` e `figures/overall_progress.png`.

6. **Retomada Automática por Padrão:**
   - `bin/train_phase2_classifiers.py` busca automaticamente em `outputs/experiments/` um experimento incompleto (`experiment_config.json` presente, `stats.json` ausente) com `"phase": 2` e assinatura idêntica antes de criar nova pasta (use `--fresh` para forçar novo experimento). Assinaturas de Fase 1 (`"phase": 1`) e Fase 2 (`"phase": 2`) são estritamente isoladas.

### 3.4. Gráficos Visuais de Performance (`bin/proteo_prism/reporting.py`)
`generate_performance_ia_freq_plots` (também acionável isoladamente via `bin/plot_experiment_performance_scatter.py`) gera `figures/perf_ia_freq_oof.png` e `figures/perf_ia_freq_test.png` com:
- **Plot 1 (`Freq × IA Landscape — Overall Score`)**: mapa `log10(Freq) × IA` com clusters GO não treinados discretos ao fundo e todos os modelos treinados (`MF`, `BP`, `CC`, `DEEPLOC`, onde DeepLoc usa `freq_mean` e `IA = -log2(P(c))` de `deeploc.parquet`).
- **Plot 2 (`CWA vs. OWA Score`)**: `X = CWA Score (%)`, `Y = OWA Score (%)`, linhas tracejadas sutis de iso-Overall (`50%..90%`).
- Em ambos: cor = `Overall Score (%)` (paleta `plasma` truncada `[0.03, 0.88]` sobre fundo `#f4f6f9`), tamanho proporcional ao número de categorias, **sem outline** (`edgecolors="none"`) e marcadores específicos por tarefa (`● MF`, `■ BP`, `▲ CC`, `◆ DeepLoc`).

---

## 4. Benchmarks Medidos no NPAD & Referência de Tempo

### Fase 1 Concluída (`2026-12-15_16-37-44_phase1_npad_24_48_best_features`)
- **Configuração:** `clustering-40-24-48`, `rep_perc=0.08`, splits `[0, 4]`, 4 GPUs V100 em paralelo (`3h 01m 28s` wall-clock total).
- **Tempos de GPU Fit (1 config, 2 splits):**
  - `MF` (4/43 clusters): `4.179s` (~17,4 min/cluster)
  - `BP` (12/140 clusters): `5.413s` (~7,5 min/cluster)
  - `CC` (3/26 clusters): `1.128s` (~6,3 min/cluster)
  - `DEEPLOC` (1/1 grupo): `1.014s` (~16,9 min/grupo)
- **Performance Macro (20 grupos):** OOF Validation Overall = **66.16%** | Time-Split Test Overall = **62.0%**.

### Fase 2 Completa em Execução (`2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct`)
- **Parâmetros:** `--n-rounds 3 --n-random-configs 8 --rep-perc 0.04 --offload-cpu-steps --export-onnx`
- **Volume planejado (total de tentativas/clusters e modelos split por tarefa):**
  - `MF`: 79 itens / **287 modelos split** (R1: 2 clusters × 8 configs; R2: 4 clusters × ~4–5 configs; R3: 43 clusters × 5 splits)
  - `BP`: 248 itens / **916 modelos split** (R1: 6 clusters × 8 configs; R2: 12 clusters × ~4–5 configs; R3: 140 clusters × 5 splits)
  - `CC`: 56 itens / **190 modelos split** (R1: 2 clusters × 8 configs; R2: 3 clusters × ~4–5 configs; R3: 26 clusters × 5 splits)
  - `DEEPLOC`: 13 itens / **29 modelos split** (R1: 8 configs; R2: 4 configs; R3: 5 splits)

---

## 5. Comandos Úteis de Operação e Monitoramento no NPAD

```bash
# 1. Acompanhar o orquestrador ativo da Fase 2 (sessão screen `pprism_phase2`):
screen -r pprism_phase2          # (Ctrl+A, D para desanexar sem parar)
tail -f logs/orchestrator_phase2_r3_c8_rep4pct.log

# 2. Consultar o dashboard textual de progresso e ETA ponderado por peso de duração:
cat outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct/overall_progress.txt

# 3. Inspecionar a fila Slurm atual e rankings de partições de CPU:
squeue -u "$USER" -o "%.18i %.12P %.34j %.2t %.10M %.6D %R"
bash experiment_scripts/npad/run_cpu_npad.sh --list-partitions

# 4. Executar qualquer script/teste pesado em nó de CPU (fora do nó de login):
bash experiment_scripts/npad/run_cpu_npad.sh --cpus 8 --mem 32G --time 01:00:00 --wait -- \
  python -m unittest tests/test_npad_resume_and_orchestrator.py tests/test_phase2_optimization.py -v

# 5. Regenerar plots de performance (2 painéis) para experimentos concluídos:
./env/bin/python bin/plot_experiment_performance_scatter.py
```

---

## 6. Próximo Passo Previsto no Roadmap (`project_guidelines.md`)

Após a conclusão e análise desta validação completa da **Fase 2** (`stats.json` com `full_ontology_test_raw`, `optimization_trials.tsv`, rankings por tarefa em `round2_space_<TASK>.json` e modelos `onnx_models/`):
- **Regularização Hierárquica (`### Regularização hierárquica:`):** Implementar e comparar alternativas de correção hierárquica de scores no grafo GO completo sobre as predições `raw` de teste da Rodada 3 (ex.: propagação de máximo de filhos para pais e variantes).


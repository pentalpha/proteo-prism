# Síntese Técnica & Progresso — Integração NPAD (Fase B), Pipeline Fase 2 e Visualizações

**Data de criação:** 2026-12-16  
**Última atualização:** 2026-12-23  
**Objetivo deste documento:** Consolidar o conhecimento arquitetural, desvios em relação aos planos iniciais, *gotchas* do ambiente HPC **NPAD (UFRN / Slurm)**, visualizações de monitoramento/interpretabilidade, benchmarks concluídos e estado atual das execuções (em sessões desconectadas do `ai-memory`), servindo como fonte canônica para continuidade humana e de futuros agentes.

---

## 1. Resumo Executivo do Progresso

1. **Validação Ponta a Ponta no NPAD (Fase B concluída):**
   - **Smoke Test GPU + ONNX (`BP` + `DEEPLOC`, 1 cluster cada):** Experimento `2026-12-14_16-02-55_phase1_npad_smoke_bp_deeploc` treinou em paralelo em 2 GPUs Tesla V100-16GB (`gpunode1`), gerou predições de validação/teste e exportou modelos canônicos `.onnx` em nó de CPU com paridade numérica GPU vs. CPU aprovada (`max_abs_diff = 1.37e-6` em `bp_c092` e `1.74e-6` em `deeploc_all`, tolerância `1e-4`).
   - **Fase 1 Completa com 8% de Representantes (4 tarefas):** Experimento `2026-12-15_16-37-44_phase1_npad_24_48_best_features` (`clustering-40-24-48`, splits `0, 4`, `MF + BP + CC + DEEPLOC`, 20 clusters / 40 modelos / 648 categorias) concluiu 100% em **`3h 01m 28s`** de tempo de parede (**Macro OOF Validation Overall = 66.16%**, **Macro Time-Split Test Overall = 62.0%**).
2. **Runner Dinâmico de CPU para o NPAD:**
   - Criados `bin/npad_cpu_runner.py`, `experiment_scripts/npad/cpu_runner.slurm` e `experiment_scripts/npad/run_cpu_npad.sh` para consultar `sinfo`/`squeue` em tempo de execução e despachar tarefas intensivas de CPU (`--prepare-only`, `--finalize-only`, exportação ONNX, testes) para a partição de CPU menos utilizada, evitando carga pesada no nó de login e excluindo `amd-3tb`.
3. **Pipeline de Treinamento — Fase 2 (Otimização em Duas Rodadas + 3ª Rodada Completa):**
   - Implementados `bin/proteo_prism/sample_metaparameters.py`, `bin/proteo_prism/phase2_optimization.py`, `bin/train_phase2_classifiers.py`, acompanhamento multi-rodadas + ETA apenas de tarefas ativas em `bin/proteo_prism/progress_tracker.py`, suporte a avaliação de teste em scores `raw` em `bin/proteo_prism/optimization_utils.py`, orquestração robusta em `bin/npad_slurm_orchestrator.py` (`--phase 2 --offload-cpu-steps`, walltime `06:00:00`, sem exclusão de nós inteiros por padrão e throttling de retentativas em cluster ocupado), workers/launchers em `experiment_scripts/npad/` e suíte de testes unitários (**10/10 testes aprovados** em `tests/test_npad_resume_and_orchestrator.py` + `tests/test_phase2_optimization.py`).
   - **Validação Completa da Fase 2 em Execução (atualizado em `2026-12-23 14:02`):** Experimento `2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct` (`rep_perc=4%` → `8%` na R2 → `100%` na R3, `n_random_configs=8`, `n_rounds=3`, `--export-onnx`, `--offload-cpu-steps`) está em **40.2%** geral (**622 / 1422** modelos split, `104h 36m` de GPU fit acumulado), com **Rodadas 1 e 2 100% concluídas em todas as 4 tarefas**, `DEEPLOC` **100% concluído** e `MF` (`25/43` na R3) + `BP` (`16/140` na R3) avançando em paralelo em `gpunode0`.
4. **Pacote Completo de Visualizações Auto-Atualizadas (Performance, Progresso e Interpretabilidade):**
   - **Scatter de Performance (`perf_ia_freq_{oof,test}.png`)** em `bin/proteo_prism/reporting.py`: 2 painéis (`Freq × IA` e `CWA vs. OWA`), cor = `Overall Score (%)`, sem outline, tamanho = nº de categorias, formas por tarefa incluindo DeepLoc.
   - **Dashboard Paralelo por Rodada (`overall_progress.png`)** em `bin/proteo_prism/progress_tracker.py`: sem `Current Task`, com 3 colunas `0–100%` por rodada (`R1`, `R2`, `R3`) e coluna `Task ETA` apenas para tarefas efetivamente em execução (`unknown` para pausadas).
   - **Progressão da Otimização & Rodada 3 (`phase2_optimization_progression.png`)** em `bin/proteo_prism/phase2_optimization.py`: 3 painéis superiores (`A1: R1`, `A2: R2` reiniciado com R1-only pontilhado, `A3: R3` scatter `Freq × IA` com cinza para não treinados) + `B` (OOF no tempo) + `C` (Raw Test no tempo).
   - **Refinamento do Espaço de Hiperparâmetros (`phase2_hyperparameter_spaces.png`)** em `bin/proteo_prism/phase2_optimization.py`: figura compacta legível sem zoom com boxplots horizontais dos ranges reduzidos, pontos R1+R2 com ruído em Y na mesma escala global de cor e `Learning Rate` unificado em escala `log10`.
   - Todas as 3 figuras de acompanhamento (`overall_progress.png`, `phase2_optimization_progression.png`, `phase2_hyperparameter_spaces.png`) são **auto-atualizadas em conjunto** dentro de `OverallProgressTracker.save()` e regeneráveis sob demanda via `bin/plot_phase2_optimization_timeline.py`.

---

## 2. Descobertas Críticas & *Gotchas* de Ambiente no NPAD

| Tema | Causa / Comportamento Observado no NPAD | Solução Implementada |
|---|---|---|
| **Lentidão severa na partição `amd-3tb` (`fat07`)** | Ao submeter jobs pequenos de CPU para `amd-3tb` (`fat07`), apenas `import numpy` levou **104,4s** e o job estourou timeout de 5 min em `import polars` (gargalo severo de I/O/NFS nos nós *fat*). Na partição `intel-512`, o mesmo diagnóstico rodou em **12s** e `--finalize-only --export-onnx` concluiu em **99s**. | `DEFAULT_EXCLUDE_REGEX` em `bin/npad_cpu_runner.py` exclui automaticamente partições GPU e `3tb` (`r"(?i)(gpu\|v100\|a100\|h100\|h200\|rtx\|cuda\|3tb)"`), priorizando `intel-512`, `intel-256`, `intel-128` e `amd-512` (sobrescrevível via `--partition` ou `--include-partitions`). |
| **Travamento do ONNX Runtime em nós multi-core com cgroup Slurm** | Sem `SessionOptions` explícitas (ou ao passar por `py_boost.ONNXPredictor.from_onnx`), o `onnxruntime.InferenceSession` cria threads igual ao total físico do nó (64–384 cores), causando contenção massiva e travamento (>20 min) dentro de alocações Slurm de 8 CPUs ou no nó de login. | `_SplitONNXRunner` em `bin/proteo_prism/onnx_metamodel.py` agora detecta ambientes Slurm/HPC e fixa `sess_opts.intra_op_num_threads` conforme `SLURM_CPUS_PER_TASK` / `OMP_NUM_THREADS` (teto padrão `8`) e `sess_opts.inter_op_num_threads = 1`. |
| **Carga de CPU no nó de login** | `--prepare-only` (expansão Polars de matrizes GO/features) e `--finalize-only --export-onnx` usam múltiplos cores intensivamente. | Adicionada flag `--offload-cpu-steps` ao `bin/npad_slurm_orchestrator.py` (ativa por padrão no `launch_phase2_npad.sh`), que delega automaticamente `--prepare-only` e `--finalize-only` a um nó computacional de CPU via `npad_cpu_runner.py --wait` (walltime padrão `04:00:00`). |
| **Limite de walltime real na `gpu-8-v100` (`06:00:00`)** | O plano inicial solicitava `--time=10:00:00`, porém os nós V100-16GB do NPAD impõem limite de **6 horas** (pedidos de 10h geram aviso/rejeição no `sbatch`). | Tempo padrão atualizado para **`06:00:00`** em `bin/npad_slurm_orchestrator.py`, `experiment_scripts/npad/phase{1,2}_ontology_worker.slurm` e `experiment_scripts/npad/launch_phase{1,2}_npad.sh`. |
| **Falhas em slots individuais de GPU (`infoROM is corrupted`) — por que `--exclude` de nó inteiro quebrou** | A partição `gpu-8-v100` possui apenas **2 nós** (`gpunode0` e `gpunode1`, 8 V100 cada), e o defeito de NVML/`nvidia-smi` (`WARNING: infoROM is corrupted`) ocorre em **GPUs individuais** (ex.: slots `0A:00.0`, `86:00.0`) dentro de nós majoritariamente saudáveis. Excluir nós inteiros adicionou `gpunode0` e `gpunode1` ao mesmo tempo ao `--exclude`, travando a fila com `Requested node configuration is not available` em 16/12. | `exclude_bad_nodes` passou a ser **`False` por padrão** em `bin/npad_slurm_orchestrator.py` (habilitável apenas explicitamente com `--exclude-bad-nodes`). O pré-voo continua gravando `bad_nodes.jsonl` com `exit 42`, permitindo re-submissão sem bloquear os 2 nós. |
| **Spam de retentativas em slots GPU quebrados quando ≥2 tarefas já rodam** | Na prática, espera-se que apenas 1–2 tarefas rodem simultaneamente sem cair em slots corrompidos; tentar relançar uma 3ª tarefa a cada 2–10 min esgotava rapidamente o limite de 15 falhas rápidas (`CC` pausou). | Adicionados `--busy-running-threshold` (padrão `2`) e `--busy-retry-cooldown-sec` (padrão `7200s` = **2h**) em `bin/npad_slurm_orchestrator.py`: com `≥ 2` jobs em `R`, tarefas com falha rápida aguardam **2h** entre tentativas e falhas `bad_node` não pausam a tarefa permanentemente; assim que `< 2` tarefas ficam em `R`, acordam imediatamente. |
| **Persistência do orquestrador no nó de login** | `tmux` não está instalado no nó de login do NPAD, mas **`/usr/bin/screen`** está disponível. | Para treinamentos de múltiplos dias (múltiplos ciclos de **6h** no Slurm), sempre rodar o orquestrador dentro de `screen -dmS <nome> ...` com `tee` para `logs/`. |
| **Pacotes do ambiente `./env` (`pyboost`)** | Faltavam `matplotlib`, `biopython`, `pyarrow` e `requests` (dependência de `external_tools/InformationAccretion`). | Todos instalados em `/home/pdaasobrinho/.conda/envs/pyboost` (`pip install matplotlib biopython pyarrow` + `pip install -e external_tools/InformationAccretion`). `bin/compute_ia.py` e `bin/proteo_prism/go_data.py` também receberam importação *lazy* de `ia`. |
| **Cache em RAM de módulos Python em workers longos** | Workers Slurm iniciados antes de edições em `progress_tracker.py` / `phase2_optimization.py` mantêm os módulos antigos em memória até o fim do ciclo de 6h, sobrescrevendo temporariamente as figuras ao concluir splits. | Resolvido naturalmente a cada renovação de job de 6h; sob demanda, `bin/plot_phase2_optimization_timeline.py` regenera as 3 figuras imediatamente a partir do disco. |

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

5. **Progresso Paralelo por Rodada e ETA Apenas de Tarefas Ativas (`bin/proteo_prism/progress_tracker.py`):**
   - Cada modelo (split) tem peso de duração pré-calculado deterministicamente desde o `--prepare-only`:
     $$\text{weight}(c, k) = n_{\text{proteinas\_validas}}(c, k) \times (n_{\text{categorias}}(c) \times 0.2)$$
   - O painel obsoleto `Current Task` (pensado para execução sequencial) foi **removido** de `overall_progress.png` e `overall_progress.txt`, pois as tarefas rodam em paralelo no Slurm.
   - Em experimentos multi-rodadas (Fase 2), o breakdown por tarefa exibe **3 barras `0–100%` lado a lado** (`Round 1 — Exploration`, `Round 2 — Refined Space`, `Round 3 — Full 5-Split`) + coluna **`Task ETA`** à direita.
   - **ETA apenas para tarefas em treinamento ativo:** `_detect_active_training_tasks()` consulta `squeue` (`state == "R"`, combinado com `current_task` do worker chamador). Tarefas em execução mostram ETA ponderado por peso de duração em 1 GPU (`~1d 10h`), tarefas incompletas pausadas/inativas (ex.: `CC`) mostram **`unknown`**, e concluídas mostram **`Done`**. O `Overall ETA` no topo também exibe `unknown` enquanto houver qualquer tarefa incompleta parada (e usa o gargalo paralelo `max(ETAs)` quando todas as restantes estiverem rodando).
   - **Auto-atualização acoplada das 3 figuras:** `OverallProgressTracker.save()` dispara `_refresh_companion_phase2_plots()` automaticamente (de forma não-fatal), mantendo `overall_progress.png`, `phase2_optimization_progression.png` e `phase2_hyperparameter_spaces.png` sempre sincronizadas.

6. **Retomada Automática por Padrão:**
   - `bin/train_phase2_classifiers.py` busca automaticamente em `outputs/experiments/` um experimento incompleto (`experiment_config.json` presente, `stats.json` ausente) com `"phase": 2` e assinatura idêntica antes de criar nova pasta (use `--fresh` para forçar novo experimento). Assinaturas de Fase 1 (`"phase": 1`) e Fase 2 (`"phase": 2`) são estritamente isoladas.

### 3.4. Visualizações de Interpretabilidade & Performance (`phase2_optimization.py` & `reporting.py`)
1. **Progressão da Otimização e Rodada 3 (`figures/phase2_optimization_progression.png`):**
   - Gerada por `plot_phase2_optimization_timeline` em `bin/proteo_prism/phase2_optimization.py`.
   - **Linha superior (3 painéis):**
     - `A1: Round 1`: máximo acumulado do OOF `Overall Score (%)` por cluster (1..N configs).
     - `A2: Round 2`: contagem de configs reiniciada em `1`; clusters exclusivos da Rodada 1 aparecem como linhas horizontais pontilhadas de baixo alpha (mantidos para a Rodada 3); clusters já avaliados na R1 (`cc_c05`, `deeploc_all`) concluem com 4 tentativas enquanto novos representantes na R2 têm 5 (`4 + 1` transferência).
     - `A3: Round 3 — Full 5-Split`: mapa `Freq (log) × IA` de todos os clusters planejados (210 no experimento atual), com clusters ainda não treinados em **cinza** e clusters treinados coloridos pelo `Overall Score (%)` OOF de 5 splits (formas por tarefa + colorbar dedicado).
   - **Painel B:** trajetória temporal (`Date/Time`) da média de melhor OOF por tarefa contemplando Rodadas 1, 2 e 3.
   - **Painel C:** trajetória temporal alinhada (`sharex` com B) da média de **Raw Test Overall Score (%)** por tarefa nos clusters concluídos da Rodada 3 (Rodadas 1 e 2 são validação-apenas por design anti-vazamento).
2. **Refinamento do Espaço de Hiperparâmetros (`figures/phase2_hyperparameter_spaces.png`):**
   - Gerada por `plot_phase2_hyperparameter_spaces` em `bin/proteo_prism/phase2_optimization.py`, desenhada em formato compacto legível **sem zoom**.
   - Colunas estreitas por macro-tarefa (`MF`, `BP`, `CC`, `DeepLoc`) × linhas por hiperparâmetro com nomes grandes à esquerda e **apenas os extremos `min` e `max`** do espaço original (sem barras/ticks intermediários).
   - **`lr_exponent` e `lr_base` unificados em uma única linha `Learning Rate` (`1e-4` a `0.9`) com eixo X em escala `log10`**.
   - Boxplot horizontal cinza neutro = intervalo reduzido dos top-20% da Rodada 1 (+ mediana e bigodes do range refinado ±10% da Rodada 2); tentativas de R1 e R2 plotadas juntas como pontos com ruído vertical (`y`-jitter) em uma **única escala de cor global** (`OOF Validation Overall Score (%)`).
3. **Gráficos Finais de Performance (`figures/perf_ia_freq_{oof,test}.png`):**
   - `generate_performance_ia_freq_plots` em `bin/proteo_prism/reporting.py` (também acionável via `bin/plot_experiment_performance_scatter.py`):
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
- **Estado em `2026-12-23 14:02` (Progresso Global: `40.2%` · `622 / 1422` modelos split · `104h 36m` de GPU fit acumulado):**
  - **Rodadas 1 e 2:** **100% concluídas em todas as 4 tarefas** (`88` tentativas R1 + `98` tentativas R2 = `186` tentativas totais).
  - **`DEEPLOC`:** **100.0%** (`29/29` modelos — R1 `8/8`, R2 `4/4`, R3 `1/1`; **Concluído**).
  - **`MF`:** **59.9%** total (`200/287` modelos — R1 `16/16`, R2 `20/20`, R3 **`46.6%` / `25/43` clusters**; rodando em `gpunode0`, ETA `~1d 10h`).
  - **`BP`:** **31.5%** total (`298/916` modelos — R1 `48/48`, R2 `60/60`, R3 **`10.1%` / `16/140` clusters**; rodando em `gpunode0`, ETA `~3d 16h`).
  - **`CC`:** **52.5%** total (`95/190` modelos — R1 `16/16`, R2 `14/14`, R3 **`25.2%` / `7/26` clusters**; pausado na instância antiga do orquestrador `pprism_phase2` após 15 falhas rápidas de slot GPU, ETA `unknown` até reinicialização do orquestrador).
- **Observação de interpretabilidade (espaços refinados da R1 → R2):** `MF` e `CC` convergiram para o mesmo subespaço ótimo (`max_depth=[7,8]`, `max_bin=255`, `gd_steps=2`, `colsample≈[0.21,0.34]`, `lr` intermediário), enquanto `BP` favoreceu árvores mais rasas (`[4,7]`), `lr` mais alto e `subsample` mais elevado (`[0.76,0.85]`), e `DeepLoc` travou em `lr` menor (`lr_exponent=3`), `subsample≈[0.38,0.41]` e `es≈[229,244]`.

---

## 5. Comandos Úteis de Operação e Monitoramento no NPAD

```bash
# 1. Acompanhar o orquestrador ativo da Fase 2 (sessão screen `pprism_phase2`):
screen -r pprism_phase2          # (Ctrl+A, D para desanexar sem parar)
tail -f logs/orchestrator_phase2_r3_c8_rep4pct.log

# 2. Consultar o dashboard textual de progresso (por rodada e ETA de tarefas ativas):
cat outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct/overall_progress.txt

# 3. Regenerar sob demanda as 3 figuras de acompanhamento da Fase 2:
./env/bin/python bin/plot_phase2_optimization_timeline.py \
  --experiments outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct

# 4. Inspecionar a fila Slurm atual e rankings de partições de CPU:
squeue -u "$USER" -o "%.18i %.12P %.34j %.2t %.10M %.6D %R"
bash experiment_scripts/npad/run_cpu_npad.sh --list-partitions

# 5. Executar qualquer script/teste pesado em nó de CPU (fora do nó de login):
bash experiment_scripts/npad/run_cpu_npad.sh --cpus 8 --mem 32G --time 01:00:00 --wait -- \
  python -m unittest tests/test_npad_resume_and_orchestrator.py tests/test_phase2_optimization.py -v

# 6. Regenerar plots de performance (2 painéis) para experimentos concluídos:
./env/bin/python bin/plot_experiment_performance_scatter.py
```

---

## 6. Próximos Passos & Melhorias Planejadas (`project_guidelines.md`)

1. **Retomada de `CC` com o novo orquestrador:** Quando conveniente (ex.: após maior avanço ou conclusão de `MF`), reiniciar a sessão `screen` `pprism_phase2` na mesma pasta de experimento para ativar o throttling de 2h em produção (`--busy-retry-cooldown-sec 7200`) e concluir os 19 clusters restantes de `CC` na Rodada 3.
2. **Ajuste futuro no ranqueamento da Rodada 1 *(adiado intencionalmente até encerrar o experimento atual)*:** Alterar o critério de ranqueamento das combinações da Rodada 1 em cada tarefa de média bruta de `Overall Score` para ordenação lexicográfica `(melhor_rank_na_tarefa, rank_medio_entre_clusters_da_tarefa)` (e garantir que a Rodada 2 só inicie após 100% dos clusters da Rodada 1 daquela tarefa terminarem).
3. **Regularização Hierárquica (`### Regularização hierárquica:`):** Após a conclusão e análise desta validação completa da Fase 2 (`stats.json` com `full_ontology_test_raw`, `optimization_trials.tsv`, `round2_space_<TASK>.json` e `onnx_models/`), implementar e comparar alternativas de correção hierárquica de scores no grafo GO completo sobre as predições `raw` de teste da Rodada 3.


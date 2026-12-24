# Síntese dos Métodos de Propagação e Regularização Hierárquica no Grafo GO

Os métodos de regularização hierárquica aplicados à *Gene Ontology* (GO) e às soluções premiadas do CAFA 5/6 dividem-se em **três famílias operacionais**:
1. **Operadores Unidirecionais e de Preenchimento** (impõem limites monotônicos em um único sentido do DAG ou apenas preenchem lacunas);
2. **Pós-Processamentos Bidirecionais e *Blends* Suavizados** (combinam sinais *bottom-up* dos filhos, *top-down* dos pais e a predição bruta $P_{\text{raw}}$);
3. **Propagação Condicional Multiplicativa** (converte scores condicionais $P(N \mid \text{Par}(N))$ em probabilidades marginais $P(N)$ da raiz para as folhas).

---

## 0. Mapeamento das Fontes e Eliminação de Duplicatas

A revisão cruzada do texto anterior com os três documentos em `knowledgebase/py-boost/` (`2nd solution of CAFA 6`, `3rd place solution` e o código-fonte `cafa6_protlib.md`) identificou **sobreposições diretas** e **diferenças entre texto, diagrama e código real**:

* **2º lugar (`U900`) vs. 3º lugar (`yuanllo153`):** a solução de 3º lugar reproduz diretamente a arquitetura da equipe U900 (CAFA 5 2º lugar / CAFA 6 2º lugar). Portanto:
  * *Channel d (Relaxed propagation)* do 3º lugar **é idêntico** ao *Propagate mode 1* do 2º lugar e ao kernel CuPy `fix_conditional` (`conditional_col_kernel`) em `cafa6_protlib.md` (`metric.py`).
  * *Channel c (Strict propagation)* do 3º lugar **é idêntico** ao *Propagate mode 2* do 2º lugar.
  * O parâmetro `propagate=True` em `create_helpers.py` citado no 3º lugar (`prop_max_cpu` + máscara `NaN`) **não é pós-processamento de predições**, e sim a propagação de anotações positivas e geração de negativos condicionais na **matriz alvo de treino** (equivalente ao que o `proteo-prism` já executa em `_expand_ontology_annotations_once`).
* **Três variantes distintas dentro do pós-processamento do 2º lugar (`U900`):**
  1. **Diagrama do writeup:** amortecimento `0,7 / 0,3` aplicado *dentro de cada nó* sem trava unilateral + média $1/2$ (Seção 2.3).
  2. **Texto do writeup:** limites puros `max` (filhos) e `min` (pais) + média tripla $1/3$ com $P_{\text{raw}}$ (caso particular da Seção 2.1).
  3. **Código real (`scripts/postproc/step_c6.py` + `make_submission.py` em `cafa6_protlib.md`):** limites puros `propagate_max` e `propagate_min` suavizados *após* a travessia por um fator `--lr` ($\alpha = 0{,}1$ por padrão) e combinados por `--max-rate` ($w = 0{,}5$), resultando em $0{,}90\,P_{\text{raw}} + 0{,}05\,P_{\max}^{\text{puro}} + 0{,}05\,P_{\min}^{\text{puro}}$ (Seção 2.1).
* **Método atualmente ativo na validação do `proteo-prism`:** `calc_normalized_y_pred` em `bin/proteo_prism/gene_ontology.py` corresponde exatamente à **Propagação Híbrida Unilateral Amortecida (`0,7 / 0,3`) + Média Tripla** (Seção 2.2).

---

## 1. Família 1 — Operadores Unidirecionais Puros e de Preenchimento

Modelos *multi-label* independentes frequentemente violam a *True Path Rule*, prevendo um termo filho específico com probabilidade maior que a de seu ancestral ($P(\text{Filho}) > P(\text{Pai})$). Os operadores abaixo atuam em sentido único sobre o DAG.

### 1.1. Propagação *Bottom-Up* de Máximo Puro (`max_up` — Filhos $\rightarrow$ Pais)
*(Referência: `cafa_utils.py` `propagate(..., mode='max')` e `scripts/prop_tsv.py` em `cafa6_protlib.md`)*

Percorre o DAG das folhas até a raiz (*postorder* / ordem topológica inversa) atualizando cada nó *in-place* para que nenhum pai tenha score inferior ao de qualquer descendente:
$$P_{\max}(N) = \max\!\left(P(N),\; \max_{m \in \text{Chld}(N)} P_{\max}(m)\right)$$
* **Propriedades:** garante **100% de consistência topológica** ($P(\text{Pai}) \ge P(\text{Filho})$ em todas as arestas); nunca reduz predições existentes e transfere detecções confiantes de termos específicos para ancestrais gerais. Pode inflar falsos positivos nos ancestrais caso um único classificador folha emita um *outlier* alto.

### 1.2. Propagação *Top-Down* de Mínimo Puro (`min_down` — Pais $\rightarrow$ Filhos)
*(Referência: `propagate_min` em `scripts/postproc/step_c6.py` sem blend)*

Percorre o DAG da raiz até as folhas (*preorder* / por camadas de profundidade `get_depths`) atualizando cada nó *in-place* para que nenhum filho supere seu ancestral mais restritivo:
$$P_{\min}(N) = \min\!\left(P(N),\; \min_{k \in \text{Par}(N)} P_{\min}(k)\right)$$
* **Propriedades:** também garante **100% da *True Path Rule***, porém de forma conservadora (poda falsos positivos em folhas específicas quando o ancestral não tem suporte, às custas de derrubar folhas verdadeiras caso um ancestral intermediário sofra falso negativo).

### 1.3. Propagação *Bottom-Up* de Preenchimento (`cafa_fill` — Modo `fill` Oficial do CAFA)
*(Referência: `cafa_utils.py` `mode='fill'` e `metric.py` `propagate_correct(..., mode='fill')` em `cafa6_protlib.md`)*

É o modo padrão usado pelo avaliador `CAFAMetric` do CAFA. Percorre o grafo das folhas para a raiz, mas **só propaga o máximo dos filhos se a probabilidade do pai estiver ausente ou exatamente igual a zero**:
$$P_{\text{fill}}(N) = \begin{cases} \max_{m \in \text{Chld}(N)} P_{\text{fill}}(m), & \text{se } P(N) = 0 \text{ (ou ausente)} \\ P(N), & \text{se } P(N) > 0 \end{cases}$$
* **Propriedades:** útil para preencher termos não cobertos pelos classificadores (ou filtrados por *threshold* de qualidade), porém **não altera** predições contínuas estritamente positivas ($P(N) > 0$) de modelos GBDT densos — sobre matrizes densas sem zeros exatos, equivale a `raw` a menos que termos descartados sejam zerados antes da propagação.

---

## 2. Família 2 — Pós-Processamentos Bidirecionais e *Blends* Suavizados

Em vez de escolher exclusivamente *bottom-up* (otimista) ou *top-down* (pessimista), combinam ambos os sentidos com a probabilidade bruta $P_{\text{raw}}$.

### 2.1. Combinação Linear de Limites Puros (`blend_minmax` — Código Real `step_c6.py` & Média Tripla)
*(Referência: `scripts/postproc/step_c6.py` + `make_submission.py` em `cafa6_protlib.md` e texto do 2º lugar CAFA 6)*

Computa independentemente as matrizes monotônicas puras $P_{\max}$ (Seção 1.1) e $P_{\min}$ (Seção 1.2) sobre o grafo e faz uma combinação convexa com $P_{\text{raw}}$:
$$P_{\text{final}}(N) = (1 - \beta_{\max} - \beta_{\min})\,P_{\text{raw}}(N) + \beta_{\max}\,P_{\max}(N) + \beta_{\min}\,P_{\min}(N)$$
No código real `step_c6.py` + `make_submission.py`, cada ramo aplica `mat = lr * mat_prop + (1 - lr) * mat_raw` e depois combina `w * pred_max + (1 - w) * pred_min`, o que equivale a $\beta_{\max} = w \cdot \text{lr}$ e $\beta_{\min} = (1 - w) \cdot \text{lr}$. Essa formulação **unifica** dois métodos importantes:
* **Blend Suave CAFA 6 (`cafa6_postproc_lr01`, padrão do código `lr=0.1, w=0.5`):** $\beta_{\max} = 0{,}05,\; \beta_{\min} = 0{,}05$:
  $$P_{\text{final}}(N) = 0{,}90\,P_{\text{raw}}(N) + 0{,}05\,P_{\max}(N) + 0{,}05\,P_{\min}(N)$$
  Preserva a calibração original do classificador aplicando uma regularização hierárquica residual leve.
* **Média Tripla Simétrica (`pure_minmax_triple`, texto do writeup `lr=2/3, w=0.5`):** $\beta_{\max} = 1/3,\; \beta_{\min} = 1/3$:
  $$P_{\text{final}}(N) = \frac{P_{\text{raw}}(N) + P_{\max}(N) + P_{\min}(N)}{3}$$
  Dá peso igual à evidência local, ao suporte máximo dos descendentes e ao teto mínimo dos ancestrais, sem vazamento de raízes altas para folhas zero. *(Nota: como mistura $P_{\text{raw}}$ e $P_{\min}$ com $P_{\max}$, suaviza violações topológicas mas não impõe $P(\text{Pai}) \ge P(\text{Filho})$ de forma rígida a menos que seja seguida de um `max_up` final.)*

### 2.2. Propagação Híbrida Unilateral Amortecida (0,7 / 0,3) + Média Tripla (`hybrid_damped_triple`)
*(Referência: `calc_normalized_y_pred` atualmente implementado em `bin/proteo_prism/gene_ontology.py`)*

Combina o amortecimento `0,7 / 0,3` a cada passo da travessia com travas unilaterais (`maximum` / `minimum`) e média tripla final:
* **Passagem *Bottom-Up* (*Postorder*, *in-place*):**
  $$v_{\text{up}}(N) = 0{,}7 \cdot \max_{m \in \text{Chld}(N)} P_{\max}(m) + 0{,}3 \cdot P_{\max}(N), \qquad P_{\max}(N) \leftarrow \max\!\bigl(P_{\max}(N),\; v_{\text{up}}(N)\bigr)$$
* **Passagem *Top-Down* (*Preorder*, *in-place*):**
  $$v_{\text{down}}(N) = 0{,}7 \cdot \min_{k \in \text{Par}(N)} P_{\min}(k) + 0{,}3 \cdot P_{\min}(N), \qquad P_{\min}(N) \leftarrow \min\!\bigl(P_{\min}(N),\; v_{\text{down}}(N)\bigr)$$
* **Combinação final:** $P_{\text{final}}(N) = \frac{1}{3}\bigl(P_{\text{raw}}(N) + P_{\max}(N) + P_{\min}(N)\bigr)$.
* **Propriedades:** mais conservadora que a Média Tripla Rígida (Seção 2.1), pois um filho alto eleva o pai apenas até a média ponderada $0{,}7/0{,}3$ (atenuando *outliers* de folhas isoladas), e um pai baixo reduz o filho gradualmente.

### 2.3. Média Ponderada *In-Place* Irrestrita (0,7 / 0,3) (`weighted_inplace_07_03`)
*(Referência: diagrama ilustrativo da página 10 do writeup do 2º lugar do CAFA 6)*

Executa as duas travessias *in-place* **sem** travas unilaterais `max`/`min` e tira a média simples das duas matrizes:
* **Passagem *Top-Down* (*Preorder*):** $P_{\min}(N) = 0{,}7 \cdot \min_{k \in \text{Par}(N)} P_{\min}(k) + 0{,}3 \cdot P(N)$
* **Passagem *Bottom-Up* (*Postorder*):** $P_{\max}(N) = 0{,}7 \cdot \max_{m \in \text{Chld}(N)} P_{\max}(m) + 0{,}3 \cdot P(N)$
* **Combinação final:** $P_{\text{post}}(N) = \frac{1}{2}\bigl(P_{\min}(N) + P_{\max}(N)\bigr)$ (se $P(N)$ for ausente/`None`, usa $1{,}0 \cdot \min/\max$).
* **Limitação crítica:** como não há trava `np.minimum` no passo *top-down*, pais gerais próximos da raiz (com probabilidade alta) **inflam artificialmente folhas específicas** que tinham $P(N) \approx 0$, degradando precisão/AUPRC em termos raros.

### 2.4. Normalização Simultânea de 1 Passo (`simultaneous_1step`)
Calcula as misturas $0{,}7 / 0{,}3$ de pais e filhos lendo **apenas o vetor bruto inicial** $P_{\text{raw}}$ (atualização estilo Jacobi, sem *in-place* nem ordem topológica) e retorna a média $1/2$:
$$P_{\text{1step}}(N) = \frac{1}{2}\!\left(0{,}7 \min_{k \in \text{Par}(N)} P_{\text{raw}}(k) + 0{,}3\,P_{\text{raw}}(N)\right) + \frac{1}{2}\!\left(0{,}7 \max_{m \in \text{Chld}(N)} P_{\text{raw}}(m) + 0{,}3\,P_{\text{raw}}(N)\right)$$
* *(Para nós raiz sem pais ou folhas sem filhos na vizinhança avaliada, o termo ausente mantém o próprio $P_{\text{raw}}(N)$.)* Sofre da mesma inflação *top-down* de 2.3 caso não use trava unilateral, e não propaga informação em cascata nível a nível.

---

## 3. Família 3 — Propagação Condicional Multiplicativa & Stacking GCN `[Requer recursos extras — Não testar nesta etapa]`

> **[Fora do escopo inicial — requer mais do que `.obo` + `networkx` + `numpy`]:**
> Diferentemente das Famílias 1 e 2 (que são pós-processamentos algébricos puros sobre `y_pred` + `.obo`), os métodos desta família dependem de **artefatos extras de dados e/ou treinamento supervisionado adicional**:
> 1. **Vetor de *priors* empíricos de treino (`prior.npy` / `nulls.npy`):** quando nem todos os nós ancestrais do `.obo` possuem classificador avaliado (ex.: termos `< 40` proteínas, avaliação parcial de clusters da Rodada 3 ou filtragem por *threshold* de qualidade), o cálculo *top-down* precisa preencher os ancestrais ausentes com suas frequências condicionais empíricas na base de treino.
> 2. **Modelo supervisionado de *Stacking* (GCN em PyTorch + features GOA):** nas soluções de 2º e 3º lugar do CAFA 6, `cond_relaxed` e `cond_strict` **não são usados diretamente como predição final** — a multiplicação nível a nível comprime fortemente a escala das probabilidades nas folhas, servindo como canais de entrada (em *log-odds*) para treinar uma **Graph Convolutional Network (GCN)** sobre predições OOF, embeddings aprendíveis de termos e anotações eletrônicas externas (GOA).

Nas soluções de 2º e 3º lugar do CAFA 6, modelos treinados com negativos condicionais puros (positivos propagados $= 1$, filhos diretos de positivos $= 0$, demais ramos $= \text{NaN}$) estimam probabilidades condicionais $P_{\text{cond}}(N) = P(N \mid \text{Par}(N))$. Na inferência, percorre-se o DAG **Top-Down** (por profundidade / ordem topológica da raiz às folhas, preenchendo ancestrais sem modelo com *priors* empíricos de treino) para reconstruir $P(N)$.

### 3.1. Propagação Condicional Relaxada — União "OU" (`cond_relaxed`)
*(Referência: Propagate Mode 1 / kernel `fix_conditional` em `cafa6_protlib.md` / Channel d no 3º lugar)*

Assume independência entre os pais diretos e exige que **pelo menos um pai** sustente o termo filho:
$$P(N) = P_{\text{cond}}(N) \times \left(1 - \prod_{K \in \text{Par}_{\text{dir}}(N)} \bigl(1 - P(K)\bigr)\right)$$
* **Propriedades:** garante automaticamente $P(N) \le \max_{K \in \text{Par}_{\text{dir}}(N)} P(K)$ (e para pai único, $P(N) = P_{\text{cond}}(N)\cdot P(K) \le P(K)$). É tolerante a falsos negativos em um ramo alternativo do DAG quando outro pai é forte (ex.: pais $0{,}9$ e $0{,}5$ com $P_{\text{cond}} = 0{,}8 \Rightarrow P = 0{,}8 \times 0{,}95 = 0{,}76$).

### 3.2. Propagação Condicional Estrita — Interseção "E" (`cond_strict`)
*(Referência: Propagate Mode 2 no 2º lugar / Channel c no 3º lugar)*

Exige suporte simultâneo de **todos os pais diretos** do termo:
$$P(N) = P_{\text{cond}}(N) \times \prod_{K \in \text{Par}_{\text{dir}}(N)} P(K)$$
* **Propriedades:** garante estritamente a *True Path Rule* ($P(N) \le P(K)\;\forall K \in \text{Par}(N)$), mas provoca forte decaimento multiplicativo conforme a profundidade e o grau de entrada aumentam (no mesmo exemplo: $0{,}8 \times 0{,}9 \times 0{,}5 = 0{,}36$).
* **Observação para o `proteo-prism`:** no CAFA 6 (`U900`), `cond_relaxed` e `cond_strict` são passados juntos em *log-odds* para uma **GCN de stacking**, que recalibra a perda de escala multiplicativa. Como os GBDTs do `proteo-prism` são treinados com *soft labeling* + negativos condicionais + *Random Negative Sampling* (`RNS ≈ 0,24`), suas saídas brutas têm natureza **híbrida (semi-condicional)**: aplicar multiplicação direta sem recalibração deve ser avaliado sobre **pais diretos** (nunca sobre o fecho transitivo completo, pois multiplicar todos os ancestrais colapsaria as probabilidades a zero!).

---

## 4. Conectividade no Grafo OBO & Subconjuntos de Categorias

O comportamento de qualquer método acima depende de **quais arestas** conectam os termos avaliados:

1. **Arestas Diretas no Grafo OBO (`direct` — `is_a` e `part_of`):**
   * Obrigatória para os métodos **multiplicativos condicionais** (`cond_relaxed`, `cond_strict`), onde multiplicar ancestrais transitivos contaria o mesmo caminho múltiplas vezes.
   * Quando há termos do OBO sem classificador (ex.: `< 40` proteínas ou categorias removidas por *threshold* de qualidade), propagar apenas sobre subgrafos de arestas diretas pode desconectar avôs de netos. A solução correta em grafo direto é **propagar sobre o DAG OBO completo** (inicializando nós não preditos como neutros: `0` no `max_up`, `1` no `min_down`, ou *prior* no condicional) e só depois extrair o subconjunto de colunas avaliadas.
2. **Fecho Transitivo Induzido (`transitive` — `ancestors` / `descendants` restritos aos termos preditos):**
   * Para operadores idempotentes de ordem (`max` e `min`), propagar sobre arestas diretas com nós intermediários neutros no DAG completo é **matematicamente equivalente** a usar o fecho transitivo entre os termos presentes!
   * Já em métodos com amortecimento por salto (`0,7 / 0,3`, como `hybrid_damped_triple`), o fecho transitivo conecta diretamente qualquer ancestral/descendente avaliado em 1 salto mesmo quando nós intermediários foram filtrados.

---

## 5. Quadro-Síntese Consolidado (Catálogo para Implementação e Benchmark)

### 5.1. Métodos Puros (`.obo` + `networkx` + `numpy` apenas — **Escopo Atual**)

| ID Canônico | Método | Família | Direção & *In-Place* | Garante $P(\text{Pai}) \ge P(\text{Filho})$? | Vizinhança Recomendada | Origem / Status no Projeto |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| `raw` | Sem propagação (scores brutos) | Baseline | — | Não | — | Saída `test_ensemble_raw` da Rodada 3 |
| `max_up` | Propagação *Bottom-Up* de Máximo Puro | Unidirecional | Folhas $\rightarrow$ Raiz (Sim) | **Sim (100%)** | Fecho transitivo / DAG completo | `cafa_utils.py` (`mode='max'`), `prop_tsv.py` |
| `min_down` | Propagação *Top-Down* de Mínimo Puro | Unidirecional | Raiz $\rightarrow$ Folhas (Sim) | **Sim (100%)** | Fecho transitivo / DAG completo | `step_c6.py` (`direction='min'`, $\alpha=1$) |
| `cafa_fill` | Preenchimento *Bottom-Up* apenas em zeros/ausentes | Preenchimento | Folhas $\rightarrow$ Raiz (Sim) | Parcial (só em lacunas) | DAG OBO completo | `cafa_utils.py` / `CAFAMetric` (`mode='fill'`) |
| `cafa6_postproc_lr01` | Blend Linear Suave ($0{,}90\,P_{\text{raw}} + 0{,}05\,P_{\max} + 0{,}05\,P_{\min}$) | Bidirecional | 2 passos + blend | Suavizado | Fecho transitivo / DAG completo | Código real `step_c6.py` + `make_submission.py` |
| `pure_minmax_triple` | Limites Puros + Média Tripla ($1/3\,P_{\text{raw}} + 1/3\,P_{\max} + 1/3\,P_{\min}$) | Bidirecional | 2 passos + blend | Suavizado | Fecho transitivo / DAG completo | Texto do writeup 2º lugar CAFA 6 (`U900`) |
| `hybrid_damped_triple` | Limites Unilaterais Amortecidos ($0{,}7/0{,}3$) + Média Tripla | Bidirecional | 2 passos + blend | Suavizado | Fecho transitivo (`full`) | **`calc_normalized_y_pred` atual (`gene_ontology.py`)** |
| `weighted_inplace_07_03` | Média Ponderada Irrestrita ($0{,}7/0{,}3$) *In-Place* | Bidirecional | 2 passos + média $1/2$ | Não (infla folhas) | Arestas diretas / `full` | Diagrama pág. 10 do writeup 2º lugar CAFA 6 |
| `simultaneous_1step` | Normalização Simultânea de 1 Passo (sem *in-place*) | Bidirecional | 1 passo (Não) | Não | Fecho transitivo (`full`) | Variante Jacobi sem cascata |

### 5.2. Métodos com Dependências Extras (`[Não testar ainda]`)

| ID Canônico | Método | Dependências Além de `.obo` + `networkx` + `numpy` | Origem |
| :--- | :--- | :--- | :--- |
| `cond_relaxed` | Propagação Condicional Relaxada ("OU": $1 - \prod(1 - P)$) | **`[Não testar ainda]`** Vetor de *priors* empíricos do treino (`prior.npy`) para ancestrais ausentes + recalibração via stacking (GCN) / treino condicional puro | Mode 1 (`U900`), `fix_conditional`, Ch. d (3º lugar) |
| `cond_strict` | Propagação Condicional Estrita ("E": $\prod P$) | **`[Não testar ainda]`** Vetor de *priors* empíricos do treino (`prior.npy`) para ancestrais ausentes + recalibração via stacking (GCN) / treino condicional puro | Mode 2 (`U900`), Ch. c (3º lugar) |
| `gcn_stacking` | Stacking Hierárquico com Rede Convolucional de Grafo (GCN) | **`[Não testar ainda]`** Treinamento supervisionado PyTorch sobre OOFs, embeddings aprendíveis de termos, *priors* e features GOA externas | Stacking final do 2º e 3º lugares do CAFA 6 |

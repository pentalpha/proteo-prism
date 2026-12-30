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

## 6. Propagação Integrativa e Regularização Multi-Relacional (Estágio 2 — Pós-Processamento)

Em vez de alterar a matriz de alvos durante o treinamento dos modelos GBDT, as hipóteses integrativas serão avaliadas como uma **rodada posterior de regularização em pós-processamento (Estágio 2)**. O objetivo é preservar a espinha dorsal monotônica já validada por `is_a` e `part_of` e testar se sinais inter-ontologias, relações semânticas adicionais e predições externas de localização subcelular (DeepLoc) refinam as probabilidades sem introduzir falsos positivos.

### Hipóteses sob Teste

* **[HP1 — Conectividade Inter-Ontologias]:** Substituir os três grafos isolados (`go-basic`) pelo grafo unificado com conexões entre aspectos (`go.obo`) melhora os scores globais e por subontologia? 
* **[HP1.9 — Conectividade MF -> {BP,CC}]:** Como MF tem resultados muito melhores que BP e CC, podemos usar MF para melhorar os outros dois?
* **[HP2 — Regularização Multi-Relacional Ponderada]:** Incorporar relações adicionais do GO (`occurs_in`, `regulates`, `positively_regulates`, `negatively_regulates`, `happens_during`, `starts_during`, `ends_during`) com **pesos relacionais distintos** — comparando múltiplos perfis de atenuação — supera tanto o baseline do Estágio 1 quanto o uso de pesos uniformes ($w_r = 1{,}0$)?
* **[HP3 — Qualidade de cada termo GO como peso]:** Testar formas de condicionar propagação de pesos a qualidade de predição dos termos, partindo de principio de que termos mal-classificados não deveriam ser tão propagados;
* **[HP4 — Ancoragem Externa DeepLoc $\rightarrow$ GO-CC]:** Conectar as predições de localização subcelular do DeepLoc ao grafo GO-CC via `uniprotkb_sl2go` melhora `CC` (e, em conjunto com HP1/HP2, propaga ganhos para `BP`/`MF` via `occurs_in`)?

---

### 6.1. Pipeline em Dois Estágios (com Re-Projeção Opcional)

Para isolar o efeito real das novas conexões sem corromper o ganho obtido na Seção 5.3, o fluxo operacional é desacoplado:

1. **Estágio 1 — Regularização Intra-Ontologia Estrita ($P_{\text{raw}} \rightarrow P^{(1)}$):**
Aplica o vencedor da Seção 5.3 (`pure_minmax_triple` sobre `is_a` + `part_of` intra-aspecto, peso $1{,}0$).
2. **Estágio 2 — Regularização Integrativa ($P^{(1)} \rightarrow P^{(2)}$):**
Aplica os operadores integrativos de **HP1**, **HP2** e/ou **HP4** sobre $P^{(1)}$ com atenuação relacional $w_r$ e fator de mistura residual $\gamma \in (0, 1]$:

$$P^{(2)}(N) = (1 - \gamma)\,P^{(1)}(N) + \gamma\,P_{\text{integ}}^{(w)}(N)$$



*(Testar também a variante de estágio único — aplicando `go.obo` diretamente sobre $P_{\text{raw}}$ — como controle de ablação.)*
3. **Estágio 3 (Opcional) — Re-Projeção Topológica Intra-Ontologia ($P^{(2)} \rightarrow P^{(3)}$):**
Quando o Estágio 2 eleva ou reduz um termo $N$ via aresta externa (ex.: `DeepLoc` $\rightarrow$ `CC`, ou `BP` $\xrightarrow{\text{occurs\_in}}$ `CC`), re-aplicar `pure_minmax_triple` (ou `max_up`) estritamente sobre `is_a` + `part_of` propaga o novo sinal para ancestrais/descendentes locais e controla `GO_TPR_Viol_Pct`.

---

### 6.2. HP1 — Grafo GO Interconectado (`go.obo`) e Protocolo Anti-Ciclos

* **Fonte do grafo:** `[https://purl.obolibrary.org/obo/go.obo](https://purl.obolibrary.org/obo/go.obo)` (*Core ontology*). Diferentemente do `go-basic.obo`, o `go.obo` inclui ligações entre diferentes aspectos do GO (por exemplo, `MF` $\xrightarrow{\text{part\_of}}$ `BP`, `BP/MF` $\xrightarrow{\text{occurs\_in}}$ `CC`, e relações `regulates*` entre `MF` e `BP`), mas também contém relações que quebram a aciclicidade.

#### Protocolo Obrigatório de Saneamento e Verificação de DAG

Antes de executar qualquer travessia topológica (*preorder*/*postorder*) sobre qualquer subconjunto de relações $R$:

1. **Lista de Exclusão Permanente ($w_r = 0{,}0$):**
* **Metadados:** descartar `has_ontology_root_term` e `term_tracker_item`.
* **Aresta inversa (`has_part`):** excluir **obrigatoriamente**. Por ser o inverso estrutural de `part_of`, `has_part` cria ciclos triviais de comprimento 2 ($A \xrightarrow{\text{part\_of}} B \xrightarrow{\text{has\_part}} A$) e induz propagação *top-down* biologicamente inválida (possuir um complexo não implica possuir todas as suas subunidades).


2. **Teste Formal de Aciclicidade por Subconjunto $R$:**
* Construir $G_R$ contendo apenas as arestas em $R$ e verificar `nx.is_directed_acyclic_graph(G_R)`.
* Caso existam ciclos em algum subconjunto candidato, listar os componentes fortemente conexos (`nx.strongly_connected_components(G_R)` com tamanho $> 1$) e registrar quais tipos de relação fecham o ciclo.
* **Política de resolução de ciclos:** (a) remover o tipo de aresta causador do ciclo nas travessias em cascata, **ou** (b) restringir as relações cíclicas a uma atualização **1-passo (estilo Jacobi)** lendo apenas $P^{(1)}$, que não requer ordenação topológica nem DAG.



#### Decomposição Experimental de HP1 (Isolando Conectividade vs. Pesos)

* **`HP1a` (`go_obo_core_cross`):** Apenas `is_a` + `part_of` do `go.obo` (peso $1{,}0$), habilitando especificamente as ligações `part_of` entre aspectos (ex.: `MF` $\rightarrow$ `BP`).
* **`HP1b` (`go_obo_plus_occurs`):** `HP1a` + `occurs_in` (ponte espacial `BP`/`MF` $\rightarrow$ `CC`).
* **`HP1c` (`go_obo_plus_reg`):** `HP1b` + família `regulates` (`regulates`, `positively_regulates`, `negatively_regulates`).
* **`HP1d` (`go_obo_all_valid`):** `HP1c` + família temporal (`happens_during`, `starts_during`, `ends_during`).

---

### 6.3. HP2 — Relações Adicionais, Operadores Ponderados e Experimento de Pesos Relacionais

#### Taxonomia Biológica e Direcionalidade Assimétrica das Relações

Um erro crítico em pós-processamento multi-relacional é aplicar `max_up` e `min_down` de forma cega e simétrica em todas as relações. Cada família possui implicação lógica distinta:

| Família | Relações no `go.obo` | Implicação Biológica ($C \xrightarrow{r} P$) | Suporte *Bottom-Up* ($C \Rightarrow P$) | Teto *Top-Down* ($\neg P \Rightarrow \neg C$) |
| --- | --- | --- | --- | --- |
| **Estrutural (Backbone)** | `is_a`, `part_of` | Identidade ou inclusão direta no processo/complexo | **Sim (Forte, $w = 1{,}0$)** | **Sim (Forte, $w = 1{,}0$)** |
| **Espacial / Topológica** | `occurs_in` | Se o processo $C$ ocorre no compartimento $P$, a proteína precisa estar em $P$ | **Sim (Alto)** — executar $C$ implica presença em $P$ | **Sim (Moderado/Alto)** — ausência em $P$ desfavorece $C$ |
| **Modulação Funcional** | `regulates`, `positively_regulates`, `negatively_regulates` | $C$ modula a taxa/início de $P$, mas não executa $P$ diretamente (inibidores frequentemente têm domínios distintos dos executores) | **Parcial (Atenuado)** — envolvimento na via sem execução direta | **Não recomendado (ou muito fraco)** — não executar $P$ *não* impede a proteína de regular $P$ |
| **Co-ocorrência Temporal** | `happens_during`, `starts_during`, `ends_during` | $C$ compartilha janela temporal com $P$ sem dependência bioquímica estrita | **Fraco (Suavização)** — sinal contextual mínimo | **Não recomendado** — ausência de $P$ não invalida $C$ |
| **Excluídas** | `has_part`, `has_ontology_root_term`, `term_tracker_item` | Inversa top-down / metadados administrativos | **Descartar ($w = 0{,}0$)** | **Descartar ($w = 0{,}0$)** |

#### Formulação Matemática dos Operadores Ponderados em Pós-Processamento

Dado um peso relacional $w_r \in [0, 1]$ para cada aresta $m \xrightarrow{r} N$ (filho/origem $\rightarrow$ pai/destino):

1. **Reforço *Bottom-Up* Atenuado (`weighted_max_up`):**
Quanto menor $w_r$, menor o impulso transferido de $m$ para $N$ (em $w_r = 0$, o operador é estritamente neutro):

$$P_{\max}^{(w)}(N) = \max\!\left(P^{(1)}(N),\; \max_{(m \xrightarrow{r} N)} \bigl(w_r \cdot P^{(1)}(m)\bigr)\right)$$


2. **Teto *Top-Down* Relaxado (`weighted_min_down` — atenção à inversão!):**
Em `min_down`, multiplicar o pai por $w_r < 1$ tornaria o teto *mais restritivo* do que $w_r = 1$ (comportamento invertido). A formulação matematicamente consistente (implicação *fuzzy* linear) relaxa o teto em direção a $1{,}0$ conforme $w_r \to 0$:

$$c_{\text{down}}(k \xrightarrow{r} N) = 1 - w_r \cdot \bigl(1 - P^{(1)}(k)\bigr) = w_r \cdot P^{(1)}(k) + (1 - w_r)$$


$$P_{\min}^{(w)}(N) = \min\!\left(P^{(1)}(N),\; \min_{(N \xrightarrow{r} k)} c_{\text{down}}(k \xrightarrow{r} N)\right)$$


* Verifica os extremos: para $w_r = 1{,}0$, $c_{\text{down}} = P^{(1)}(k)$ (`min_down` puro); para $w_r = 0{,}0$, $c_{\text{down}} = 1{,}0$ (neutro).
* Recomenda-se restringir `weighted_min_down` apenas a `is_a`, `part_of` e `occurs_in` (definindo $w_r^{\text{down}} = 0$ para `regulates*` e `*_during`), testando a versão simétrica apenas como ablação.


3. **Combinação Residual de Estágio 2:**
* **Apenas reforço *bottom-up*:** $P^{(2)}(N) = (1 - \gamma)\,P^{(1)}(N) + \gamma\,P_{\max}^{(w)}(N)$
* **Bidirecional (análogo ao `pure_minmax_triple`):** $P^{(2)}(N) = (1 - \gamma)\,P^{(1)}(N) + \frac{\gamma}{2}\,P_{\max}^{(w)}(N) + \frac{\gamma}{2}\,P_{\min}^{(w)}(N)$


4. **Regime de Travessia (1-Salto vs. Cascata):**
* **1-Salto (Jacobi sobre $P^{(1)}$):** cada aresta adicional transfere sinal apenas entre vizinhos diretos, impedindo difusão excessiva e dispensando aciclicidade global.
* **Cascata (*in-place* sobre DAG):** aplica multiplicação cumulativa ao longo de caminhos ($w_{r_1} \cdot w_{r_2} \cdots$), atenuando naturalmente cadeias longas de relações indiretas.



#### Experimento de Varredura de Pesos Relacionais (Obrigatório em HP2)

Para evitar escolhas arbitrárias e quantificar a sensibilidade do F-max aos pesos, o experimento deve comparar sistematicamente **cinco regimes de ponderação**, além de uma **ablação individual por família**:

| Perfil de Pesos (ID) | `is_a` / `part_of` | `occurs_in` | `regulates` / `pos_reg` | `neg_reg` | `happens_` / `starts_` / `ends_during` | Racional Experimental |
| --- | --- | --- | --- | --- | --- | --- |
| **`W_uniform`** *(controle)* | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | Sem atenuação; prova se ponderar realmente supera tratar todas as arestas como equivalentes |
| **`W_compressed_05`** *(escala $\ge 0{,}5$)* | 1,00 | 0,90 | 0,75 | 0,65 | 0,50 | Espectro positivo comprimido acima do ponto central $0{,}5$ (protege relações fracas contra corte em *thresholds* intermediários do F-max) |
| **`W_wide`** *(espectro amplo)* | 1,00 | 0,85 | 0,50 | 0,40 | 0,25 | Separação acentuada entre colocalização forte, modulação intermediária e co-ocorrência temporal fraca |
| **`W_conservative`** *(alta atenuação)* | 1,00 | 0,60 | 0,30 | 0,20 | 0,10 | Regularização suave voltada a pós-processamento (minimiza risco de falsos positivos sobre um $P^{(1)}$ já calibrado) |
| **`W_spatial_only`** *(ablação)* | 1,00 | $\{0{,}25,\, 0{,}50,\, 0{,}75,\, 0{,}90,\, 1{,}00\}$ | 0,00 | 0,00 | 0,00 | Varredura unidimensional apenas sobre `occurs_in` |

**Protocolo Complementar de Sensibilidade e Otimização de Pesos:**

1. **Ablação *Leave-One-Family-In*:** testar isoladamente (a) apenas `occurs_in`, (b) apenas `regulates*`, e (c) apenas `*_during`, variando o peso da família em $\{0{,}10,\, 0{,}25,\, 0{,}50,\, 0{,}75,\, 0{,}90,\, 1{,}00\}$.
2. **Varredura do Fator de Mistura $\gamma$:** cruzar os melhores perfis com $\gamma \in \{0{,}05,\, 0{,}10,\, 0{,}25,\, 0{,}50,\, 1{,}00\}$ (inspirado no comportamento ótimo de `--lr 0.1` no `step_c6.py`).
3. **Busca Otimizada em Validação (OOF) — `W_opt`:** otimizar o vetor contínuo $(w_{\text{occ}}, w_{\text{reg}}, w_{\text{neg}}, w_{\text{tmp}}, \gamma)$ via *Random Search* ou *Optuna* estritamente sobre predições de validação (*Out-of-Fold*) e avaliar a combinação vencedora **uma única vez** no conjunto de teste, evitando *overfitting* de pós-processamento.

---

### 6.4. HP4 — Integração DeepLoc $\rightarrow$ GO-CC (`uniprotkb_sl2go`)

O projeto já dispõe de preditores dedicados de localização subcelular (`DEEPLOC`) treinados sobre os mesmos embeddings proteicos com alto desempenho (~72,8% no *Sort Score*). Como a subontologia `CC` ainda apresenta forte dependência estrutural (saltou de `18,186` em `raw` para `58,181` em `pure_minmax_triple`), ancorar `CC` nas predições do DeepLoc é uma via promissora de ganho complementar.

* **Tabela de mapeamento oficial:** `[https://current.geneontology.org/ontology/external2go/uniprotkb_sl2go](https://current.geneontology.org/ontology/external2go/uniprotkb_sl2go)` (mapeia termos `UniProtKB-SubCell:SL-xxxx` $\rightarrow$ `GO:xxxxxxx` em `CC`).

Não existe uma tabela oficial "DeepLoc-para-GO-CC" publicada pelos autores do DeepLoc, mas existe um **mapeamento oficial e direto via UniProt**: como as classes do DeepLoc são extraídas do vocabulário controlado de localização subcelular do UniProtKB/Swiss-Prot (`subcell.txt`, códigos `SL-xxxx`), basta conectar esse vocabulário à tabela oficial **`uniprotkb_sl2go`**, mantida pelo consórcio Gene Ontology / EBI-GOA (`GO_REF:0000044`).

> **Nota sobre o formato do dataset:** O conjunto principal do DeepLoc 2.0 (Swiss-Prot) contém **28.303 proteínas** (cerca de 30 mil somando o teste independente do HPA) distribuídas em **10 compartimentos** + a flag binária `Membrane`. Já o DeepLoc 2.1 acrescenta **4 classes de associação à membrana** (*Transmembrane*, *Peripheral*, *Lipid-anchored* e *Soluble*), totalizando até **15 colunas binárias** quando combinadas.

### Mapeamento de referência (DeepLoc → UniProt SL → GO-CC)

| Classe DeepLoc | Código UniProt SL | Termo(s) GO-CC raiz equivalentes | Observação de equivalência |
| --- | --- | --- | --- |
| **Cytoplasm** | `SL-0086` | `GO:0005737` (*cytoplasm*) | **Atenção:** no DeepLoc cobre citosol + citoesqueleto (`GO:0005856`); no GO-CC, `GO:0005737` inclui organelas via propagação. |
| **Nucleus** | `SL-0191` | `GO:0005634` (*nucleus*) | Equivalência direta (1-para-1 no termo raiz). |
| **Extracellular** | `SL-0243` (*Secreted*) | `GO:0005576` (*extracellular region*) / `GO:0005615` (*extracellular space*) | `GO:0005576` é o termo mais abrangente e usual em mapeamentos. |
| **Cell membrane** | `SL-0039` | `GO:0005886` (*plasma membrane*) | Equivalência direta. |
| **Mitochondrion** | `SL-0173` | `GO:0005739` (*mitochondrion*) | Equivalência direta. |
| **Plastid** | `SL-0209` | `GO:0009536` (*plastid*) | Inclui *chloroplast* (`GO:0009507`) como subclasse. |
| **Endoplasmic reticulum** | `SL-0095` | `GO:0005783` (*endoplasmic reticulum*) | Equivalência direta. |
| **Lysosome/Vacuole** | `SL-0158` + `SL-0272` | `GO:0005764` (*lysosome*) + `GO:0005773` (*vacuole*) | Classe composta: exige a união dos dois termos no GO-CC. |
| **Golgi apparatus** | `SL-0132` | `GO:0005794` (*Golgi apparatus*) | Equivalência direta. |
| **Peroxisome** | `SL-0204` | `GO:0005777` (*peroxisome*) | Equivalência direta. |
| **Membrane** *(flag)* | `SL-0162` | `GO:0016020` (*membrane*) | Equivalência direta para associação genérica à membrana. |
| **Transmembrane** *(2.1)* | Keyword `KW-0812` | *Sem equivalente fino ativo* (`GO:0016020`) | Os antigos `GO:0016021` (*integral component of membrane*) e `GO:0089717` foram mesclados/substituídos por `GO:0016020`. |
| **Peripheral** *(2.1)* | `SL-9903` | `GO:0019898` (*extrinsic component of membrane*) / `GO:0016020` | Cobertura parcial e em desuso progressivo no GO-CC. |
| **Lipid-anchored** *(2.1)* | `SL-9901` / `SL-9902` | *Sem equivalente único* (`GO:0016020`) | No GO-CC não há um termo único que capture todos os âncoras lipídicos de forma limpa. |
| **Soluble** *(2.1)* | *Ausência de anotação de membrana* | *Sem termo equivalente* | Definido por negação no DeepLoc (não há termo positivo correspondente em GO-CC). |

### Recursos prontos para construir ou validar o mapeamento

* **`uniprotkb_sl2go` (EBI / Gene Ontology):** Arquivo oficial de tradução entre todos os códigos `UniProtKB-SubCell:SL-xxxx` e seus termos GO-CC (`[http://current.geneontology.org/ontology/external2go/uniprotkb_sl2go](http://current.geneontology.org/ontology/external2go/uniprotkb_sl2go)`). É a própria tabela que o pipeline GOA (`GO_REF:0000044`) usa para gerar anotações `IEA` de GO-CC a partir do UniProt.
* **Tabela Suplementar S2 do DeepLoc 2.0 + `subcell.txt`:** O artigo do DeepLoc 2.0 lista exatamente quais sublocalizações do `subcell.txt` (do UniProt) foram agregadas em cada uma das 10 classes. Cruzando essa lista com o `uniprotkb_sl2go`, você recupera todos os termos GO-CC específicos (filhos) correspondentes a cada classe.

### Pontos críticos ao comparar ou converter entre os dois

1. **Vazamento semântico em `Cytoplasm` (`GO:0005737`):** Pela hierarquia do GO-CC, organelas como mitocôndria, RE e Golgi são partes do citoplasma. Se você propagar anotações GO-CC até a raiz, quase toda proteína de organela citoplasmática receberá `GO:0005737`, o que diverge da classe *Cytoplasm* do DeepLoc (que isola citosol e citoesqueleto).
2. **Perda de granularidade em topologia de membrana:** Como o Gene Ontology consolidou termos de topologia (como `GO:0016021`) em `GO:0016020` (*membrane*), os 10 compartimentos do DeepLoc mapeiam bem para GO-CC, mas as 4 classes de associação à membrana do DeepLoc 2.1 não têm correspondência limpa no GO-CC atual.
3. **Circularidade de evidências (`IEA`):** Grande parte das anotações GO-CC no UniProt provém exatamente de `GO_REF:0000044` (tradução automática de `SL-xxxx`). Se a intenção for usar o DeepLoc como benchmark externo para um classificador de GO-CC, vale filtrar anotações `IEA` derivadas de `GO_REF:0000044` para evitar vazamento entre fontes.

#### Etapa Preparatória: Ponte Semântica e Calibração

1. **Resolução `Classe DeepLoc -> SL-xxxx -> GO-CC`:**
* Construir tabela auditável ligando cada coluna de saída do modelo `DEEPLOC` ao(s) respectivo(s) `SL-xxxx` e termo(s) `GO-CC`.
* **Casos 1:N (ex.: *Lysosome/Vacuole*):** decidir explicitamente entre mapear para o ancestral comum mais específico em `CC` (mais seguro contra falsos positivos) ou distribuir para ambos os filhos com peso reduzido.
* **Casos N:1:** quando múltiplas classes DeepLoc apontam para o mesmo `GO-CC`, agregar via `max` (união *fuzzy*) ou `1 - prod(1 - p)` (união probabilística independente).


2. **Alinhamento de Escala (Calibração):**
* Comparar a distribuição das probabilidades de $P_{\text{DL}}$ com $P_{\text{CC}}^{(1)}$ nos nós mapeados (média, mediana, quantis). Como `DEEPLOC` possui número reduzido de classes densas e `GO-CC` é esparso/multi-label, um desajuste de escala pode dominar o *blend*. Testar: (i) probabilidades brutas do DeepLoc, e (ii) calibração simples por temperatura ou regressão isotônica ajustada em OOF.



#### Modos de Integração no Grafo GO-CC (Nós Virtuais)

Cada classe DeepLoc $D_j$ é tratada como um **nó auxiliar externo** conectado ao termo `GO-CC` correspondente $C_i$ por uma aresta ponderada $D_j \xrightarrow{w_{\text{dl}}} C_i$:

* **Modo `dl_boost_up` (Reforço *Bottom-Up* Seguro):**
Apenas eleva termos `CC` suportados pelo DeepLoc, sem penalizar ausências:

$$P_{\text{CC}}^{(2)}(C) = \max\!\left(P_{\text{CC}}^{(1)}(C),\; \max_{D \to C}\bigl(w_{\text{dl}} \cdot P_{\text{DL}}(D)\bigr)\right)$$



Seguido de `max_up` (ou `pure_minmax_triple`) sobre `is_a`/`part_of` em `CC` para propagar o reforço aos ancestrais.
* **Modo `dl_blend_reprop` (*Blend* nos Nós-Âncora + Re-Propagação):**
Mistura linearmente $P_{\text{CC}}^{(1)}$ e $P_{\text{DL}}$ apenas nos nós `CC` com mapeamento direto e, em seguida, re-executa `pure_minmax_triple` em `CC`:

$$P_{\text{CC}}^{\text{anchor}}(C) = (1 - \lambda_{\text{dl}})\,P_{\text{CC}}^{(1)}(C) + \lambda_{\text{dl}}\,P_{\text{DL}}(D)$$



*(Vantagem: permite tanto reforçar compartimentos prováveis quanto reduzir compartimentos improváveis de forma proporcional a $\lambda_{\text{dl}}$.)*
* **Modo `dl_bidir_cap` (Reforço + Poda *Top-Down* por Exclusão Compartimental):**
Usa $P_{\text{DL}}(D)$ tanto para reforço *bottom-up* ($w_{\text{dl}}^{\text{up}}$) quanto como teto *top-down* relaxado ($c_{\text{down}} = 1 - w_{\text{dl}}^{\text{down}}(1 - P_{\text{DL}}(D))$) sobre toda a subárvore de `CC` abaixo de $C$, suprimindo falsos positivos em compartimentos descartados pelo DeepLoc (ex.: suprimir termos mitocondriais quando $P_{\text{DL}}(\text{Mito}) \approx 0$).
* **Varredura de Pesos para HP4:** testar $w_{\text{dl}},\, \lambda_{\text{dl}} \in \{0{,}05,\, 0{,}10,\, 0{,}25,\, 0{,}50,\, 0{,}75,\, 0{,}90,\, 1{,}00\}$.

#### Sinergia Combinada: HP1 + HP2 + HP4 (Efeito Cascata `DeepLoc -> CC <-> BP/MF`)

Após validar individualmente HP1, HP2 e HP4, executar o experimento integrativo completo:

1. Ancorar `CC` com DeepLoc (**HP4** $\rightarrow$ $P_{\text{CC}}^{\text{dl}}$);
2. Aplicar regularização multi-relacional ponderada sobre o grafo `go.obo` completo (**HP1 + HP2**), permitindo que a localização mais precisa em `CC` ajude a regularizar termos de `BP` e `MF` ligados por `occurs_in` (via teto relaxado *top-down* ou *blend*);
3. Executar re-projeção final intra-ontologia (**Estágio 3**) e comparar `AllGO_Mean`, `MF`, `BP` e `CC`.

---

### 6.5. Matriz Consolidada de Experimentos (Catálogo Canônico — Estágio 2)

| ID Canônico | Hipótese | Grafo / Relações | Perfis de Peso / Parâmetros | Operador & Direção | Estágio 3 (TPR) |
| --- | --- | --- | --- | --- | --- |
| `s1_baseline` | Controle | `go-basic` (`is_a`, `part_of`) | $w = 1{,}0$ | `pure_minmax_triple` | — |
| `hp1_cross_core` | HP1 | `go.obo` (`is_a`, `part_of` inter-aspecto) | $w = 1{,}0$ | `pure_minmax_triple` (direto e Estágio 2) | Opcional |
| `hp1_occurs_unif` | HP1 | `go.obo` + `occurs_in` | `W_uniform` ($1{,}0$), $\gamma \in \{0{,}1,\, 0{,}25,\, 0{,}5,\, 1{,}0\}$ | `max_up` e bidirecional | Sim / Não |
| `hp2_ablation_fam` | HP2 | `go.obo` (1 família adicional por vez) | $w_f \in \{0{,}10..1{,}00\}$, $\gamma \in \{0{,}10,\, 0{,}25,\, 0{,}50,\, 1{,}00\}$ | `weighted_max_up` (1-salto vs. cascata) | Sim / Não |
| `hp2_weight_grid` | HP2 | `go.obo` (todas as válidas, sem `has_part`) | `W_uniform`, `W_compressed_05`, `W_wide`, `W_conservative` | `weighted_max_up` + `weighted_min_down` assimétrico | Sim / Não |
| `hp2_oof_opt` | HP2 | `go.obo` (famílias com ganho em `hp2_ablation_fam`) | `W_opt` otimizado em OOF | Melhor operador de `hp2_weight_grid` | Sim / Não |
| `hp4_dl_boost` | HP4 | `go-basic` (CC) + `uniprotkb_sl2go` | $w_{\text{dl}} \in \{0{,}10..1{,}00\}$ | `dl_boost_up` | Sim |
| `hp4_dl_blend` | HP4 | `go-basic` (CC) + `uniprotkb_sl2go` | $\lambda_{\text{dl}} \in \{0{,}05..0{,}75\}$ (com e sem calibração) | `dl_blend_reprop` | Sim |
| `hp4_dl_bidir` | HP4 | `go-basic` (CC) + `uniprotkb_sl2go` | $(w_{\text{dl}}^{\text{up}}, w_{\text{dl}}^{\text{down}})$ em grid | `dl_bidir_cap` | Sim |
| `hp123_full_integ` | HP1+2+3 | `go.obo` + `uniprotkb_sl2go` | Melhores configs de HP2 + HP4 | Cascata `DeepLoc -> CC -> go.obo -> Estágio 3` | Sim |

---

### 6.6. Critérios de Decisão e Salvaguardas Experimentais

1. **Métrica Primária e Estratificação:** Um experimento só é aceito se superar o *baseline* `pure_minmax_triple` (`AllGO_Mean = 59,566`) sem degradar severamente nenhuma subontologia isolada (`MF_all`, `BP_all`, `CC_all`) nem colapsar a cauda de termos raros (`AllGO_all` vs. `AllGO_min50` / `AllGO_min70`).
2. **Controle de Violação Topológica (`GO_TPR_Viol_Pct`):** Registrar a taxa de violação da *True Path Rule* (avaliada estritamente sobre `is_a` + `part_of` intra-ontologia) antes e depois do Estágio 3, garantindo que eventuais ganhos de `F-max` não venham acompanhados de degradação estrutural severa.
3. **Prevenção de Vazamento na Escolha de Pesos:** Qualquer ajuste fino de pesos relacionais (`W_opt`), fator $\gamma$ ou calibração do DeepLoc deve ser selecionado exclusivamente por validação cruzada (*Out-of-Fold*), reservando o conjunto de teste apenas para a avaliação final comparativa das configurações congeladas.
4. **Registro de Impacto por Subontologia:** Para HP1 e HP2, acompanhar explicitamente se ganhos em `CC` (via `occurs_in`) ou `BP` (via `MF part_of BP` / `regulates`) compensam eventuais perdas de precisão na ontologia de origem.

### 6.7. Amostragem de categorias para minimizar tempo de processamento e memória

Testar muitas regularizações diferentes usando todas as categorias GO preditas pode levar levar a tempos de processamento muito grandes. Analisar o Overall Score de cada categoria modelada, no modo raw. Então, rankear elas. Selecionar top 1200 MF, top 1800 BP e top 700 CC. Permanecer incluir categorias pai dessas, o que com certeza vai expandir o conjunto um pouco.

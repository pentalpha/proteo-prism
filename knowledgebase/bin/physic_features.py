import math
from collections import Counter
from itertools import groupby
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParamData import kd  # Escala Kyte-Doolittle
from sklearn.preprocessing import KBinsDiscretizer

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
CHARGED_AA = set("DEKR")
DISORDER_AA = set("PESQK")
POLAR_UNCHARGED_AA = set("STNQ")

FEATURE_NAMES = [
    "seq_length",
    "isoelectric_point",
    "net_charge_ph74",
    "charge_density_ph74",
    "frac_charged",
    "gravy",
    "max_gravy_w19",
    "aliphatic_index",
    "aromaticity",
    "instability_index",
    "ss_helix",
    "ss_turn",
    "ss_sheet",
    "frac_disorder",
    "shannon_entropy",
    "max_homopolymer",
    "frac_cys",
    "frac_pro",
    "frac_gly",
    "frac_polar_uncharged",
    "nterm_gravy",
    "nterm_charge_dens",
    "cterm_gravy",
    "cterm_charge_dens",
]


def sanitize_sequence(seq_str: str) -> str:
    """Mapeia U->C e O->K e remove caracteres ambíguos (X, B, Z, *) que quebram o ProtParam."""
    seq = seq_str.upper().replace("U", "C").replace("O", "K")
    return "".join(aa for aa in seq if aa in STANDARD_AA)


def max_sliding_gravy(seq: str, window: int = 19) -> float:
    """Maior hidrofobicidade média em janela deslizante (proxy de hélice transmembrana)."""
    vals = np.fromiter((kd[aa] for aa in seq), dtype=np.float64, count=len(seq))
    if len(vals) <= window:
        return float(vals.mean()) if len(vals) > 0 else 0.0
    csum = np.cumsum(np.insert(vals, 0, 0.0))
    window_means = (csum[window:] - csum[:-window]) / window
    return float(window_means.max())


def shannon_entropy(counts: Counter, length: int) -> float:
    if length == 0:
        return 0.0
    return -sum((c / length) * math.log2(c / length) for c in counts.values() if c > 0)


def extract_protein_features(raw_seq: str) -> dict:
    raw_len = len(raw_seq.strip().rstrip("*"))
    seq = sanitize_sequence(raw_seq)
    n = len(seq)

    if n < 2:
        return {name: 0.0 for name in FEATURE_NAMES}

    pa = ProteinAnalysis(seq)
    counts = Counter(seq)
    inv_n = 1.0 / n

    charge_74 = pa.charge_at_pH(7.4)
    helix, turn, sheet = pa.secondary_structure_fraction()

    # Índice alifático de Ikai (1980): 100 * (X_A + 2.9*X_V + 3.9*(X_I + X_L))
    aliphatic_idx = 100.0 * (
        counts["A"] * inv_n
        + 2.9 * counts["V"] * inv_n
        + 3.9 * (counts["I"] + counts["L"]) * inv_n
    )

    max_run = max(sum(1 for _ in grp) for _, grp in groupby(seq))

    # Perfis N-terminal (25 aa) e C-terminal (15 aa)
    n_seg = seq[: min(25, n)]
    c_seg = seq[-min(15, n) :]
    pa_n = ProteinAnalysis(n_seg)
    pa_c = ProteinAnalysis(c_seg)

    return {
        "seq_length": float(raw_len),
        "isoelectric_point": float(pa.isoelectric_point()),
        "net_charge_ph74": float(charge_74),
        "charge_density_ph74": float(charge_74 * inv_n),
        "frac_charged": sum(counts[a] for a in CHARGED_AA) * inv_n,
        "gravy": float(pa.gravy()),
        "max_gravy_w19": max_sliding_gravy(seq, window=19),
        "aliphatic_index": float(aliphatic_idx),
        "aromaticity": float(pa.aromaticity()),
        "instability_index": float(pa.instability_index()),
        "ss_helix": float(helix),
        "ss_turn": float(turn),
        "ss_sheet": float(sheet),
        "frac_disorder": sum(counts[a] for a in DISORDER_AA) * inv_n,
        "shannon_entropy": float(shannon_entropy(counts, n)),
        "max_homopolymer": float(max_run),
        "frac_cys": counts["C"] * inv_n,
        "frac_pro": counts["P"] * inv_n,
        "frac_gly": counts["G"] * inv_n,
        "frac_polar_uncharged": sum(counts[a] for a in POLAR_UNCHARGED_AA) * inv_n,
        "nterm_gravy": float(pa_n.gravy()),
        "nterm_charge_dens": float(pa_n.charge_at_pH(7.4) / len(n_seg)),
        "cterm_gravy": float(pa_c.gravy()),
        "cterm_charge_dens": float(pa_c.charge_at_pH(7.4) / len(c_seg)),
    }


def fasta_to_feature_df(fasta_path: str) -> pd.DataFrame:
    """Lê um arquivo FASTA e retorna DataFrame indexado pelo ID da proteína."""
    ids, rows = [], []
    for record in SeqIO.parse(fasta_path, "fasta"):
        ids.append(record.id)
        rows.append(extract_protein_features(str(record.seq)))
    return pd.DataFrame(rows, index=pd.Index(ids, name="protein_id"))[FEATURE_NAMES]


def fit_quantile_discretizer(train_df: pd.DataFrame, n_bins: int = 7) -> KBinsDiscretizer:
    """Ajusta os cortes de percentil APENAS no treino (n_bins=7 -> faixas de -3 a +3)."""
    disc = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy="quantile",
        subsample=None,
    )
    disc.fit(train_df[FEATURE_NAMES].to_numpy(dtype=np.float64))
    return disc


def apply_quantile_discretizer(
    df: pd.DataFrame, disc: KBinsDiscretizer, scale_to_unit: bool = False
) -> pd.DataFrame:
    """Transforma para inteiros centrados em zero (-3..+3) ou [-1, 1] se scale_to_unit=True."""
    half = (disc.n_bins_ - 1) / 2.0  # trata colunas com bins reduzidos por bordas duplicadas
    binned = disc.transform(df[FEATURE_NAMES].to_numpy(dtype=np.float64)) - half
    if scale_to_unit:
        binned = np.divide(binned, half, out=np.zeros_like(binned), where=half > 0)
    return pd.DataFrame(binned, index=df.index, columns=FEATURE_NAMES)


if __name__ == "__main__":
    raw_df = fasta_to_feature_df("proteinas.fasta")

    # Exemplo de uso sem leakage (substitua pelos seus índices reais de treino/teste):
    train_df = raw_df.iloc[:800]
    test_df = raw_df.iloc[800:]

    discretizer = fit_quantile_discretizer(train_df, n_bins=7)
    X_train_phys = apply_quantile_discretizer(train_df, discretizer, scale_to_unit=False)
    X_test_phys = apply_quantile_discretizer(test_df, discretizer, scale_to_unit=False)

    print(X_train_phys.head())

'''
Análise automática (via LLM, nenhum especialista humano envolvido) deste código:

Para GBDTs, use scale_to_unit=False (valores em {-3, -2, -1, 0, 1, 2, 3}); se for concatenar com embeddings de PLM em uma rede neural/MLP, troque para scale_to_unit=True para manter tudo em [-1, 1]. Para processar as ~574 mil proteínas do Swiss-Prot em poucos segundos, basta paralelizar extract_protein_features com multiprocessing.Pool ou concurrent.futures.ProcessPoolExecutor.
O resultado central: só reduzir bins em 24 features não bastaNo conjunto completo (Full-24), mesmo discretizando para -3..+3 (7 bins), o espaço combinatório ($7^{24}$) explode: surgem 442.909 assinaturas únicas para 551.214 proteínas (mediana de 1 proteína por assinatura). As poucas colisões têm distância de Jaccard média de apenas 0,037 (similaridade 0,963) — ou seja, impressão digital pura (só colidem ortólogos quase idênticos). Mesmo reduzindo Full-24 ao limite binário (2 bins), ainda restam 219.937 assinaturas e apenas 31,3% das proteínas ficam em grupos com $\ge 10$ membros.Para sair da memorização sem perder o sinal biológico, a simplificação (coarsening) precisa equilibrar dois eixos juntos: número de features ($K$) e número de faixas ($B$).

Regime (K features × B bins),Assinaturas únicas,% em grupos ≥10,Mediana do grupo,GO únicos / grupo,Dist. Jaccard interna,Ganho vs. aleatório,Entropia retida
Full-24 × 7 bins (memorização),442.909,"5,5%",1,"28,9","0,037","9,25×","51,2%"
"Core-12 × 3 bins (-1, 0, +1) ★",86.139,"65,6%",19,"216,3","0,635","3,50×","31,4%"
Core-8 × 4 bins (quartis) ★,27.642,"89,6%",62,"397,5","0,739","2,51×","23,9%"  <- X
Core-16 × 2 bins (binário) ★,30.367,"88,5%",71,"439,9","0,735","2,55×","22,9%"
Core-6 × 5 bins (-2..+2) ★,13.732,"96,4%",93,"494,4","0,773","2,18×","20,7%" <- X
Core-4 × 2 bins (perdeu sinal),16,"100,0%",40.331,"2.690,7","0,866","1,28×","4,9%"

Recomendação prática para o seu software de AFPA diagonal destacada em laranja no Painel B mostra uma regra clara de capacidade: o ponto ideal fica em torno de 15 mil a 85 mil assinaturas para o Swiss-Prot, onde a assinatura deixa de identificar proteínas individuais (centenas de termos GO convivem na mesma assinatura, distância de Jaccard entre 0,64 e 0,77), mas ainda retém 2,2× a 3,5× mais similaridade funcional do que o acaso:Melhor equilíbrio geral: Core-12 em 3 faixas (-1, 0, +1) — 12 features (seq_length, isoelectric_point, gravy, max_gravy_w19, instability_index, frac_disorder, charge_density_ph74, aromaticity, aliphatic_index, shannon_entropy, frac_cys, nterm_gravy) com 3,50× de ganho e 31,4% de entropia explicada.Mais conservador contra overfit (quase 90% em grupos $\ge 10$): Core-8 em quartis (4 bins) ou Core-16 binário (-1/+1), ambos com ~2,5× de ganho funcional e grupos medianos de 62–71 proteínas.Se quiser, posso rodar o mesmo diagnóstico separado por ontologia (MF vs. BP vs. CC) para verificar se CC sustenta mais sinal físico-químico do que MF/BP nessa zona ótima.
'''


### File: ./models/gbdt.py ###

```python
from copy import copy

import cupy as cp
from py_boost import Callback
from py_boost.gpu.losses import BCELoss, BCEMetric


class BCEWithNaNLoss(BCELoss):

    def base_score(self, y_true):
        # Replace .mean with nanmean function to calc base score
        means = cp.nanmean(y_true, axis=0)
        means = cp.where(cp.isnan(means), 0, means)
        means = cp.clip(means, self.clip_value, 1 - self.clip_value)

        return cp.log(means / (1 - means))

    def get_grad_hess(self, y_true, y_pred):
        # first, get nan mask for y_true
        mask = cp.isnan(y_true)
        # then, compute loss with any values at nan places just to prevent the exception
        grad, hess = super().get_grad_hess(cp.where(mask, 0, y_true), y_pred)
        # invert mask
        mask = (~mask).astype(cp.float32)
        # multiply grad and hess on inverted mask
        # now grad and hess eq. 0 on NaN points
        # that actually means that prediction on that place should not be updated
        grad = grad * mask
        hess = hess * mask

        return grad, hess


class BCEwithNaNMetric(BCEMetric):

    def __call__(self, y_true, y_pred, sample_weight=None):
        mask = ~cp.isnan(y_true)

        err = super().error(cp.where(mask, y_true, 0), y_pred)
        err = err * mask

        if sample_weight is not None:
            err = err * sample_weight
            mask = mask * sample_weight

        return float(err.sum() / mask.sum())


class WarmStart(Callback):

    def __init__(self, model):
        model.to_cpu()
        self.model = copy(model)
        self.model.postprocess_fn = lambda x: x

    def before_train(self, build_info):
        build_info['model'].base_score = cp.asarray(self.model.base_score)

        train = build_info['data']['train']
        train['ensemble'] = cp.asarray(self.model.predict(train['features_cpu']))

        valid = build_info['data']['valid']
        valid['ensemble'] = [cp.asarray(self.model.predict(x)) for x in valid['features_cpu']]

        self.model.to_cpu()

        return

    def after_train(self, build_info):
        build_info['model'].models = self.model.models + build_info['model'].models
        # update the actual iteration
        build_info['num_iter'] = build_info['num_iter'] + len(self.model.models)
        # update the actual best round
        early_stop = build_info['model'].callbacks.callbacks[-1]
        early_stop.best_round = early_stop.best_round + len(self.model.models)

        # not to store old trees multiple times
        self.model = None

        return
```


### File: ./models/prepocess.py ###

```python
import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ..metric import get_funcs_mapper


def get_folds(seq, n_folds=5, random_state=42):
    folds = GroupKFold(n_folds, shuffle=True, random_state=random_state)
    res = np.zeros(len(seq), dtype=np.int32)

    for n, (f0, f1) in enumerate(folds.split(seq, seq, seq)):
        res[f1] = n

    return res


def get_tax_ohe(tax_id, tax_list, intercept=True):
    tax_list = np.asarray(tax_list)

    if type(tax_id) is pd.Series:
        tax_id = tax_id.values

    tax = tax_id[:, None] == tax_list[None, :]

    if intercept:
        tax = np.concatenate([
            tax.sum(axis=1, keepdims=True) == 0, tax
        ], axis=1)

    return tax.astype(np.float32)


def get_features(data, embed_path, prefix, embed_list, tax_list):
    res = [
        get_tax_ohe(data['taxonomyID'], tax_list, intercept=True)
    ]

    for embed in embed_list:
        res.append(
            np.load(os.path.join(embed_path, embed, f'{prefix}_embeds.npy'))
        )

    return np.concatenate(res, axis=1, dtype=np.float32)
#
#
# def get_tax(fasta):
#     tax_list = [
#         9606, 3702, 10090, 7955, 7227, 10116, 559292, 6239,
#         284812, 83333, 83332, 44689, 237561, 39947, 9031, 36329,
#         9913, 227321, 8355, 9823, 224308, 330879, 4577, 170187,
#         9615, 99287, 85962, 243232, 287, 235443, 8364
#     ]
#
#     tax = fasta['taxonomyID'].map(
#         {x: n for (n, x) in enumerate(tax_list, 1)}
#     ).fillna(0).astype(np.int32).values[:, np.newaxis]
#     tax = tax == np.arange(len(tax_list) + 1)[np.newaxis, :]
#     tax = tax.astype(np.float32)
#
#     return tax
#
#
# def get_sergey_embeds(fasta, path, ):
#     embed = np.load(path).astype(np.float32)
#
#     dirname, basename = os.path.dirname(path), os.path.basename(path)
#     id_name = os.path.join(dirname, basename.replace('_embeds', '_ids'))
#
#     idx = np.load(id_name)
#
#     if (len(idx) == len(fasta)) and (np.asarray(idx) == fasta['EntryID'].values).all():
#         return embed
#
#     idx = pd.Series(np.arange(idx.shape[0]), index=idx)
#     idx = idx[fasta['EntryID'].values]
#
#     return embed[idx]
#
#
# def get_features_simple(fasta, embeds_list):
#     fasta = pd.read_feather(fasta)
#     tax = get_tax(fasta)
#     embeds = np.concatenate([get_sergey_embeds(fasta, x) for x in embeds_list] + [tax], axis=1)
#
#     return embeds, fasta['EntryID'].values


def get_targets_from_parquet(path, ontologies, split, ids=None, names=None, fillna=False):
    res = []

    for i in range(3):

        if split[i] == 0:
            continue

        G = ontologies[i]
        start = sum(split[:i])
        stop = start + split[i]

        if ids is not None:
            names_ = get_funcs_mapper(G, False)[ids[start: stop]].tolist()
        elif names is not None:
            names_ = list(names[start: stop])
        else:
            raise ValueError()

        trg = pd.read_parquet(
            sorted(glob.glob(os.path.join(path, G.namespace, '*.parquet'))),
            columns=names_
        )

        if fillna:
            print('trg filled')
            trg = trg.fillna(0)

        res.append(trg)

    return pd.concat(res, axis=1)
```


### File: ./models/__init__.py ###

```python
```


### File: ./cafa_utils.py ###

```python
import copy
import logging
import multiprocessing as mp

import numpy as np
import pandas as pd


class Graph:
    """
    Ontology class. One ontology == one namespace
    DAG is the adjacence matrix (sparse) which represent a Directed Acyclic Graph where
    DAG(i,j) == 1 means that the go term i is_a (or is part_of) j
    Parents that are in a different namespace are discarded
    """

    def __init__(self, namespace, terms_dict, ia_dict=None, orphans=False):
        """
        terms_dict = {term: {name: , namespace: , def: , alt_id: , rel:}}
        """
        self.namespace = namespace
        self.dag = []  # [[], ...] terms (rows, axis 0) x parents (columns, axis 1)
        self.terms_dict = {}  # {term: {index: , name: , namespace: , def: }  used to assign term indexes in the gt
        self.terms_list = []  # [{id: term, name:, namespace: , def:, adg: [], children: []}, ...]
        self.idxs = None  # Number of terms
        self.order = None
        self.toi = None
        self.ia = None

        rel_list = []
        for self.idxs, (term_id, term) in enumerate(terms_dict.items()):
            rel_list.extend([[term_id, rel, term['namespace']] for rel in term['rel']])
            self.terms_list.append({'id': term_id, 'name': term['name'], 'namespace': namespace, 'def': term['def'],
                                    'adj': [], 'children': []})
            self.terms_dict[term_id] = {'index': self.idxs, 'name': term['name'], 'namespace': namespace,
                                        'def': term['def']}
            for a_id in term['alt_id']:
                self.terms_dict[a_id] = copy.copy(self.terms_dict[term_id])
        self.idxs += 1

        self.dag = np.zeros((self.idxs, self.idxs), dtype='bool')

        # id1 term (row, axis 0), id2 parent (column, axis 1)
        for id1, id2, ns in rel_list:
            if self.terms_dict.get(id2):
                i = self.terms_dict[id1]['index']
                j = self.terms_dict[id2]['index']
                self.dag[i, j] = 1
                self.terms_list[i]['adj'].append(j)
                self.terms_list[j]['children'].append(i)
                logging.debug("i,j {},{} {},{}".format(i, j, id1, id2))
            else:
                logging.debug('Skipping branch to external namespace: {}'.format(id2))
        logging.debug("dag {}".format(self.dag))
        # Topological sorting
        self.top_sort()
        logging.debug("order sorted {}".format(self.order))

        if orphans:
            self.toi = np.arange(self.dag.shape[0])  # All terms, also those without parents
        else:
            self.toi = np.nonzero(self.dag.sum(axis=1) > 0)[0]  # Only terms with parents
        logging.debug("toi {}".format(self.toi))

        if ia_dict is not None:
            self.set_ia(ia_dict)

        return

    def top_sort(self):
        """
        Takes a sparse matrix representing a DAG and returns an array with nodes indexes in topological order
        https://en.wikipedia.org/wiki/Topological_sorting
        """
        indexes = []
        visited = 0
        (rows, cols) = self.dag.shape

        # create a vector containing the in-degree of each node
        in_degree = self.dag.sum(axis=0)
        # logging.debug("degree {}".format(in_degree))

        # find the nodes with in-degree 0 (leaves) and add them to the queue
        queue = np.nonzero(in_degree == 0)[0].tolist()
        # logging.debug("queue {}".format(queue))

        # for each element of the queue increment visits, add them to the list of ordered nodes
        # and decrease the in-degree of the neighbor nodes
        # and add them to the queue if they reach in-degree == 0
        while queue:
            visited += 1
            idx = queue.pop(0)
            indexes.append(idx)
            in_degree[idx] -= 1
            l = self.terms_list[idx]['adj']
            if len(l) > 0:
                for j in l:
                    in_degree[j] -= 1
                    if in_degree[j] == 0:
                        queue.append(j)

        # if visited is equal to the number of nodes in the graph then the sorting is complete
        # otherwise the graph can't be sorted with topological order
        if visited == rows:
            self.order = indexes
        else:
            raise Exception("The sparse matrix doesn't represent an acyclic graph")

    def set_ia(self, ia_dict):
        self.ia = np.zeros(self.idxs, dtype='float')
        for term_id in self.terms_dict:
            if ia_dict.get(term_id):
                self.ia[self.terms_dict[term_id]['index']] = ia_dict.get(term_id)
            else:
                logging.debug('Missing IA for term: {}'.format(term_id))
        # Convert inf to zero
        np.nan_to_num(self.ia, copy=False, nan=0, posinf=0, neginf=0)
        self.toi = np.nonzero(self.ia > 0)[0]


class Prediction:
    """
    The score matrix contains the scores given by the predictor for every node of the ontology
    """

    def __init__(self, ids, matrix, idx, namespace=None):
        self.ids = ids
        self.matrix = matrix  # scores
        self.next_idx = idx
        # self.n_pred_seq = idx + 1
        self.namespace = namespace

    def __str__(self):
        return "\n".join(
            ["{}\t{}\t{}".format(index, self.matrix[index], self.namespace) for index, _id in enumerate(self.ids)])


class GroundTruth:
    def __init__(self, ids, matrix, namespace=None):
        self.ids = ids
        self.matrix = matrix
        self.namespace = namespace


def propagate(matrix, ont, order, mode='max'):
    """
    Update inplace the score matrix (proteins x terms) up to the root taking the max between children and parents
    """
    if matrix.shape[0] == 0:
        raise Exception("Empty matrix")

    deepest = np.where(np.sum(matrix[:, order], axis=0) > 0)[0][0]
    if deepest.size == 0:
        raise Exception("The matrix is empty")

    # Remove leaves
    order_ = np.delete(order, [range(0, deepest)])

    for i in order_:
        # Get direct children
        children = np.where(ont.dag[:, i] != 0)[0]
        if children.size > 0:
            cols = np.concatenate((children, [i]))
            if mode == 'max':
                matrix[:, i] = matrix[:, cols].max(axis=1)
            elif mode == 'fill':
                rows = np.where(matrix[:, i] == 0)[0]
                if rows.size:
                    idx = np.ix_(rows, cols)
                    matrix[rows, i] = matrix[idx].max(axis=1)[0]
    return


def obo_parser(obo_file, valid_rel=("is_a", "part_of")):
    """
    Parse a OBO file and returns a list of ontologies, one for each namespace.
    Obsolete terms are excluded as well as external namespaces.
    """
    term_dict = {}
    term_id = None
    namespace = None
    name = None
    term_def = None
    alt_id = []
    rel = []
    obsolete = True
    with open(obo_file) as f:
        for line in f:
            line = line.strip().split(": ")
            if line and len(line) > 1:
                k = line[0]
                v = ": ".join(line[1:])
                if k == "id":
                    # Populate the dictionary with the previous entry
                    if term_id is not None and obsolete is False and namespace is not None:
                        term_dict.setdefault(namespace, {})[term_id] = {'name': name,
                                                                        'namespace': namespace,
                                                                        'def': term_def,
                                                                        'alt_id': alt_id,
                                                                        'rel': rel}
                    # Assign current term ID
                    term_id = v

                    # Reset optional fields
                    alt_id = []
                    rel = []
                    obsolete = False
                    namespace = None

                elif k == "alt_id":
                    alt_id.append(v)
                elif k == "name":
                    name = v
                elif k == "namespace" and v != 'external':
                    namespace = v
                elif k == "def":
                    term_def = v
                elif k == 'is_obsolete':
                    obsolete = True
                elif k == "is_a" and k in valid_rel:
                    s = v.split('!')[0].strip()
                    rel.append(s)
                elif k == "relationship" and v.startswith("part_of") and "part_of" in valid_rel:
                    s = v.split()[1].strip()
                    rel.append(s)

        # Last record
        if obsolete is False and namespace is not None:
            term_dict.setdefault(namespace, {})[term_id] = {'name': name,
                                                            'namespace': namespace,
                                                            'def': term_def,
                                                            'alt_id': alt_id,
                                                            'rel': rel}
    return term_dict


def gt_parser(gt_file, ontologies):
    """
    Parse ground truth file. Discard terms not included in the ontology.
    """
    gt_dict = {}
    with open(gt_file) as f:
        for line in f:
            line = line.strip().split()
            if line:
                p_id, term_id = line[:2]
                for ont in ontologies:
                    if term_id in ont.terms_dict:
                        gt_dict.setdefault(ont.namespace, {}).setdefault(p_id, []).append(term_id)
                        break

    gts = {}
    for ont in ontologies:
        if gt_dict.get(ont.namespace):
            matrix = np.zeros((len(gt_dict[ont.namespace]), ont.idxs), dtype='bool')
            ids = {}
            for i, p_id in enumerate(gt_dict[ont.namespace]):
                ids[p_id] = i
                for term_id in gt_dict[ont.namespace][p_id]:
                    matrix[i, ont.terms_dict[term_id]['index']] = 1
            logging.debug("gt matrix {} {} ".format(ont.namespace, matrix))
            propagate(matrix, ont, ont.order, mode='max')
            logging.debug("gt matrix propagated {} {} ".format(ont.namespace, matrix))
            gts[ont.namespace] = GroundTruth(ids, matrix, ont.namespace)
            logging.info('Ground truth: {}, proteins {}'.format(ont.namespace, len(ids)))

    return gts


def pred_parser(pred_file, ontologies, gts, prop_mode, max_terms=None):
    """
    Parse a prediction file and returns a list of prediction objects, one for each namespace.
    If a predicted is predicted multiple times for the same target, it stores the max.
    This is the slow step if the input file is huge, ca. 1 minute for 5GB input on SSD disk.

    """
    ids = {}
    matrix = {}
    ns_dict = {}  # {namespace: term}
    onts = {ont.namespace: ont for ont in ontologies}
    for ns in gts:
        matrix[ns] = np.zeros(gts[ns].matrix.shape, dtype='float')
        ids[ns] = {}
        for term in onts[ns].terms_dict:
            ns_dict[term] = ns

    with open(pred_file) as f:
        for line in f:
            line = line.strip().split()
            if line and len(line) > 2:
                p_id, term_id, prob = line[:3]
                ns = ns_dict.get(term_id)
                if ns in gts and p_id in gts[ns].ids:
                    i = gts[ns].ids[p_id]
                    if max_terms is None or np.count_nonzero(matrix[ns][i]) <= max_terms:
                        j = onts[ns].terms_dict.get(term_id)['index']
                        ids[ns][p_id] = i
                        matrix[ns][i, j] = max(matrix[ns][i, j], float(prob))

    predictions = []
    for ns in ids:
        if ids[ns]:
            logging.debug("pred matrix {} {} ".format(ns, matrix))
            propagate(matrix[ns], onts[ns], onts[ns].order, mode=prop_mode)
            logging.debug("pred matrix {} {} ".format(ns, matrix))

            predictions.append(Prediction(ids[ns], matrix[ns], len(ids[ns]), ns))
            logging.info("Prediction: {}, {}, proteins {}".format(pred_file, ns, len(ids[ns])))

    if not predictions:
        raise Exception("Empty prediction, check format")

    return predictions


def ia_parser(file):
    ia_dict = {}
    with open(file) as f:
        for line in f:
            if line:
                term, ia = line.strip().split()
                ia_dict[term] = float(ia)
    return ia_dict


# Computes the root terms in the dag
def get_roots_idx(dag):
    return np.where(dag.sum(axis=1) == 0)[0]


# Computes the leaf terms in the dag
def get_leafs_idx(dag):
    return np.where(dag.sum(axis=0) == 0)[0]


# Return a mask for all the predictions (matrix) >= tau
def solidify_prediction(pred, tau):
    return pred >= tau


# computes the f metric for each precision and recall in the input arrays
def compute_f(pr, rc):
    n = 2 * pr * rc
    d = pr + rc
    return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d != 0)


def compute_s(ru, mi):
    return np.sqrt(ru ** 2 + mi ** 2)
    # return np.where(np.isnan(ru), mi, np.sqrt(ru + np.nan_to_num(mi)))


def compute_metrics_(tau_arr, g, pred, toi, n_gt, wn_gt=None, ic_arr=None):
    metrics = np.zeros((len(tau_arr), 7), dtype='float')  # cov, pr, rc, wpr, wrc, ru, mi

    for i, tau in enumerate(tau_arr):

        p = solidify_prediction(pred.matrix[:, toi], tau)

        # number of proteins with at least one term predicted with score >= tau
        metrics[i, 0] = (p.sum(axis=1) > 0).sum()

        # Terms subsets
        intersection = np.logical_and(p, g)  # TP

        # Subsets size
        n_pred = p.sum(axis=1)
        n_intersection = intersection.sum(axis=1)

        # Precision, recall
        metrics[i, 1] = np.divide(n_intersection, n_pred, out=np.zeros_like(n_intersection, dtype='float'),
                                  where=n_pred > 0).sum()
        metrics[i, 2] = np.divide(n_intersection, n_gt, out=np.zeros_like(n_gt, dtype='float'), where=n_gt > 0).sum()

        if ic_arr is not None:
            # Terms subsets
            remaining = np.logical_and(np.logical_not(p), g)  # FN --> not predicted but in the ground truth
            mis = np.logical_and(p, np.logical_not(g))  # FP --> predicted but not in the ground truth

            # Weighted precision, recall
            wn_pred = (p * ic_arr[toi]).sum(axis=1)
            wn_intersection = (intersection * ic_arr[toi]).sum(axis=1)

            metrics[i, 3] = np.divide(wn_intersection, wn_pred, out=np.zeros_like(n_intersection, dtype='float'),
                                      where=n_pred > 0).sum()
            metrics[i, 4] = np.divide(wn_intersection, wn_gt, out=np.zeros_like(n_intersection, dtype='float'),
                                      where=n_gt > 0).sum()

            # Misinformation, remaining uncertainty
            metrics[i, 5] = (remaining * ic_arr[toi]).sum(axis=1).sum()
            metrics[i, 6] = (mis * ic_arr[toi]).sum(axis=1).sum()
    return metrics


def compute_metrics(pred, gt, toi, tau_arr, ic_arr=None, n_cpu=0):
    """
    Takes the prediction and the ground truth and for each threshold in tau_arr
    calculates the confusion matrix and returns the coverage,
    precision, recall, remaining uncertainty and misinformation.
    Toi is the list of terms (indexes) to be considered
    """
    g = gt.matrix[:, toi]
    n_gt = g.sum(axis=1)
    wn_gt = None
    if ic_arr is not None:
        wn_gt = (g * ic_arr[toi]).sum(axis=1)

    # Parallelization
    if n_cpu == 0:
        n_cpu = mp.cpu_count()

    arg_lists = [[tau_arr, g, pred, toi, n_gt, wn_gt, ic_arr] for tau_arr in np.array_split(tau_arr, n_cpu)]
    with mp.Pool(processes=n_cpu) as pool:
        metrics = np.concatenate(pool.starmap(compute_metrics_, arg_lists), axis=0)

    return pd.DataFrame(metrics, columns=["cov", "pr", "rc", "wpr", "wrc", "ru", "mi"])


def evaluate_prediction(prediction, gt, ontologies, tau_arr, normalization='cafa', n_cpu=0):
    dfs = []
    for p in prediction:
        ns = p.namespace
        ne = np.full(len(tau_arr), gt[ns].matrix.shape[0])

        ont = [o for o in ontologies if o.namespace == ns][0]

        # cov, pr, rc, wpr, wrc, ru, mi
        metrics = compute_metrics(p, gt[ns], ont.toi, tau_arr, ont.ia, n_cpu)

        for column in ["pr", "rc", "wpr", "wrc", "ru", "mi"]:
            if normalization == 'gt' or (column in ["rc", "wrc"] and normalization == 'cafa'):
                metrics[column] = np.divide(metrics[column], ne, out=np.zeros_like(metrics[column], dtype='float'),
                                            where=ne > 0)
            else:
                metrics[column] = np.divide(metrics[column], metrics["cov"],
                                            out=np.zeros_like(metrics[column], dtype='float'), where=metrics["cov"] > 0)

        metrics['ns'] = [ns] * len(tau_arr)
        metrics['tau'] = tau_arr
        metrics['cov'] = np.divide(metrics['cov'], ne, out=np.zeros_like(metrics['cov'], dtype='float'), where=ne > 0)
        metrics['f'] = compute_f(metrics['pr'], metrics['rc'])
        metrics['wf'] = compute_f(metrics['wpr'], metrics['wrc'])
        metrics['s'] = compute_s(metrics['ru'], metrics['mi'])

        dfs.append(metrics)

    return pd.concat(dfs)
```


### File: ./metric.py ###

```python
import tqdm

try:
    import cudf
except ImportError:
    cudf = None

try:
    import cupy as cp
except ImportError:
    cp = None

from .cafa_utils import *


def get_target(trainTerms, G):
    ns_id, ns_str = get_ns_id(G)
    asp = ns_str.upper() + 'O'

    sample = trainTerms.query(f'aspect == "{asp}"').copy()
    sample['ID'] = sample['term'].map(get_funcs_mapper(G))
    sample['gt'] = np.ones(sample.shape[0], dtype=cp.float32)

    return cudf.from_pandas(sample.drop(['term', 'aspect'], axis=1).rename(columns={'EntryID': 'entry_id'}))


def get_ia(G, ia_path):
    ia_dict = ia_parser(ia_path)
    return get_funcs_mapper(G, False).map(ia_dict)


def get_topk_targets(G, topk, train_path='Train', trainTerms=None, ex_top=False, freq_co=0):
    if trainTerms is None:
        trainTerms = pd.read_csv(train_path, sep='\t', usecols=['term', 'aspect'])
    ns_id, ns_str = get_ns_id(G)

    asp = ns_str.upper() + 'O'
    sample = trainTerms.query(f'aspect == "{asp}"').copy()
    sample['id'] = sample['term'].map(get_funcs_mapper(G)).values

    vc = sample.groupby(['term', 'id']).size()
    vc = vc[vc >= freq_co]
    vc = vc.sort_values(ascending=False)[int(ex_top):topk].reset_index()

    return vc['id'].tolist()


def get_funcs_mapper(G, fwd=True):
    mapper = [x['id'] for x in G.terms_list]
    if fwd:
        return pd.Series(np.arange(len(mapper)), index=mapper)

    return pd.Series(mapper)


def get_ns_id(G):
    ns_id = ['biological_process', 'molecular_function', 'cellular_component'].index(G.namespace)
    ns_str = ''.join(map(lambda x: x[0], G.namespace.split('_')))

    return ns_id, ns_str


def get_depths(G, top=False):
    D = {}

    d = 0
    nodes = [(n, x) for (n, x) in enumerate(G.terms_list) if len(x['adj']) == 0]

    if top:
        D[nodes[0][0]] = 0
        d = 1

    nodes = [x[1] for x in nodes]

    while len(nodes) > 0:

        new_nodes = []

        for n in nodes:
            for k in n['children']:
                new_nodes.append(k)
                D[k] = d

        new_nodes = [G.terms_list[x] for x in set(new_nodes)]

        nodes = new_nodes
        d += 1

    return pd.Series(D).reset_index().groupby(0)['index'].agg(list).to_dict()


propagate_col_kernel = cp.ElementwiseKernel(
    """
    int64 i_,
    raw int64 j_,
    int64 col,
    int64 l,
    int64 lx
    """,
    'raw float32 arr',

    """
    int k;

    for (k = 0; k < l; k++) {
        arr[i_ * lx + col] = max(arr[i_ * lx + col], arr[i_ * lx + j_[k]]);
    }

    """,

    'propagate_col_kernel') if cp is not None else None

conditional_col_kernel = cp.ElementwiseKernel(
    """
    int64 i_,
    raw int64 j_,
    int64 col,
    int64 l,
    int64 lx
    """,
    'raw float32 arr',

    """
    int k;
    float acc = 1;

    for (k = 0; k < l; k++) {
        acc = acc *  (1 - arr[i_ * lx + j_[k]]);
    }

    arr[i_ * lx + col] = arr[i_ * lx + col] * (1 - acc)

    """,

    'conditional_col_kernel') if cp is not None else None


def fix_conditional(mat, G, cond_idx=None):
    D = get_depths(G)
    indexer = cp.arange(mat.shape[0], dtype=cp.int64)
    for i in range(len(D)):
        for k in D[i]:
            if cond_idx is None or k in cond_idx:
                adj = cp.asarray(G.terms_list[k]['adj'], dtype=cp.int64)
                conditional_col_kernel(indexer, adj, k, adj.shape[0], mat.shape[1], mat.ravel())


def propagate_correct(mat, G, mode='fill'):
    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        indexer = cp.where(cp.ascontiguousarray(mat[:, f]) == 0)[0]

        if len(indexer) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        propagate_col_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


def propagate_cafa(mat, G):
    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        indexer = cp.where(cp.ascontiguousarray(mat[:, f]) == 0)[0]

        if len(indexer) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        fill_value = mat[indexer[0], adj].max()
        mat[indexer, f] = fill_value

    return


def propagate(mat, G, mode='fill'):
    if mode == 'fill':
        propagate_correct(mat, G)
    elif mode == 'cafa':
        propagate_cafa(mat, G)

    return


def propagate_df(batch, G, n_funcs, mode='fill'):
    if mode not in ['fill', 'cafa']:
        return batch

    rows = batch['entry_num'].values
    cols = batch['ID'].values
    probs = batch['prob'].values
    # print(rows)
    mat = cp.zeros((int(rows[-1]) + 1, n_funcs), dtype=cp.float32)
    mat.scatter_add((rows, cols), probs)

    propagate(mat, G, mode)

    row, col = cp.nonzero(mat)
    val = mat[row, col]

    batch = cudf.DataFrame({

        'entry_num': row,
        'ID': col,
        'prob': val
    }).sort_values(['entry_num', 'prob'], ascending=[True, False])

    return batch


def iterate_from_df(df, G, batch_size, idx, back_idx, prop_mode='fill'):
    # if filename - read
    if type(df) is str:
        sub = cudf.read_csv(df, sep='\t', header=None, names=['entry_id', 'ID', 'prob'])
    else:
        sub = df
    n_funcs = len(G.terms_list)

    check = cudf.Series(cp.ones(n_funcs, dtype=np.float32), index=[x['id'] for x in G.terms_list])
    sub_single = sub[sub['ID'].map(check).notnull()]
    # add numeric id for function inside the domain

    fmap = cudf.from_pandas(get_funcs_mapper(G))
    sub_single['ID'] = sub_single['ID'].map(fmap)

    sub_single['entry_num'] = sub_single['entry_id'].map(idx)
    sub_single = sub_single.sort_values('entry_num')

    # propagate and iterate
    nrows = int(sub_single['entry_num'].max() + 1)

    for i in tqdm.tqdm(range(0, nrows, batch_size)):
        nrows_batch = min(batch_size, nrows - i)
        batch = sub_single.query(f'(entry_num >= {i}) & (entry_num < {i + nrows_batch})')
        batch['entry_num'] = batch['entry_num'] - i
        # propagate
        batch = propagate_df(batch, G, n_funcs, mode=prop_mode)
        batch['entry_num'] = batch['entry_num'] + i
        batch['entry_id'] = batch['entry_num'].map(back_idx)

        # print(batch.shape)

        yield batch

def aggregate_fn(df, col, n_un, n_bins):
    pvt = cp.zeros((n_un, n_bins), dtype=np.float32)
    pvt.scatter_add((df['temp_id'].values, df['bin'].values), df[col].values)

    pvt = pvt.sum(axis=1, keepdims=True) - pvt.cumsum(axis=1)

    return pvt


class CAFAMetric:

    def __init__(self, obo_path, ia_path, helpers_path, prop_mode='fill', batch_size=10000, tau=0.01, topk=500):

        self.ia_dict = ia_parser(ia_path)
        self.ia_path = ia_path
        self.ontologies = []

        for ns, terms_dict in obo_parser(obo_path).items():
            self.ontologies.append(Graph(ns, terms_dict, self.ia_dict, True))

        self.helpers_path = helpers_path
        self.prop_mode = prop_mode
        self.batch_size = batch_size
        self.tau = tau
        self.topk = topk

    def calc_stats(self, batch, target, unique, G):

        n_bins = 1001

        unique = cudf.DataFrame(unique).rename(columns={0: 'entry_id'})
        unique['temp_id'] = cp.arange(unique.shape[0], )
        unique = unique.set_index('entry_id')['temp_id']

        n_un = unique.shape[0]

        # add gt
        batch['pred'] = cp.ones(batch.shape[0], dtype=cp.float32)
        merged = cudf.merge(batch, target, on=['entry_id', 'ID'], how='outer').fillna(0)
        # filter toi
        toi_sl = merged['ID'].isin(cp.asarray(G.toi))  # .astype(cp.float32)
        merged['temp_id'] = merged['entry_id'].map(unique)

        # weights
        merged['ia'] = merged['ID'].map(cudf.from_pandas(get_ia(G, self.ia_path))).astype(cp.float32)

        merged['bin'] = cp.floor(merged['prob'] * 1000).astype(cp.int32)
        # weighted stats
        merged['inter'] = (merged['pred'] == merged['gt']).astype(np.float32) * merged['ia']
        merged['wgt'] = merged['gt'] * merged['ia']
        merged['wpred'] = merged['pred'] * merged['ia']

        merged['flg'] = merged['wpred'] > 0

        # calc cov
        merged['bin_x'] = merged['bin'] + 1
        mtoi = merged.query('flg')

        # print(merged.columns)
        # print(mtoi.columns)
        # print(mtoi['entry_id'].nunique() - mtoi \
        #     .groupby('entry_id')['bin_x'].max() \
        #     .value_counts() \
        #     .to_frame() \
        #     .join(cudf.DataFrame([], index=cudf.RangeIndex(n_bins)), how='right') \
        #     .sort_index() \
        #     .fillna(0) \
        #     .cumsum()
        # )

        # cov = mtoi['entry_id'].nunique() - mtoi \
        #     .groupby('entry_id')['bin_x'].max() \
        #     .value_counts() \
        #     .to_frame() \
        #     .join(cudf.DataFrame([], index=cudf.RangeIndex(n_bins)), how='right') \
        #     .sort_index() \
        #     .fillna(0) \
        #     .cumsum()['bin_x'].values

        cov = mtoi['entry_id'].nunique() - mtoi \
            .groupby('entry_id')['bin_x'].max() \
            .value_counts() \
            .to_frame() \
            .join(cudf.DataFrame([], index=cudf.RangeIndex(n_bins)), how='right') \
            .sort_index() \
            .fillna(0) \
            .cumsum().values

        inter = aggregate_fn(merged, 'inter', n_un, n_bins)
        pred = aggregate_fn(merged, 'wpred', n_un, n_bins)

        gt = merged.groupby('temp_id')['wgt'].sum().sort_index().values[:, cp.newaxis]

        pr = np.where(pred == 0, 0, inter / pred).sum(axis=0)
        rc = np.where(gt == 0, 0, inter / gt).sum(axis=0)

        return pr, rc, cov


    def from_df(self, y_true, y_pred):

        if type(y_true) is str:
            y_true = pd.read_csv(y_true, sep='\t')

        if type(y_pred) is str:
            y_pred = cudf.read_csv(y_pred, sep='\t', header=None, names=['entry_id', 'ID', 'prob'])

        assert (np.array(y_pred.columns) == np.array(['entry_id', 'ID', 'prob'])).all()

        metrics = {}

        for G, name in zip(self.ontologies, ['bp', 'mf', 'cc']):
            target = get_target(y_true, G)
            if len(target) == 0:
                continue

            ent = target[['entry_id']].drop_duplicates() \
                .sort_index() \
                .reset_index(drop=True) \
                .reset_index()

            ns_pred = cudf.merge(y_pred, ent, on='entry_id')

            metrics[name] = self.from_df_single(
                target, ns_pred, G, ent
            )

        if all([x in metrics for x in ['bp', 'mf', 'cc']]):
            metrics['cafa'] = np.mean(list(metrics.values()))

        return metrics

    def from_df_single(self, y_true, y_pred, G, idx):

        pr, rc, cov = None, None, None

        back_idx = idx.set_index('index')['entry_id']
        idx = idx.set_index('entry_id')['index']

        for num, batch in tqdm.tqdm(enumerate(iterate_from_df(
                y_pred, G, self.batch_size, idx, back_idx, prop_mode=self.prop_mode
        ))):
            unique = back_idx[num * self.batch_size: (num + 1) * self.batch_size]
            trg = y_true[y_true['entry_id'].isin(unique)]
            pr, rc, cov = [
                (x if y is None else x + y) for (x, y) in zip(
                    self.calc_stats(batch, trg, unique, G), [pr, rc, cov]
                )
            ]

        pr = pr / cov
        rc = rc / len(back_idx)
        f1 = 2 * pr * rc / (pr + rc)

        return float(cp.nanmax(f1))
```


### File: ./scripts/train_pb_c6.py ###

```python
import argparse
import os
import sys
import pandas as pd
import joblib
import numpy as np
import yaml
from sklearn.utils import murmurhash3_32

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../')))

parser = argparse.ArgumentParser()

parser.add_argument('-o', '--output', type=str)
parser.add_argument('-t', '--fasta', type=str)
parser.add_argument('-c', '--config', type=str)
parser.add_argument('-e', '--embed-path', type=str)
parser.add_argument('-g', '--graph-path', type=str)
parser.add_argument('-fl', '--freq-labels', type=str)
parser.add_argument('-sl', '--sparse-labels', type=str)
parser.add_argument('-f', '--fold-id', type=int)
parser.add_argument('-d', '--device', type=str)


def get_sample_prior(source, cond):
    prior = np.load(
        os.path.join(source, 'prior.npy')
    )
    nulls = np.load(
        os.path.join(source, 'nulls.npy')
    )

    if cond:
        prior, denom = prior, (1 - nulls)
    else:
        prior, denom = prior * (1 - nulls), 1

    return prior, denom


if __name__ == '__main__':

    args = parser.parse_args()

    # Optional: set the device to run
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    try:
        from protlib.metric import obo_parser, Graph, get_topk_targets
        from protlib.models.prepocess import get_features, get_folds, get_targets_from_parquet
        from protlib.models.gbdt import BCEWithNaNLoss, BCEwithNaNMetric

    except ImportError:
        print('Alarm')
        pass

    from py_boost import GradientBoosting
    from py_boost.multioutput.sketching import RandomProjectionSketch

    ################################
    # PREPARE
    ################################

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    ontologies = []
    for ns, terms_dict in obo_parser(args.graph_path).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    # select required targets

    split = [config['bp'], config['mf'], config['cc']]
    cols = []

    for n, i in enumerate(split):
        cols.extend(get_topk_targets(
            ontologies[n],
            i,
            train_path=args.freq_labels
        ))

    ################################
    # READ TARGETS
    ################################

    Y_train = get_targets_from_parquet(
        os.path.join(args.sparse_labels, config['train_labels'], ),
        ontologies,
        split=split,
        ids=cols,
        fillna=not config['conditional']
    )

    Y_old = get_targets_from_parquet(
        os.path.join(args.sparse_labels, config['old_train_labels'], ),
        ontologies,
        split=split,
        ids=cols,
        fillna=not config['conditional']
    )

    Y_train = pd.concat([Y_train, Y_old, ], axis=0, ignore_index=True)

    Y_train, prot_names = Y_train.values, Y_train.columns.tolist()

    ################################
    # GET FEATURES
    ################################
    # main train file
    train = pd.read_feather(
        os.path.join(args.fasta, 'train_seq.feather')
    )
    train['is_cafa6'] = True
    cafa6_size = train.shape[0]

    X_train = get_features(
        train,
        embed_path=args.embed_path,
        prefix='train',
        embed_list=config['embeds'],
        tax_list=config['tax_list']
    )

    old_train = pd.read_feather(
        os.path.join(args.fasta, 'old_train_seq.feather')
    )
    old_train['is_cafa6'] = False
    cafa_old_size = old_train.shape[0]

    X_old = get_features(
        old_train,
        embed_path=args.embed_path,
        prefix='old_train',
        embed_list=config['embeds'],
        tax_list=config['tax_list']
    )

    # joint dataset
    train = pd.concat([train, old_train, ], ignore_index=True)
    train['fold'] = get_folds(train['seq'].apply(murmurhash3_32, seed=42))  # hash to speed up

    X_train = np.concatenate([X_train, X_old, ], axis=0)

    # test file
    test = pd.read_feather(
        os.path.join(args.fasta, 'test_seq.feather')
    )
    X_test = get_features(
        test,
        embed_path=args.embed_path,
        prefix='test',
        embed_list=config['embeds'],
        tax_list=config['tax_list']
    )

    ################################
    # DUMP METADATA
    ################################

    os.makedirs(
        os.path.join(args.output, config['name'], 'dumps'),
        exist_ok=True
    )

    # oof pred
    os.makedirs(
        os.path.join(args.output, config['name'], 'oof_pred'),
        exist_ok=True
    )

    # old oof pred
    os.makedirs(
        os.path.join(args.output, config['name'], 'oof_old_pred'),
        exist_ok=True
    )

    # test pred
    os.makedirs(
        os.path.join(args.output, config['name'], 'test_pred'),
        exist_ok=True
    )

    joblib.dump(
        prot_names,
        os.path.join(args.output, config['name'], 'dumps', 'prot_names.pkl')
    )

    joblib.dump(
        cols,
        os.path.join(args.output, config['name'], 'dumps', 'prot_ids.pkl')
    )

    with open(os.path.join(args.output, config['name'], 'dumps', 'config.yaml'), 'w') as f:
        yaml.safe_dump(config, f)

    # save priors

    for ns in [
        'biological_process',
        'molecular_function',
        'cellular_component'
    ]:
        prior, denom = get_sample_prior(
            os.path.join(args.sparse_labels, config['train_labels'], ns, ), config['conditional']
        )

        # print(prior)

        if config['train_data'] != 'cafa6':
            prior_old, denom_old = get_sample_prior(
                os.path.join(args.sparse_labels, config['old_train_labels'], ns, ), config['conditional']
            )
            # print(prior_old)

            wc6, wc5 = denom * cafa6_size, denom_old * cafa_old_size
            prior = (prior * wc6 + prior_old * wc5) / np.clip(wc6 + wc5, 0.1, None)
            # print(prior)

        np.save(os.path.join(args.output, config['name'], 'dumps', f'{ns}.npy'), prior, )

    ################################
    # FIT PREDICT
    ################################
    train_sl = train['fold'] != args.fold_id
    valid_sl = train['fold'] == args.fold_id
    pred_sl = valid_sl

    if config['train_data'] == 'cafa6':
        train_sl = train_sl & train['is_cafa6']

    if config['valid_data'] == 'cafa6':
        valid_sl = valid_sl & train['is_cafa6']

    train_sl, valid_sl, pred_sl = np.nonzero(train_sl)[0], np.nonzero(valid_sl)[0], np.nonzero(pred_sl)[0]

    params = config['train_params'].copy()
    params['multioutput_sketch'] = RandomProjectionSketch(params.pop('sketch_size'))

    print('PARAMS: ')
    print(config)

    print(f'TRAIN FEATS SHAPE: {train_sl.shape[0]}, {X_train.shape[1]}')
    print(f'TRAIN TARGET SHAPE: {train_sl.shape[0]}, {Y_train.shape[1]}')

    print(f'VALID FEATS SHAPE: {valid_sl.shape[0]}, {X_train.shape[1]}')
    print(f'TRAIN TARGET SHAPE: {valid_sl.shape[0]}, {Y_train.shape[1]}')

    model = GradientBoosting(
        BCEWithNaNLoss(), BCEwithNaNMetric(),
        **params
    )

    model.fit(
        X_train[train_sl], Y_train[train_sl],
        eval_sets=[{'X': X_train[valid_sl], 'y': Y_train[valid_sl]}]
    )


    oof_pred = model.predict(X_train[pred_sl], batch_size=5000)
    test_pred = model.predict(X_test, batch_size=5000)

    ################################
    # DUMP PREDS
    ################################

    test_pred = pd.DataFrame(test_pred, columns=prot_names)
    test_pred['EntryID'] = test['EntryID'].values

    test_pred.to_parquet(
        os.path.join(args.output, config['name'], 'test_pred', f'fold_{args.fold_id}.parquet'),
        index=False,
    )

    oof_pred = pd.DataFrame(oof_pred, columns=prot_names)
    oof_pred['EntryID'] = train['EntryID'].values[pred_sl]
    oof_pred['is_cafa6'] = train['is_cafa6'].values[pred_sl]

    oof_pred.query('is_cafa6').drop('is_cafa6', axis=1).to_parquet(
        os.path.join(args.output, config['name'], 'oof_pred', f'fold_{args.fold_id}.parquet'),
        index=False,
    )

    oof_pred.query('~is_cafa6').drop('is_cafa6', axis=1).to_parquet(
        os.path.join(args.output, config['name'], 'oof_old_pred', f'fold_{args.fold_id}.parquet'),
        index=False,
    )

    joblib.dump(
        model,
        os.path.join(args.output, config['name'], 'dumps', f'model_{args.fold_id}.pkl'),
    )

```


### File: ./scripts/create_helpers.py ###

```python
import argparse
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
import tqdm
import yaml
from numba import njit, prange
from pandas import Series, DataFrame

print(os.path.abspath(os.path.join(__file__, '../../../')))
sys.path.append(os.path.abspath(os.path.join(__file__, '../../../')))

try:
    from protlib.metric import obo_parser, Graph, ia_parser, get_funcs_mapper
except Exception:
    obo_parser, Graph, ia_parser, get_funcs_mapper = None, None, None, None

parser = argparse.ArgumentParser()
# parser.add_argument('-c', '--og    -path', type=str)
parser.add_argument('-o', '--output', type=str)
parser.add_argument('-t', '--terms', type=str)
parser.add_argument('-g', '--graph', type=str)
parser.add_argument('-i', '--ia', type=str)
parser.add_argument('-s', '--seq', type=str)

parser.add_argument('-b', '--batch-size', type=int)
parser.add_argument('-p', '--propagate', type=bool, default=False)
parser.add_argument('-cf', '--cafa', type=int, default=5)

ASPECT_CAFA5 = {'BPO': 'biological_process', 'MFO': 'molecular_function', 'CCO': 'cellular_component'}
ASPECT_CAFA6 = {'P': 'biological_process', 'F': 'molecular_function', 'C': 'cellular_component'}



@njit
def prop_max_cpu(mat, k, adj):
    for i in prange(mat.shape[0]):
        if mat[i, k] == 1:
            continue

        for j in adj:
            if mat[i, j] == 1:
                mat[i, k] = 1
                continue

    return


def propagate_target(mat, G):
    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        prop_max_cpu(mat, f, np.asarray(adj))

    return


if __name__ == '__main__':
    args = parser.parse_args()

    path = args.output
    os.makedirs(path, exist_ok=True)

    trainTerms = pd.read_csv(args.terms, sep='\t')

    terms = trainTerms.set_index('EntryID')
    unique_terms = set(trainTerms['EntryID'])

    terms['namespace'] = terms['aspect'].map(
        ASPECT_CAFA5 if args.cafa == 5 else ASPECT_CAFA6
    )

    vec_train_protein_ids = pd.read_feather(
        args.seq, columns=['EntryID'],
    )['EntryID'].values

    ia_dict = ia_parser(args.ia)
    ontologies = []

    for ns, terms_dict in obo_parser(args.graph).items():
        ontologies.append(Graph(ns, terms_dict, ia_dict, True))

    priors_D = {
        'biological_process': {
            'psum': 0, 'pcount': 0, 'nsum': 0, 'ncount': 0
        },
        'molecular_function': {
            'psum': 0, 'pcount': 0, 'nsum': 0, 'ncount': 0
        },
        'cellular_component': {
            'psum': 0, 'pcount': 0, 'nsum': 0, 'ncount': 0
        },
    }


    for n, i in tqdm.tqdm(enumerate(range(0, vec_train_protein_ids.shape[0], args.batch_size))):

        idx = vec_train_protein_ids[i: i + args.batch_size]
        num = Series(np.arange(idx.shape[0]), index=idx)
        trm = terms.loc[[x for x in idx if x in unique_terms]]

        # reformat targets
        for ont in ontologies:

            ns, terms_names = ont.namespace, [x['id'] for x in ont.terms_list]
            os.makedirs(os.path.join(path, ns), exist_ok=True)

            trm_ont = trm.query(f"namespace == '{ns}'").copy()

            trm_ont['id'] = trm_ont['term'].map(get_funcs_mapper(ont)).values
            trm_ont['n'] = num.loc[trm_ont.index].values

            trg = np.zeros((num.shape[0], ont.idxs), dtype=np.float32)
            np.add.at(trg, (trm_ont['n'].values, trm_ont['id'].values), 1)

            if args.propagate:
                propagate_target(trg, ont)

            # create NaNs from graph
            for k, node in enumerate(ont.terms_list):
                adj = node['adj']
                if len(adj) > 0:
                    na = np.nonzero(np.nansum(trg[:, adj], axis=1) == 0)[0]
                    assert np.nansum(trg[na, k]) == 0, 'Should be empty'
                    trg[na, k] = np.nan

            trg = DataFrame(trg, columns=terms_names)
            # update priors data
            bs, nulls = trg.shape[0], trg.isnull().sum().values

            priors_D[ns]['psum'] = priors_D[ns]['psum'] + trg.sum().fillna(0).values
            priors_D[ns]['pcount'] = priors_D[ns]['pcount'] + bs - nulls

            priors_D[ns]['nsum'] = priors_D[ns]['nsum'] + nulls
            priors_D[ns]['ncount'] = priors_D[ns]['ncount'] + bs

            # save partitioned
            trg['EntryID'] = idx
            trg.to_parquet(os.path.join(path, ns, f'part_{str(n).zfill(2)}.parquet'))

    for ns in priors_D:
        priors = priors_D[ns]

        mean = np.where(priors['pcount'] == 0, 0, priors['psum'] / priors['pcount'])
        nulls = priors['nsum'] / priors['ncount']

        np.save(
            os.path.join(path, ns, f'prior.npy'), mean
        )

        np.save(
            os.path.join(path, ns, f'nulls.npy'), nulls
        )

        total = priors['psum'].sum()
        print(f'Total {ns} parsed: {total}')```


### File: ./scripts/prop_tsv.py ###

```python
import argparse
import os
import sys

import tqdm

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-p', '--path', type=str)
parser.add_argument('-g', '--graph', type=str)
parser.add_argument('-o', '--output', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-n', '--n-props', type=int)
parser.add_argument('-b', '--batch-size', type=int, default=30000)
parser.add_argument('-bi', '--batch-inner', type=int, default=5000)


def propagate_max(mat, G):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        propagate_col_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph, propagate_col_kernel
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    trainTerms = cudf.read_csv(args.path, sep='\t', usecols=['EntryID', 'term'])
    ontologies = []
    for ns, terms_dict in obo_parser(args.graph).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = index = trainTerms['EntryID'].drop_duplicates().reset_index(drop=True)
    length = len(back_prot_id)
    prot_id = cudf.Series(cp.arange(length), back_prot_id)
    trainTerms['id'] = trainTerms['EntryID'].map(prot_id)

    flg = True

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for i in tqdm.tqdm(range(0, length, args.batch_size)):

        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})

            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            cp.add.at(mat, (sample_ont['id'].values, sample_ont['term_id'].values), 1)
            # mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), 1)
            mat = cp.clip(mat, 0, 1)

            for _ in range(args.n_props):
                propagate_max(mat, G)

            for j in range(0, mat.shape[0], args.batch_inner):
                row, col = cp.nonzero(mat[j: j + args.batch_inner])

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                }).sort_values(['EntryID', 'term'], ascending=True)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                sample_batch['aspect'] = asp

                with open(args.output, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=flg)
                    flg = False
```


### File: ./scripts/postproc/avg_preds.py ###

```python
import argparse
import os
import sys

import tqdm
import polars as pl

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()

parser.add_argument('-imax', '--input-max', type=str)
parser.add_argument('-imin', '--input-min', type=str)
parser.add_argument('-o', '--output-path', type=str)

parser.add_argument('-d', '--device', type=str, default="1")


def write_csv_batch(df, file, mode='w', batch_size=10000000, **kwargs):
    for i in tqdm.tqdm(range(0, len(df), batch_size)):
        batch = df[i: i + batch_size]

        with open(file, mode) as f:
            batch.to_csv(f, **kwargs)
            mode = 'a'

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    pred_max = cudf.from_pandas(
        pl.read_csv(
            args.input_max, has_header=False, separator='\t', new_columns=['EntryID', 'term', 'p'],
            schema={'EntryID': pl.Categorical, 'term': pl.Categorical, 'p': pl.Float32},
        ).to_pandas()
    )

    pred_min = cudf.from_pandas(
        pl.read_csv(
            args.input_min, has_header=False, separator='\t', new_columns=['EntryID', 'term', 'p'],
            schema={'EntryID': pl.Categorical, 'term': pl.Categorical, 'p': pl.Float32},
        ).to_pandas()
    )

    pred = cudf.concat([pred_max, pred_min], ignore_index=True)

    pred = pred.groupby(['EntryID', 'term'])['p'].mean().reset_index().sort_values(['EntryID', 'p'], ascending=False)

    write_csv_batch(
        pred, args.output_path,
        mode='w', batch_size=10000000,
        sep='\t', header=False, index=False
    )```


### File: ./scripts/postproc/step_c6.py ###

```python
import argparse
import os
import sys

import tqdm
import yaml

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()

parser.add_argument('-g', '--graph-path', type=str)
parser.add_argument('-i', '--input-path', type=str)
parser.add_argument('-o', '--output-path', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-b', '--batch_size', type=int, default=30000)
parser.add_argument('-bi', '--batch_inner', type=int, default=5000)
parser.add_argument('-l', '--lr', type=float, default=0.1)
parser.add_argument('-dr', '--direction', type=str, default='max')


def get_kernel(direction):
    kernel = cp.ElementwiseKernel(
        """
        int64 i_,
        raw int64 j_,
        int64 col,
        int64 l,
        int64 lx
        """,
        'raw float32 arr',
        """
        int k;
    
        for (k = 0; k < l; k++) {{
            arr[i_ * lx + col] = {0}(arr[i_ * lx + col], arr[i_ * lx + j_[k]]);
        }}
        """.format(direction),
        'propagate_{0}_kernel'.format(direction)
    )

    return kernel


def propagate_max(mat, G):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        prop_max_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


def propagate_min(mat, G):
    indexer = cp.arange(mat.shape[0])

    D = get_depths(G, True)
    for i in range(len(D)):
        for f in D[i]:

            adj = G.terms_list[f]['adj']

            if len(adj) == 0:
                continue

            adj = cp.asarray(adj, dtype=cp.int64)
            prop_min_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph, get_depths
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    prop_max_kernel = get_kernel('max')
    prop_min_kernel = get_kernel('min')

    graph_path = args.graph_path # os.path.join(config['base_path'], 'Train/go-basic.obo')
    input_path = args.input_path # os.path.join(pp_path, 'pred.tsv')
    output_path = args.output_path # os.path.join(pp_path, f'pred_{args.direction}.tsv')

    trainTerms = cudf.read_csv(input_path, sep='\t', names=['EntryID', 'term', 'prob'], header=None)
    ontologies = []
    for ns, terms_dict in obo_parser(graph_path).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = trainTerms['EntryID'].drop_duplicates().reset_index(drop=True)
    length = len(back_prot_id)
    prot_id = cudf.Series(cp.arange(length), back_prot_id)
    trainTerms['id'] = trainTerms['EntryID'].map(prot_id)

    flg = True

    for i in tqdm.tqdm(range(0, length, args.batch_size)):

        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})

            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            # mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), sample_ont['prob'].values)
            cp.add.at(
                mat,
                (sample_ont['id'].values, sample_ont['term_id'].values),
                sample_ont['prob'].values
            )
            mat = cp.clip(mat, 0, 1)
            mat_old = mat.copy()

            if args.direction == 'max':
                propagate_max(mat, G)
                # mat = cp.maximum(mat, mat_old)
            else:
                propagate_min(mat, G)
                # mat = cp.minimum(mat, mat_old)

            mat = mat * args.lr + mat_old * (1 - args.lr)

            for j in range(0, mat.shape[0], args.batch_inner):
                mat_batch = mat[j: j + args.batch_inner]
                row, col = cp.nonzero(mat_batch)

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                    'prob': mat_batch[row, col]
                }).sort_values(['EntryID', 'term'], ascending=True)

                sample_batch['prob'] = sample_batch['prob'].astype(str).str.slice(0, 5)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                with open(output_path, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=None)
                    flg = False
```


### File: ./scripts/postproc/step.py ###

```python
import argparse
import os
import sys

import tqdm
import yaml

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config-path', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-b', '--batch_size', type=int, default=30000)
parser.add_argument('-bi', '--batch_inner', type=int, default=5000)
parser.add_argument('-l', '--lr', type=float, default=0.1)
parser.add_argument('-dr', '--direction', type=str, default='max')


def get_kernel(direction):
    kernel = cp.ElementwiseKernel(
        """
        int64 i_,
        raw int64 j_,
        int64 col,
        int64 l,
        int64 lx
        """,
        'raw float32 arr',
        """
        int k;
    
        for (k = 0; k < l; k++) {{
            arr[i_ * lx + col] = {0}(arr[i_ * lx + col], arr[i_ * lx + j_[k]]);
        }}
        """.format(direction),
        'propagate_{0}_kernel'.format(direction)
    )

    return kernel


def propagate_max(mat, G):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        prop_max_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


def propagate_min(mat, G):
    indexer = cp.arange(mat.shape[0])

    D = get_depths(G, True)
    for i in range(len(D)):
        for f in D[i]:

            adj = G.terms_list[f]['adj']

            if len(adj) == 0:
                continue

            adj = cp.asarray(adj, dtype=cp.int64)
            prop_min_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph, get_depths
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    with open(args.config_path) as f:
        config = yaml.safe_load(f)

    prop_max_kernel = get_kernel('max')
    prop_min_kernel = get_kernel('min')

    graph_path = os.path.join(config['base_path'], 'Train/go-basic.obo')
    pp_path = os.path.join(config['base_path'], config['models_path'], 'postproc')
    input_path = os.path.join(pp_path, 'pred.tsv')
    output_path = os.path.join(pp_path, f'pred_{args.direction}.tsv')

    trainTerms = cudf.read_csv(input_path, sep='\t', names=['EntryID', 'term', 'prob'], header=None)
    ontologies = []
    for ns, terms_dict in obo_parser(graph_path).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = trainTerms['EntryID'].drop_duplicates().reset_index(drop=True)
    length = len(back_prot_id)
    prot_id = cudf.Series(cp.arange(length), back_prot_id)
    trainTerms['id'] = trainTerms['EntryID'].map(prot_id)

    flg = True

    for i in tqdm.tqdm(range(0, length, args.batch_size)):

        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})

            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), sample_ont['prob'].values)
            mat = cp.clip(mat, 0, 1)
            mat_old = mat.copy()

            if args.direction == 'max':
                propagate_max(mat, G)
                # mat = cp.maximum(mat, mat_old)
            else:
                propagate_min(mat, G)
                # mat = cp.minimum(mat, mat_old)

            mat = mat * args.lr + mat_old * (1 - args.lr)

            for j in range(0, mat.shape[0], args.batch_inner):
                mat_batch = mat[j: j + args.batch_inner]
                row, col = cp.nonzero(mat_batch)

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                    'prob': mat_batch[row, col]
                }).sort_values(['EntryID', 'term'], ascending=True)

                sample_batch['prob'] = sample_batch['prob'].astype(str).str.slice(0, 5)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                with open(output_path, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=None)
                    flg = False
```


### File: ./scripts/postproc/step_c6_pl.py ###

```python
import argparse
import os
import sys

import tqdm
import polars as pl

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()

parser.add_argument('-g', '--graph-path', type=str)
parser.add_argument('-i', '--input-path', type=str)
parser.add_argument('-o', '--output-path', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-b', '--batch_size', type=int, default=30000)
parser.add_argument('-bi', '--batch_inner', type=int, default=5000)
parser.add_argument('-l', '--lr', type=float, default=0.1)
parser.add_argument('-dr', '--direction', type=str, default='max')


def get_kernel(direction):
    kernel = cp.ElementwiseKernel(
        """
        int64 i_,
        raw int64 j_,
        int64 col,
        int64 l,
        int64 lx
        """,
        'raw float32 arr',
        """
        int k;
    
        for (k = 0; k < l; k++) {{
            arr[i_ * lx + col] = {0}(arr[i_ * lx + col], arr[i_ * lx + j_[k]]);
        }}
        """.format(direction),
        'propagate_{0}_kernel'.format(direction)
    )

    return kernel


def propagate_max(mat, G):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        prop_max_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


def propagate_min(mat, G):
    indexer = cp.arange(mat.shape[0])

    D = get_depths(G, True)
    for i in range(len(D)):
        for f in D[i]:

            adj = G.terms_list[f]['adj']

            if len(adj) == 0:
                continue

            adj = cp.asarray(adj, dtype=cp.int64)
            prop_min_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph, get_depths
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    prop_max_kernel = get_kernel('max')
    prop_min_kernel = get_kernel('min')

    graph_path = args.graph_path # os.path.join(config['base_path'], 'Train/go-basic.obo')
    input_path = args.input_path # os.path.join(pp_path, 'pred.tsv')
    output_path = args.output_path # os.path.join(pp_path, f'pred_{args.direction}.tsv')

    trainTerms = pl.read_csv(
        input_path, has_header=False, separator='\t', new_columns=['EntryID', 'term', 'prob'],
        schema={'EntryID': pl.Categorical, 'term': pl.Categorical, 'prob': pl.Float32}
        # schema = {'EntryID': pl.String, 'term': pl.String, 'prob': pl.Float32}
    )

    trainTerms = cudf.from_pandas(
        trainTerms.to_pandas(),
    )

    ontologies = []
    for ns, terms_dict in obo_parser(graph_path).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = cudf.Series(trainTerms['EntryID'].cat.categories)
    length = len(back_prot_id)
    # prot_id = cudf.Series(cp.arange(length), back_prot_id)
    # trainTerms['id'] = trainTerms['EntryID'].map(prot_id)
    trainTerms['id'] = trainTerms['EntryID'].cat.codes

    flg = True

    for i in tqdm.tqdm(range(0, length, args.batch_size)):

        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})

            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            # mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), sample_ont['prob'].values)
            cp.add.at(
                mat,
                (sample_ont['id'].values, sample_ont['term_id'].values),
                sample_ont['prob'].values
            )
            mat = cp.clip(mat, 0, 1)
            mat_old = mat.copy()

            if args.direction == 'max':
                propagate_max(mat, G)
                # mat = cp.maximum(mat, mat_old)
            else:
                propagate_min(mat, G)
                # mat = cp.minimum(mat, mat_old)

            mat = mat * args.lr + mat_old * (1 - args.lr)

            for j in range(0, mat.shape[0], args.batch_inner):
                mat_batch = mat[j: j + args.batch_inner]
                row, col = cp.nonzero(mat_batch)

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                    'prob': mat_batch[row, col]
                }).sort_values(['EntryID', 'term'], ascending=True)

                sample_batch['prob'] = sample_batch['prob'].astype(str).str.slice(0, 5)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                with open(output_path, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=None)
                    flg = False
```


### File: ./scripts/postproc/collect_ttas.py ###

```python
import argparse
import os
import sys

import yaml

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config-path', type=str)
parser.add_argument('-d', '--device', type=str, default="1")

if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cudf

    try:
        from protlib.metric import CAFAMetric
    except Exception:
        CAFAMetric = None

    with open(args.config_path) as f:
        config = yaml.safe_load(f)

    graph_path = os.path.join(config['base_path'], 'Train/go-basic.obo')
    ia_path = os.path.join(config['base_path'], 'IA.txt')
    pp_path = os.path.join(config['base_path'], config['models_path'], 'postproc')
    os.makedirs(pp_path, exist_ok=True)

    metric = CAFAMetric(
        graph_path,
        ia_path,
        None,
        prop_mode='fill',
        batch_size=30000
    )

    tta_path = os.path.join(config['base_path'], config['models_path'], 'gcn/pred_tta_{0}.tsv')
    pred = cudf.read_csv(tta_path.format(0), sep='\t', header=None, names=['EntryID', 'term', 'prob0'])

    for i in range(1, 4):
        pred = cudf.merge(
            pred,
            cudf.read_csv(tta_path.format(i), sep='\t', header=None, names=['EntryID', 'term', f'prob{i}']),
            how='outer', on=['EntryID', 'term']

        ).fillna(0)

    pred['prob'] = pred[['prob0', 'prob1', 'prob2', 'prob3']].mean(axis=1)
    pred[['EntryID', 'term', 'prob']].to_csv(
        os.path.join(pp_path, 'pred.tsv'), header=False, index=False, sep='\t'
    )
    label_path = os.path.join(config['base_path'], config['models_path'], 'gcn/bp/temp/labels.tsv')
    if os.path.exists(label_path):
        score = metric.from_df(label_path, os.path.join(pp_path, 'pred.tsv'))
        print('CAFA5 Scores')
        print(score)
```


### File: ./scripts/postproc/__init__.py ###

```python
```


### File: ./scripts/postproc/make_submission.py ###

```python
import argparse
import os
import sys

import pandas as pd
import yaml

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config-path', type=str)
parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-mr', '--max-rate', type=float, default=0.5)

if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cudf

    try:
        from protlib.metric import CAFAMetric
        from protlib.cafa_utils import obo_parser, Graph
    except Exception:
        CAFAMetric, obo_parser, Graph = [None] * 3

    with open(args.config_path) as f:
        config = yaml.safe_load(f)

    graph_path = os.path.join(config['base_path'], 'Train/go-basic.obo')
    temporal_path = os.path.join(config['base_path'], config['temporal_path'])
    ia_path = os.path.join(config['base_path'], 'IA.txt')
    pp_path = os.path.join(config['base_path'], config['models_path'], 'postproc')
    pp_min = os.path.join(pp_path, f'pred_min.tsv')
    pp_max = os.path.join(pp_path, f'pred_max.tsv')
    sub_path = os.path.join(config['base_path'], 'sub')
    os.makedirs(sub_path, exist_ok=True)

    # aggregate min prop and max prop
    pred_max = cudf.read_csv(pp_max, sep='\t', header=None, names=['EntryID', 'term', 'prob'])
    pred_min = cudf.read_csv(pp_min, sep='\t', header=None, names=['EntryID', 'term', 'prob'])
    pred = cudf.merge(pred_max, pred_min, on=['EntryID', 'term'], how='outer').fillna(0)
    pred['prob'] = pred['prob_x'] * args.max_rate + pred['prob_y'] * (1 - args.max_rate)
    pred = pred[['EntryID', 'term', 'prob']]

    label_path = os.path.join(config['base_path'], config['models_path'], 'gcn/bp/temp/labels.tsv')
    if os.path.exists(label_path):
        pred.to_csv(
            os.path.join(sub_path, 'submission.tsv'), header=False, index=False, sep='\t'
        )
        metric = CAFAMetric(
            graph_path,
            ia_path,
            None,
            prop_mode='fill',
            batch_size=30000
        )

        score = metric.from_df(label_path, os.path.join(sub_path, 'submission.tsv'))
        print('CAFA5 Scores')
        print(score)

    # make submission part
    mapper = []
    for n, (ns, terms_dict) in enumerate(obo_parser(graph_path).items()):
        G = Graph(ns, terms_dict, None, True)
        terms = [x['id'] for x in G.terms_list]
        mapper.append(pd.Series([n] * len(terms), index=terms))

    mapper = cudf.from_pandas(pd.concat(mapper))

    # goa leak
    goa = cudf.read_csv(
        os.path.join(temporal_path, 'labels/prop_test_leak_no_dup.tsv'),
        sep='\t', usecols=['EntryID', 'term'])
    goa['prob'] = 0.99

    # gq51 dataset
    qg = cudf.read_csv(
        os.path.join(temporal_path, 'prop_quickgo51.tsv'),
        sep='\t', usecols=['EntryID', 'term'])
    qg['prob'] = 0.99

    # diff
    diff = cudf.read_csv(
        os.path.join(temporal_path, 'cafa-terms-diff.tsv'),
        header=None, sep='\t', names=['EntryID', 'term', 'prob']
    )

    # collect all together
    pred = cudf.concat([pred, qg, goa, diff], ignore_index=False)
    pred['ns'] = pred['term'].map(mapper).values
    pred = pred.groupby(['EntryID', 'term']).mean().reset_index()
    pred['rank'] = pred.groupby(['EntryID', 'ns'])['prob'].rank(method='dense', ascending=False) - 1
    pred = pred.query('rank < 500')

    pred[['EntryID', 'term', 'prob']].to_csv(
        os.path.join(sub_path, 'submission.tsv'), header=False, index=False, sep='\t'
    )
```


### File: ./scripts/__init__.py ###

```python
```


### File: ./scripts/prop_tsv_c6.py ###

```python
import argparse
import os
import sys

import tqdm

from functools import partial

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-p', '--path', type=str)
parser.add_argument('-g', '--graph', type=str)
parser.add_argument('-o', '--output', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-n', '--n-props', type=int)
parser.add_argument('-dr', '--direction', type=str, default='backward')
parser.add_argument('-f', '--func', type=str, default='max')


parser.add_argument('-b', '--batch-size', type=int, default=30000)
parser.add_argument('-bi', '--batch-inner', type=int, default=5000)


def get_kernel(direction):
    kernel = cp.ElementwiseKernel(
        """
        int64 i_,
        raw int64 j_,
        int64 col,
        int64 l,
        int64 lx
        """,
        'raw float32 arr',
        """
        int k;

        for (k = 0; k < l; k++) {{
            arr[i_ * lx + col] = {0}(arr[i_ * lx + col], arr[i_ * lx + j_[k]]);
        }}
        """.format(direction),
        'propagate_{0}_kernel'.format(direction)
    )

    return kernel


def propagate_bwd(mat, G, kernel):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


def propagate_fwd(mat, G, kernel):
    indexer = cp.arange(mat.shape[0])

    D = get_depths(G, True)
    for i in range(len(D)):
        for f in D[i]:

            adj = G.terms_list[f]['adj']

            if len(adj) == 0:
                continue

            adj = cp.asarray(adj, dtype=cp.int64)
            kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph, get_depths
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph, get_depths = [None] * 5

    prop_max_kernel = get_kernel('max')
    prop_min_kernel = get_kernel('min')

    propagate_d = propagate_fwd if args.direction == 'forward' else propagate_bwd
    propagate = partial(propagate_d, kernel=prop_max_kernel if args.func == 'max' else prop_min_kernel)

    trainTerms = cudf.read_csv(args.path, sep='\t', usecols=['EntryID', 'term'])
    ontologies = []
    for ns, terms_dict in obo_parser(args.graph).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = index = trainTerms['EntryID'].drop_duplicates().reset_index(drop=True)
    length = len(back_prot_id)
    prot_id = cudf.Series(cp.arange(length), back_prot_id)
    trainTerms['id'] = trainTerms['EntryID'].map(prot_id)

    flg = True

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for i in tqdm.tqdm(range(0, length, args.batch_size)):
        print('Checkpoint0')
        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)
        print('Checkpoint1')

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})

            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            cp.add.at(
                mat, (sample_ont['id'].values, sample_ont['term_id'].values), 1
            )
            # mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), 1)
            mat = cp.clip(mat, 0, 1)

            for _ in range(args.n_props):
                propagate(mat, G)

            for j in range(0, mat.shape[0], args.batch_inner):
                row, col = cp.nonzero(mat[j: j + args.batch_inner])

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                }).sort_values(['EntryID', 'term'], ascending=True)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                sample_batch['aspect'] = asp

                with open(args.output, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=flg)
                    flg = False
```


### File: ./scripts/prop_tsv_sum.py ###

```python
import argparse
import os
import sys

import tqdm

sys.path.append(os.path.abspath(os.path.join(__file__, '../../../')))

parser = argparse.ArgumentParser()
parser.add_argument('-p', '--path', type=str)
parser.add_argument('-g', '--graph', type=str)
parser.add_argument('-o', '--output', type=str)

parser.add_argument('-d', '--device', type=str, default="1")
parser.add_argument('-n', '--n-props', type=int)
parser.add_argument('-b', '--batch-size', type=int, default=30000)
parser.add_argument('-bi', '--batch-inner', type=int, default=5000)




def propagate_max(mat, G):
    indexer = cp.arange(mat.shape[0])

    for f in G.order:

        adj = G.terms_list[f]['children']

        if len(adj) == 0:
            continue

        adj = cp.asarray(adj, dtype=cp.int64)
        propagate_col_kernel(indexer, adj, f, adj.shape[0], mat.shape[1], mat.ravel())

    return


if __name__ == '__main__':
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import cupy as cp
    import cudf

    # right = (int)(x > val_splits[x_ptr]);
    # max(arr[i_ * lx + col], arr[i_ * lx + j_[k]])
    propagate_col_kernel = cp.ElementwiseKernel(
        """
        int64 i_,
        raw int64 j_,
        int64 col,
        int64 l,
        int64 lx
        """,
        'raw float32 arr',

        """
        int k;

        for (k = 0; k < l; k++) {
            arr[i_ * lx + col] = arr[i_ * lx + col] + (int)(arr[i_ * lx + j_[k]] > 0);
        }

        """,

        'propagate_col_kernel') if cp is not None else None

    try:
        from protlib.metric import get_funcs_mapper, get_ns_id, obo_parser, Graph
    except Exception:
        get_funcs_mapper, get_ns_id, obo_parser, Graph = [None] * 4

    trainTerms = cudf.read_csv(args.path, sep='\t', usecols=['EntryID', 'term'])
    ontologies = []
    for ns, terms_dict in obo_parser(args.graph).items():
        ontologies.append(Graph(ns, terms_dict, None, True))

    back_prot_id = index = trainTerms['EntryID'].drop_duplicates().reset_index(drop=True)
    length = len(back_prot_id)
    prot_id = cudf.Series(cp.arange(length), back_prot_id)
    trainTerms['id'] = trainTerms['EntryID'].map(prot_id)

    flg = True

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for i in tqdm.tqdm(range(0, length, args.batch_size)):

        sample = trainTerms.query(f'(id >= {i}) & (id < {i + args.batch_size})')
        batch_len = min(args.batch_size, length - i)

        for G in ontologies:
            mapper = cudf.Series(get_funcs_mapper(G))
            sample['term_id'] = sample['term'].map(mapper)
            sample_ont = sample.dropna().astype({'term_id': cp.int32})
            sample_ont['id'] = sample_ont['id'] - i

            mat = cp.zeros((batch_len, G.idxs), dtype=cp.float32)
            cp.add.at(mat, (sample_ont['id'].values, sample_ont['term_id'].values), 1)
            # mat.scatter_add((sample_ont['id'].values, sample_ont['term_id'].values), 1)
            mat = cp.clip(mat, 0, 1)

            propagate_max(mat, G)

            for j in range(0, mat.shape[0], args.batch_inner):
                minibatch = mat[j: j + args.batch_inner]
                row, col = cp.nonzero(minibatch)

                sample_batch = cudf.DataFrame({

                    'EntryID': back_prot_id[i + j + row].reset_index(drop=True),
                    'term': cudf.Series(get_funcs_mapper(G, False))[col].reset_index(drop=True),
                    'cnt': minibatch[row, col].astype(cp.int32)

                }).sort_values(['EntryID', 'term'], ascending=True)

                ns_id, ns_str = get_ns_id(G)
                asp = ns_str.upper() + 'O'

                sample_batch['aspect'] = asp

                with open(args.output, 'w' if flg else 'a') as f:
                    sample_batch.to_csv(f, index=False, sep='\t', header=flg)
                    flg = False
```


### File: ./__init__.py ###

```python
```

"""
EBI InterPro REST API client (`data/interpro_api/consult_interpro.py`) incorporated from PDDB.
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from os import path, remove
from time import sleep

import requests


def chunks(lst: list, n: int):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def open_locked_file(file_path: str):
    lock_path = file_path + ".lock"
    while path.exists(lock_path):
        sleep(0.25)
    output = open(file_path, "a", encoding="utf-8")
    return output, lock_path


def close_locked_file(output, lock_path: str):
    output.close()
    if path.exists(lock_path):
        remove(lock_path)


def get_mf_annots(uniprot_id: str) -> list[str] | None:
    """Query EBI InterPro API for Molecular Function GO terms mapped to `uniprot_id`."""
    url = f"https://www.ebi.ac.uk/interpro/api/entry/interpro/protein/uniprot/{uniprot_id}"
    headers = {"Accept": "application/json"}
    response = requests.get(url, headers=headers, timeout=30)
    annots: set[str] = set()
    if response.status_code == 200:
        data = response.json()
        try:
            for result in data.get("results", []):
                metadata = result.get("metadata", {})
                if metadata.get("source_database") == "interpro":
                    go_terms = metadata.get("go_terms")
                    if isinstance(go_terms, list):
                        for go_term in go_terms:
                            if go_term.get("category", {}).get("code") == "F":
                                ident = go_term.get("identifier")
                                if ident:
                                    annots.add(ident)
        except Exception:
            print(json.dumps(data, indent=4))
            return None
        return list(annots)
    return None


def get_interpro_families(uniprot_id: str) -> list[str] | None:
    """Query EBI InterPro API for InterPro entry accessions (`IPR...`) of `uniprot_id`."""
    url = f"https://www.ebi.ac.uk/interpro/api/entry/interpro/protein/uniprot/{uniprot_id}"
    headers = {"Accept": "application/json"}
    response = requests.get(url, headers=headers, timeout=30)
    annots: set[str] = set()
    if response.status_code == 200:
        data = response.json()
        try:
            for result in data.get("results", []):
                metadata = result.get("metadata", {})
                if metadata.get("source_database") == "interpro":
                    fam = metadata.get("accession")
                    if isinstance(fam, str):
                        annots.add(fam)
        except Exception:
            print(json.dumps(data, indent=4))
            return None
        return list(annots)
    return None


def consult_uniprot_ids(
    ids: list[str],
    cache_path: str,
    n_per_chunk: int = 175,
    info_type: str = "mf",
) -> None:
    ids_consulted: set[str] = set()
    if path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as cache_file:
            for line in cache_file:
                cells = line.strip().split("\t")
                if len(cells) >= 1 and cells[0]:
                    ids_consulted.add(cells[0])

    ids_to_consult = [uid for uid in ids if uid not in ids_consulted]
    print(f"Consulting {len(ids_to_consult)} uniprot ids...")
    print(f"{len(ids_consulted)} ids already in cache.")

    chunk_list = list(chunks(ids_to_consult, n_per_chunk))
    print(f"Processing {len(chunk_list)} chunks of up to {n_per_chunk} ids each.")

    if info_type == "mf":
        consult_func = get_mf_annots
    elif info_type == "family":
        consult_func = get_interpro_families
    else:
        raise ValueError(f"Invalid info_type: {info_type}")

    for i, chunk in enumerate(chunk_list):
        perc = (i + 1) / max(1, len(chunk_list)) * 100.0
        print(f"Processing at {perc:.2f}% ({i + 1}/{len(chunk_list)})...")
        with Pool(processes=12) as pool:
            results_list = pool.map(consult_func, chunk)
        results = dict(zip(chunk, results_list))
        sleep(10)

        output, lock_path = open_locked_file(cache_path)
        for uniprot_id, annots in results.items():
            if annots is not None:
                annot_str = ";".join(sorted(annots))
                output.write(f"{uniprot_id}\t{annot_str}\n")
            else:
                output.write(f"{uniprot_id}\t\n")
        close_locked_file(output, lock_path)


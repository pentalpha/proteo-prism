"""
Download Swiss-Prot creation/publication dates and parse UniRef90 cluster memberships
from UniProt's bulk `idmapping_selected.tab.gz` archive (cached in /tmp) into ./data/.
"""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import time

import polars as pl
import requests

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
IDMAPPING_SELECTED_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/knowledgebase/idmapping/"
    "idmapping_selected.tab.gz"
)
DEFAULT_TMP_IDMAPPING_PATH = Path("/tmp/proteo_prism/idmapping_selected.tab.gz")


def collect_all_pddb2_ids(pddb2_dir: Path) -> list[str]:
    """Collect the sorted union of all protein IDs across PDDB 2 parquet files."""
    parquet_files = ["go.mf.parquet", "go.bp.parquet", "go.cc.parquet", "deeploc.parquet"]
    id_frames: list[pl.DataFrame] = []
    for fname in parquet_files:
        fpath = pddb2_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing PDDB 2 file: {fpath}. Run bin/download_data.py first.")
        id_frames.append(pl.read_parquet(fpath, columns=["id"]))
    return pl.concat(id_frames).unique().sort("id")["id"].to_list()


def _request_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    max_retries: int = 5,
    timeout: int = 300,
    **kwargs,
) -> requests.Response:
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in {429, 500, 502, 503, 504}:
                wait_s = min(30, 2 ** attempt)
                print(f"  [HTTP {resp.status_code}] retrying {url} in {wait_s}s (attempt {attempt}/{max_retries})...")
                time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} for {resp.url}: {resp.text[:400]}")
            return resp
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise
            wait_s = min(30, 2 ** attempt)
            print(f"  [Network error: {exc}] retrying in {wait_s}s (attempt {attempt}/{max_retries})...")
            time.sleep(wait_s)
    raise RuntimeError(f"Failed request after {max_retries} attempts: {url}")


def download_swissprot_dates(
    data_dir: Path,
    pddb2_ids: list[str],
    overwrite: bool = False,
) -> Path:
    """
    Download Swiss-Prot creation/publication dates (`date_created`) via a single
    bulk compressed stream and save to `data/swissprot_dates.parquet`.
    """
    out_path = data_dir / "swissprot_dates.parquet"
    if out_path.exists() and not overwrite:
        print(f"[skip] {out_path} already exists")
        return out_path

    session = requests.Session()
    session.headers.update({"User-Agent": "Proteo-Prism/1.0 (https://github.com/pentalpha)"})

    print("Streaming reviewed Swiss-Prot publication dates from UniProt ...")
    t0 = time.time()
    resp = _request_with_retries(
        session,
        "GET",
        UNIPROT_STREAM_URL,
        params={
            "compressed": "true",
            "format": "tsv",
            "query": "reviewed:true",
            "fields": "accession,date_created",
        },
        timeout=300,
    )
    tsv_bytes = (
        gzip.decompress(resp.content) if resp.content[:2] == b"\x1f\x8b" else resp.content
    )
    primary_dates: dict[str, str] = {}
    for line in tsv_bytes.decode("utf-8").splitlines()[1:]:
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            primary_dates[parts[0].strip()] = parts[1].strip()

    rows: list[dict] = []
    missing_count = 0
    for pid in pddb2_ids:
        d_str = primary_dates.get(pid)
        if d_str is None:
            missing_count += 1
        rows.append(
            {
                "id": pid,
                "resolved_accession": pid,
                "date_created": d_str,
                "reviewed": d_str is not None,
                "resolution_status": "primary" if d_str is not None else "missing",
            }
        )

    df = pl.DataFrame(rows).with_columns(
        pl.col("date_created").str.to_date("%Y-%m-%d", strict=False)
    )
    df.write_parquet(out_path)
    print(
        f"  Saved {out_path} in {time.time() - t0:.1f}s "
        f"({df.height:,} proteins | matched: {df.height - missing_count:,} | missing: {missing_count:,})"
    )
    return out_path


def download_idmapping_selected(
    tmp_path: Path = DEFAULT_TMP_IDMAPPING_PATH,
    overwrite: bool = False,
    max_resume_attempts: int = 25,
) -> Path:
    """
    Download UniProt's bulk `idmapping_selected.tab.gz` into a predefined `/tmp` path
    if it has not already been downloaded, with HTTP Range resume and retry support.
    """
    if tmp_path.exists() and tmp_path.stat().st_size > 0 and not overwrite:
        size_gb = tmp_path.stat().st_size / (1024 ** 3)
        print(f"[skip] Cached archive already exists at {tmp_path} ({size_gb:.2f} GB)")
        return tmp_path

    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = tmp_path.with_suffix(tmp_path.suffix + ".part")
    if overwrite and part_path.exists():
        part_path.unlink()

    session = requests.Session()
    session.headers.update({"User-Agent": "Proteo-Prism/1.0 (https://github.com/pentalpha)"})

    total_bytes = 0
    t0 = time.time()
    bytes_this_run = 0

    for attempt in range(1, max_resume_attempts + 1):
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
        if existing_bytes > 0:
            print(
                f"Resuming {IDMAPPING_SELECTED_URL} -> {tmp_path} "
                f"from {existing_bytes / (1024 ** 3):.2f} GB (attempt {attempt}/{max_resume_attempts}) ..."
            )
        else:
            print(f"Downloading {IDMAPPING_SELECTED_URL} -> {tmp_path} ...")

        try:
            with session.get(
                IDMAPPING_SELECTED_URL,
                headers=headers,
                stream=True,
                timeout=(30, 120),
            ) as resp:
                if resp.status_code == 416 and existing_bytes > 0:
                    # Already completely downloaded
                    break
                resp.raise_for_status()

                if resp.status_code == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    if "/" in content_range:
                        total_bytes = int(content_range.rsplit("/", 1)[-1])
                    else:
                        total_bytes = existing_bytes + int(resp.headers.get("Content-Length", "0"))
                    file_mode = "ab"
                    downloaded = existing_bytes
                else:
                    total_bytes = int(resp.headers.get("Content-Length", "0"))
                    file_mode = "wb"
                    downloaded = 0

                report_step = 256 * 1024 * 1024
                next_report_bytes = ((downloaded // report_step) + 1) * report_step

                with open(part_path, file_mode) as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        bytes_this_run += len(chunk)
                        if downloaded >= next_report_bytes:
                            elapsed = max(time.time() - t0, 1e-6)
                            speed_mb = (bytes_this_run / (1024 ** 2)) / elapsed
                            if total_bytes > 0:
                                pct = 100.0 * downloaded / total_bytes
                                print(
                                    f"  Downloaded {downloaded / (1024 ** 3):.2f} / "
                                    f"{total_bytes / (1024 ** 3):.2f} GB ({pct:.1f}%) @ {speed_mb:.1f} MB/s"
                                )
                            else:
                                print(
                                    f"  Downloaded {downloaded / (1024 ** 3):.2f} GB @ {speed_mb:.1f} MB/s"
                                )
                            next_report_bytes += report_step

            final_size = part_path.stat().st_size if part_path.exists() else 0
            if total_bytes == 0 or final_size >= total_bytes:
                break
            print(
                f"  Stream ended early at {final_size / (1024 ** 3):.2f} / "
                f"{total_bytes / (1024 ** 3):.2f} GB; resuming in 5s..."
            )
            time.sleep(5)
        except requests.RequestException as exc:
            if attempt == max_resume_attempts:
                raise
            wait_s = min(30, 5 * attempt)
            print(f"  [Transfer interrupted: {exc}] resuming in {wait_s}s...")
            time.sleep(wait_s)

    part_path.replace(tmp_path)
    elapsed = time.time() - t0
    print(
        f"  Finished downloading {tmp_path} "
        f"({tmp_path.stat().st_size / (1024 ** 3):.2f} GB in {elapsed:.1f}s)"
    )
    return tmp_path


def parse_swissprot_idmapping(
    gz_path: Path,
    data_dir: Path,
    dates_parquet_path: Path,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """
    Stream `idmapping_selected.tab.gz`, keeping only PDDB 2 Swiss-Prot entries and
    relevant columns (UniProtKB-AC, UniRef100, UniRef90, UniRef50, NCBI-taxon), and save:
      1. `data/swissprot_idmapping.parquet` (filtered per-protein mapping)
      2. `data/uniref90_clusters.parquet` (cluster_id, member_ids, n_swissprot_members)
    """
    mapping_out_path = data_dir / "swissprot_idmapping.parquet"
    clusters_out_path = data_dir / "uniref90_clusters.parquet"
    if mapping_out_path.exists() and clusters_out_path.exists() and not overwrite:
        print(f"[skip] {mapping_out_path} and {clusters_out_path} already exist")
        return mapping_out_path, clusters_out_path

    dates_df = pl.read_parquet(dates_parquet_path, columns=["id", "resolved_accession"])
    id_to_resolved = dict(
        zip(dates_df["id"].to_list(), dates_df["resolved_accession"].to_list())
    )
    target_accs = set(id_to_resolved.keys()) | set(id_to_resolved.values())
    target_accs_bytes = {acc.encode("ascii") for acc in target_accs}

    print(
        f"Streaming {gz_path} to extract Swiss-Prot rows for {len(target_accs):,} PDDB 2 IDs ..."
    )
    t0 = time.time()

    # Columns in idmapping_selected.tab (0-indexed):
    #   0: UniProtKB-AC, 7: UniRef100, 8: UniRef90, 9: UniRef50, 12: NCBI-taxon
    extracted: dict[str, tuple[str | None, str | None, str | None, str | None]] = {}
    lines_scanned = 0

    decompressor_bin = shutil.which("pigz") or shutil.which("gzip")
    proc: subprocess.Popen | None = None
    stream = None
    try:
        if decompressor_bin is not None:
            cmd = [decompressor_bin, "-dc", str(gz_path)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=16 * 1024 * 1024)
            stream = proc.stdout
        else:
            stream = gzip.open(gz_path, "rb")

        assert stream is not None
        for raw_line in stream:
            lines_scanned += 1
            tab_pos = raw_line.find(b"\t")
            if tab_pos <= 0:
                continue
            acc_b = raw_line[:tab_pos]
            if acc_b in target_accs_bytes:
                cols = raw_line.split(b"\t", 13)
                if len(cols) >= 13:
                    acc_s = acc_b.decode("ascii")
                    ur100 = cols[7].decode("ascii").strip() or None
                    ur90 = cols[8].decode("ascii").strip() or None
                    ur50 = cols[9].decode("ascii").strip() or None
                    taxid = cols[12].decode("ascii").strip() or None
                    extracted[acc_s] = (ur100, ur90, ur50, taxid)
            if lines_scanned % 25_000_000 == 0:
                print(
                    f"  Scanned {lines_scanned:,} lines | matched {len(extracted):,} Swiss-Prot rows "
                    f"({time.time() - t0:.1f}s)"
                )
    finally:
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"Decompressor {decompressor_bin} exited with code {ret}")
        elif stream is not None:
            stream.close()

    print(
        f"  Finished scanning {lines_scanned:,} lines in {time.time() - t0:.1f}s "
        f"| matched {len(extracted):,} accessions."
    )

    mapping_rows: list[dict] = []
    cluster_members: dict[str, list[str]] = {}
    cluster_is_fallback: dict[str, bool] = {}
    fallback_count = 0

    for pid, resolved_acc in id_to_resolved.items():
        rec = extracted.get(resolved_acc) or extracted.get(pid)
        if rec is not None:
            ur100, ur90, ur50, taxid = rec
        else:
            ur100 = ur90 = ur50 = taxid = None

        if ur90:
            cid = ur90
            is_fb = False
        else:
            cid = f"UniRef90_{resolved_acc}"
            is_fb = True
            fallback_count += 1

        mapping_rows.append(
            {
                "id": pid,
                "uniref100_id": ur100,
                "uniref90_id": cid,
                "uniref50_id": ur50,
                "ncbi_taxon_id": taxid,
                "is_uniref90_fallback": is_fb,
            }
        )
        cluster_members.setdefault(cid, []).append(pid)
        cluster_is_fallback[cid] = cluster_is_fallback.get(cid, False) or is_fb

    mapping_df = pl.DataFrame(
        mapping_rows,
        schema={
            "id": pl.String,
            "uniref100_id": pl.String,
            "uniref90_id": pl.String,
            "uniref50_id": pl.String,
            "ncbi_taxon_id": pl.String,
            "is_uniref90_fallback": pl.Boolean,
        },
    ).sort("id")
    mapping_df.write_parquet(mapping_out_path)
    print(f"  Saved {mapping_out_path} ({mapping_df.height:,} rows)")

    cluster_rows = [
        {
            "cluster_id": cid,
            "member_ids": sorted(members),
            "n_swissprot_members": len(members),
            "is_fallback_singleton": cluster_is_fallback[cid],
        }
        for cid, members in sorted(cluster_members.items())
    ]
    clusters_df = pl.DataFrame(
        cluster_rows,
        schema={
            "cluster_id": pl.String,
            "member_ids": pl.List(pl.String),
            "n_swissprot_members": pl.UInt32,
            "is_fallback_singleton": pl.Boolean,
        },
    )
    clusters_df.write_parquet(clusters_out_path)
    print(
        f"  Saved {clusters_out_path} ({clusters_df.height:,} UniRef90 clusters covering "
        f"{len(id_to_resolved):,} PDDB 2 proteins | fallback singletons: {fallback_count:,})"
    )
    return mapping_out_path, clusters_out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download Swiss-Prot publication dates and parse UniRef90 cluster memberships "
            "from UniProt's bulk idmapping_selected.tab.gz into ./data/."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to data directory containing pddb2/",
    )
    parser.add_argument(
        "--tmp-idmapping-path",
        type=Path,
        default=DEFAULT_TMP_IDMAPPING_PATH,
        help="Predefined path on /tmp where idmapping_selected.tab.gz is cached",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing parsed parquet files in ./data/",
    )
    parser.add_argument(
        "--redownload-archive",
        action="store_true",
        help="Force re-downloading idmapping_selected.tab.gz even if already cached on /tmp",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    all_ids = collect_all_pddb2_ids(args.data_dir / "pddb2")
    print(f"Found {len(all_ids):,} unique protein IDs across PDDB 2 datasets.")
    dates_path = download_swissprot_dates(args.data_dir, all_ids, overwrite=args.overwrite)
    gz_path = download_idmapping_selected(
        tmp_path=args.tmp_idmapping_path,
        overwrite=args.redownload_archive,
    )
    parse_swissprot_idmapping(
        gz_path=gz_path,
        data_dir=args.data_dir,
        dates_parquet_path=dates_path,
        overwrite=args.overwrite,
    )

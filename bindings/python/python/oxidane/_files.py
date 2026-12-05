"""Canonical SMILES, tautomer keys and canonical tautomers for whole files."""

import csv
import gzip
import io
import sys
from contextlib import nullcontext
from itertools import islice
from os import PathLike, fspath
from typing import Dict, List, Optional, Sequence, Union

from ._oxidane import canonical_smiles, canonical_tautomer, parent_compound, tautomer_key

COLUMNS = ("canonical_smiles", "tautomer_key", "canonical_tautomer")
# Accepted in `columns` but not written unless asked for.
OPTIONAL_COLUMNS = ("parent",)
REPORTED = 10  # unreadable lines named on stderr per file; the rest are counted


def _open(path, mode):
    if fspath(path) == "-":
        return nullcontext(sys.stdin if mode == "r" else sys.stdout)
    # Reading as utf-8-sig drops the byte-order mark Excel puts first, which
    # would otherwise become part of the first column's name.
    encoding = "utf-8-sig" if mode == "r" else "utf-8"
    if fspath(path).lower().endswith(".gz"):
        return gzip.open(path, mode + "t", encoding=encoding, newline="")
    return open(path, mode, encoding=encoding, newline="")


def _delimiter(path):
    name = fspath(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".csv"):
        return ","
    if name.endswith(".tsv"):
        return "\t"
    return None  # .smi and anything else: whitespace-separated


def _rows(handle, delimiter):
    """Non-empty rows, each with the line it ends on."""
    if delimiter is None:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, line.split()
    else:
        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            if row:
                yield reader.line_num, row


def process_file(
    input: Union[str, PathLike],
    output: Union[str, PathLike],
    *,
    columns: Sequence[str] = COLUMNS,
    smiles_column: Union[int, str] = 0,
    header: Optional[bool] = None,
    delimiter: Optional[str] = None,
    carbon_endpoints: bool = False,
    ionizable_endpoints: bool = False,
    parent: bool = False,
    threads: Optional[int] = None,
    errors: str = "keep",
    check_valence: bool = False,
    chunk_size: int = 100_000,
) -> Dict[str, int]:
    r"""Append canonical SMILES, tautomer keys and canonical tautomers to every row
    of a CSV, TSV or SMILES file.

    Each output row is the input row followed by one field per entry of
    ``columns`` (``canonical_smiles``, ``tautomer_key``, ``canonical_tautomer``,
    and ``parent`` on request). Rows are read ``chunk_size`` at a time and each
    chunk runs on every core, so files of any size stream through in bounded
    memory.

    The delimiter follows the extension unless given: ``,`` for .csv, tab for
    .tsv, whitespace for .smi and anything else. A ``.gz`` suffix compresses
    that side, and ``-`` reads standard input or writes standard output.
    ``smiles_column`` is a 0-based index or a column name (which implies a
    header row). Unreadable SMILES are handled as ``errors`` says, as in
    :func:`canonical_smiles`; with ``"keep"`` they are copied into each field
    and reported on stderr. ``parent=True`` computes every column from the
    record's parent compound (see :func:`parent_compound`). Returns
    ``{"rows": ..., "unparsed": ...}``.

    >>> import oxidane as ox, os, tempfile
    >>> folder = tempfile.mkdtemp()
    >>> source, target = os.path.join(folder, "in.csv"), os.path.join(folder, "out.csv")
    >>> _ = open(source, "w").write("id,smiles\n1,Oc1ccccn1\n")
    >>> ox.process_file(source, target, smiles_column="smiles")
    {'rows': 1, 'unparsed': 0}
    >>> import csv
    >>> row = list(csv.reader(open(target)))[1]
    >>> row[2], row[4]
    ('Oc1ncccc1', 'O=c1[nH]cccc1')
    """
    unknown = [name for name in columns if name not in COLUMNS + OPTIONAL_COLUMNS]
    if unknown:
        raise ValueError(
            f"unknown columns {unknown}; choose from {list(COLUMNS + OPTIONAL_COLUMNS)}")
    if errors not in ("keep", "none", "raise"):
        raise ValueError('errors must be "keep", "none" or "raise"')
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if header is None:
        header = isinstance(smiles_column, str)
    rules = {"carbon_endpoints": carbon_endpoints,
             "ionizable_endpoints": ionizable_endpoints}
    functions = {
        "canonical_smiles": lambda batch: canonical_smiles(batch, threads=threads, errors="none",
                                                          check_valence=check_valence),
        # The key always pools the whole record; `ionizable_endpoints` is
        # about the canonical tautomer.
        "tautomer_key": lambda batch: tautomer_key(batch, threads=threads, errors="none",
                                                  check_valence=check_valence,
                                                  carbon_endpoints=carbon_endpoints),
        "canonical_tautomer": lambda batch: canonical_tautomer(
            batch, threads=threads, errors="none", check_valence=check_valence, **rules),
    }
    read_delimiter = delimiter if delimiter is not None else _delimiter(input)
    write_delimiter = delimiter if delimiter is not None else (_delimiter(output) or "\t")

    rows_written = unparsed = 0
    with _open(input, "r") as source, _open(output, "w") as sink:
        rows = _rows(source, read_delimiter)
        writer = csv.writer(sink, delimiter=write_delimiter, lineterminator="\n")
        if header:
            _, names = next(rows, (0, None))
            if names is None:
                return {"rows": 0, "unparsed": 0}
            if isinstance(smiles_column, str):
                if smiles_column not in names:
                    raise ValueError(f"no column named {smiles_column!r} in the header {names}")
                smiles_column = names.index(smiles_column)
            writer.writerow(list(names) + list(columns))
        assert isinstance(smiles_column, int)
        while True:
            chunk = list(islice(rows, chunk_size))
            if not chunk:
                break
            batch = [row[smiles_column] if smiles_column < len(row) else "" for _, row in chunk]
            source_batch = batch
            if parent or "parent" in columns:
                parents = parent_compound(batch, threads=threads, errors="none",
                                          check_valence=check_valence)
                if parent:
                    source_batch = parents
            results: List[List[Optional[str]]] = [
                (parents if name == "parent" else functions[name](source_batch))  # type: ignore[misc]
                for name in columns
            ]
            report = io.StringIO()
            for index, (line, row) in enumerate(chunk):
                answers = [result[index] for result in results]
                if columns and answers[0] is None:
                    unparsed += 1
                    message = f"cannot read SMILES {batch[index]!r} on line {line}"
                    if errors == "raise":
                        raise ValueError(f"{fspath(input)}: {message}")
                    if errors == "keep":
                        if unparsed <= REPORTED:
                            report.write(
                                f"oxidane: {fspath(input)}: {message}, kept as it was\n")
                        answers = [batch[index]] * len(answers)
                    else:
                        answers = [""] * len(answers)
                writer.writerow(list(row) + answers)
            rows_written += len(chunk)
            if report.tell():
                sys.stderr.write(report.getvalue())
    if errors == "keep" and unparsed > REPORTED:
        sys.stderr.write(f"oxidane: {fspath(input)}: {unparsed - REPORTED} more unreadable "
                         "SMILES kept as they were\n")
    return {"rows": rows_written, "unparsed": unparsed}

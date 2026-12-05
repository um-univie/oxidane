"""Time oxidane against RDKit from SMILES to Morgan fingerprints, MACCS keys,
canonical SMILES and ten descriptors.

usage: python rdkit_comparison.py SMILES_FILE THREADS REPETITIONS

SMILES_FILE has one record per line with the SMILES in the last tab-separated
field. Needs `pip install oxidane rdkit`. Prints the best of REPETITIONS runs
for RDKit in a Python loop, oxidane on one thread and oxidane on THREADS
threads. The numbers in docs/*.md come from 100,000 random PubChem compounds.
"""
import statistics, sys, time
import oxidane as ox
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, Crippen, rdMolDescriptors, Lipinski
RDLogger.DisableLog("rdApp.*")

path, threads, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
smiles = [line.rstrip("\n").split("\t")[-1].strip() for line in open(path)]
n = len(smiles)

def best(f):
    times = []
    for _ in range(reps):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return min(times)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def rd_parse(): return [Chem.MolFromSmiles(s) for s in smiles]
def rd_morgan(): return [gen.GetFingerprint(m) if m else None for m in rd_parse()]
def rd_morgan_mt():
    mols = [m for m in rd_parse() if m]
    return gen.GetFingerprints(mols, numThreads=threads)
def rd_maccs(): return [MACCSkeys.GenMACCSKeys(m) if m else None for m in rd_parse()]
def rd_canon(): return [Chem.MolToSmiles(m) if m else None for m in rd_parse()]
def rd_desc():
    out = []
    for m in rd_parse():
        if m is None: out.append(None); continue
        out.append((Descriptors.MolWt(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), Lipinski.NumHDonors(m),
                    Lipinski.NumHAcceptors(m), rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumRings(m),
                    m.GetNumHeavyAtoms(), rdMolDescriptors.CalcFractionCSP3(m), Chem.GetFormalCharge(m)))
    return out

rows = [
    ("parse", rd_parse, None, None),
    ("Morgan r2 2048", rd_morgan, lambda: ox.morgan_fingerprint(smiles, threads=1), lambda: ox.morgan_fingerprint(smiles, threads=threads)),
    ("MACCS", rd_maccs, lambda: ox.maccs_keys(smiles, threads=1), lambda: ox.maccs_keys(smiles, threads=threads)),
    ("canonical SMILES", rd_canon, lambda: ox.canonical_smiles(smiles, threads=1, errors="none"), lambda: ox.canonical_smiles(smiles, threads=threads, errors="none")),
    ("10 descriptors", rd_desc, lambda: ox.descriptors(smiles, threads=1), lambda: ox.descriptors(smiles, threads=threads)),
]
print(f"{n} SMILES, best of {reps}, {threads} threads for the parallel column")
print(f"{'task':18s} {'RDKit 1 thr':>12s} {'oxidane 1 thr':>14s} {'oxidane '+str(threads)+' thr':>14s}")
for name, rd, ox1, oxn in rows:
    r = best(rd)
    a = best(ox1) if ox1 else float("nan")
    b = best(oxn) if oxn else float("nan")
    print(f"{name:18s} {r:12.2f} {a:14.2f} {b:14.2f}", flush=True)
r = best(rd_morgan_mt)
print(f"{'Morgan, RDKit '+str(threads)+' thr fp (parse 1 thr)':18s} {r:.2f}")
bad_rd = sum(m is None for m in rd_parse()); bad_ox = sum(f is None for f in ox.morgan_fingerprint(smiles))
print(f"unreadable: RDKit {bad_rd}, oxidane {bad_ox}")

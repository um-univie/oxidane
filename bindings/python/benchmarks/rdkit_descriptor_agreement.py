"""How often oxidane.descriptors agrees with RDKit, descriptor by descriptor.

usage: python rdkit_descriptor_agreement.py SMILES_FILE

Same input format as rdkit_comparison.py. Prints the share of molecules on
which each value agrees and one example where it does not.
"""
import sys, oxidane as ox
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, Lipinski
RDLogger.DisableLog("rdApp.*")
smiles=[l.rstrip("\n").split("\t")[-1].strip() for l in open(sys.argv[1])]
ours=ox.descriptors(smiles)
keys={"molecular_weight":(Descriptors.MolWt,0.01),"crippen_log_p":(Crippen.MolLogP,0.01),"tpsa":(rdMolDescriptors.CalcTPSA,0.01),
"num_h_donors":(Lipinski.NumHDonors,0),"num_h_acceptors":(Lipinski.NumHAcceptors,0),"rotatable_bond_count":(rdMolDescriptors.CalcNumRotatableBonds,0),
"ring_count":(rdMolDescriptors.CalcNumRings,0),"num_heavy_atoms":(lambda m:m.GetNumHeavyAtoms(),0),"fraction_csp3":(rdMolDescriptors.CalcFractionCSP3,0.001),"formal_charge":(Chem.GetFormalCharge,0)}
n=0; agree={k:0 for k in keys}; ex={}
for s,o in zip(smiles,ours):
    m=Chem.MolFromSmiles(s)
    if m is None or o is None: continue
    n+=1
    for k,(f,tol) in keys.items():
        r=f(m)
        if abs(o[k]-r)<=tol+1e-9: agree[k]+=1
        else: ex.setdefault(k,(s,o[k],r))
print("compared",n)
for k in keys: print(f"{k:22s} {agree[k]/n*100:6.2f}%  e.g. {ex.get(k)}")

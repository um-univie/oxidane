# Oxidane Cookbook

Recipes for common cheminformatics tasks in Rust, each one a complete program.
`cargo test --doc` compiles and runs every block, so the code and the numbers
in it match the current release. The recipes use the default features, except
the isomer generator in recipe 13, which needs the `surge` feature, and the
reaction networks of recipe 15, which need the `network` feature. Training
or running neural-network models needs the `ml` feature. Preparing data for
them does not.

The Python bindings have their own cookbook, `bindings/python/COOKBOOK.md`.

## Contents

1. [Drug-likeness filters](#1-drug-likeness-filters)
2. [Substructure queries](#2-substructure-queries)
3. [Canonical SMILES and tautomer keys](#3-canonical-smiles-and-tautomer-keys)
4. [Parent compounds and ion masses](#4-parent-compounds-and-ion-masses)
5. [Fingerprints and similarity](#5-fingerprints-and-similarity)
6. [Scaffolds](#6-scaffolds)
7. [Common cores of a compound series](#7-common-cores-of-a-compound-series)
8. [Queries written from molecules](#8-queries-written-from-molecules)
9. [Stereocentres and stereo editing](#9-stereocentres-and-stereo-editing)
10. [3D conformers](#10-3d-conformers)
11. [Reaction templates](#11-reaction-templates)
12. [Depictions and highlights](#12-depictions-and-highlights)
13. [Isomers from a molecular formula](#13-isomers-from-a-molecular-formula)
14. [Machine-learning data preparation](#14-machine-learning-data-preparation)
15. [Reaction networks](#15-reaction-networks)

## Good practice

**Parse once and keep the graph.** Parsing and ring perception cost more than
most single queries. Parse each input SMILES once, keep the `MolecularGraph`
and run every descriptor, query and fingerprint on it. For many SMARTS queries
against one molecule, build a `MoleculeMatchContext` once (recipe 2).

**Handle errors in production code.** The recipes call `unwrap()` because
their inputs are known to be valid. Real input contains SMILES that do not
parse, valences no element allows and isotopes without a tabulated mass.
Return the error with `?`, or count and skip such records, and check
`is_finite()` on masses (recipe 1).

**Compare like with like.** Canonical SMILES, tautomer keys and fingerprints
are only comparable when both sides come from the same options and the same
oxidane version. Store the version next to any key you persist. Oxidane's
circular fingerprints follow ECFP's construction, but their bits differ from
those of other toolkits, so a Tanimoto threshold tuned on RDKit fingerprints
does not carry over.

**Give long searches a time budget.** A maximum common substructure search
over large or symmetric molecules can take minutes. Pass a timeout and check
`timed_out` on the result: a timed-out core is still common to every molecule,
but a larger one may exist (recipe 7).

**Expect identical output on any number of threads.** The batch functions and
the isomer generator return the same results in the same order whether they
run on one thread or many, so a thread count never needs to be part of a
reproducibility record.

---

## 1. Drug-likeness filters

Lipinski's rule of five and Veber's criteria flag compounds whose size,
polarity or flexibility is unusual for an oral drug. They are heuristics for
triaging a library and say nothing about the efficacy, safety or
bioavailability of an individual compound.

| Property | Limit |
|---|---|
| Molecular weight | ≤ 500 Da |
| Wildman-Crippen logP | ≤ 5 |
| Hydrogen-bond donors | ≤ 5 |
| Hydrogen-bond acceptors | ≤ 10 |
| Rotatable bonds | ≤ 10 |
| Topological polar surface area | ≤ 140 Å² |

Acceptors follow [RDKit's NumHBA rules](https://github.com/rdkit/rdkit/blob/master/Code/GraphMol/Descriptors/Lipinski.cpp),
so paracetamol has two: the phenol and carbonyl oxygens, but not the amide
nitrogen. Donors are N and O atoms that carry hydrogen. Masses use the stated
isotopes. A nuclide without a tabulated mass makes the molecular weight NaN,
which every comparison then fails, so the filter below rejects it explicitly.

```rust
use oxidane::prelude::*;

struct Properties {
    weight: f64,
    log_p: f64,
    donors: usize,
    acceptors: usize,
    rotatable_bonds: usize,
    polar_surface_area: f64,
}

fn properties(smiles: &str) -> Option<Properties> {
    let molecule = MolecularGraph::from_smiles_single(smiles).ok()?;
    Some(Properties {
        weight: molecule.molecular_weight(),
        log_p: molecule.crippen_log_p(),
        donors: molecule.number_of_hydrogen_bond_donors(),
        acceptors: molecule.number_of_hydrogen_bond_acceptors(),
        rotatable_bonds: molecule.rotatable_bond_count(),
        polar_surface_area: molecule.topological_polar_surface_area(),
    })
}

fn passes(p: &Properties) -> bool {
    p.weight.is_finite()
        && p.weight <= 500.0
        && p.log_p <= 5.0
        && p.donors <= 5
        && p.acceptors <= 10
        && p.rotatable_bonds <= 10
        && p.polar_surface_area <= 140.0
}

fn main() {
    let paracetamol = properties("CC(=O)Nc1ccc(O)cc1").unwrap();
    assert!(passes(&paracetamol));
    assert!((paracetamol.weight - 151.16).abs() < 0.05);
    assert_eq!(paracetamol.donors, 2); // phenol OH and amide NH
    assert_eq!(paracetamol.acceptors, 2); // phenol O and carbonyl O
    assert_eq!(paracetamol.rotatable_bonds, 1); // the N-aryl bond; amide C-N bonds do not count

    // A SMILES that does not parse yields None rather than a panic.
    assert!(properties("C1CC").is_none());
}
```

---

## 2. Substructure queries

Oxidane reads SMARTS and the CxSMARTS extensions. A match is a monomorphism:
every query atom and bond maps onto a distinct molecule atom and bond, and the
molecule may have more. `contains_smarts` parses and matches in one call. When
one molecule meets many queries, parse the queries once and share a
`MoleculeMatchContext`, which computes ring membership and aromaticity a single
time. The same methods work on a `MolecularGeometry` through its stored topology.
Convert it with `to_graph()` once before a loop of queries.

```rust
use oxidane::prelude::*;
use oxidane::io::{MoleculeMatchContext, parse_cxsmarts};

fn main() {
    // Penicillin G, with its four-membered beta-lactam ring.
    let penicillin = MolecularGraph::from_smiles_single(
        "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
    )
    .unwrap();

    // One query, one call.
    assert!(penicillin.contains_smarts("[C&r4](=O)[N&r4]").unwrap());

    // Many queries: parse each once, analyse the molecule once.
    let context = MoleculeMatchContext::new(&penicillin);
    let beta_lactam = parse_cxsmarts("[C&r4](=O)[N&r4]").unwrap();
    let carboxylic_acid = parse_cxsmarts("[CX3](=O)[OX2H1]").unwrap();
    let phenyl = parse_cxsmarts("c1ccccc1").unwrap();
    let thioether = parse_cxsmarts("[#6][SX2][#6]").unwrap();
    for query in [&beta_lactam, &carboxylic_acid, &phenyl, &thioether] {
        assert!(query.matches_with(&penicillin, &context));
    }

    // Matches list molecule atoms in query order. The beta-lactam occurs once.
    let matches = beta_lactam.find_matches_with(&penicillin, &context);
    assert_eq!(matches.len(), 1);
}
```

---

## 3. Canonical SMILES and tautomer keys

The same compound arrives with different atom orders, Kekulé structures and
tautomers. Canonical SMILES removes the first two differences. Tautomer keys
remove the third, by erasing where mobile protons and the bond orders between
them sit while keeping the totals.

### Canonical SMILES

```rust
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

fn main() {
    // Aspirin written from the acetyl group and from the acid.
    let a = canonicalize_and_sort_smiles("CC(=O)Oc1ccccc1C(=O)O", false).unwrap();
    let b = canonicalize_and_sort_smiles("O=C(C)Oc1ccccc1C(O)=O", false).unwrap();
    assert_eq!(a, b);
}
```

### Tautomer keys

Whether 2-pyridone and 2-hydroxypyridine count as one compound is a choice of
identity rules. For registration and deduplication they usually do. The key is
an opaque, versioned string: it is not a valid SMILES and not a prediction of
the dominant tautomer. The default rules move protons between heteroatoms.
Carbon endpoints (keto-enol) are opt-in.

```rust
use oxidane::prelude::*;
use oxidane::molecule::tautomer::{TautomerRules, tautomer_key};

fn main() {
    let pyridone = MolecularGraph::from_smiles_single("O=c1[nH]cccc1").unwrap();
    let hydroxypyridine = MolecularGraph::from_smiles_single("Oc1ncccc1").unwrap();
    let rules = TautomerRules::new();
    assert_eq!(tautomer_key(&pyridone, &rules), tautomer_key(&hydroxypyridine, &rules));
}
```

---

## 4. Parent compounds and ion masses

Spectral libraries and compound registries record one compound in many forms:
as a hydrochloride, as a sodium salt drawn with a bond to sodium, as the
protonated cation. `parent_smiles` reduces every form to the neutral parent
M, as canonical SMILES. The module documentation of
`oxidane::molecule::mass_spec` lists each step.

For mass spectrometry the charge matters as well. `monoisotopic_mass` sums
neutral atoms. `ion_mass` subtracts one electron per positive charge, which
moves an `[M+H]+` ion by 0.55 mDa, or 2.8 ppm at m/z 195.

```rust
use oxidane::prelude::*;
use oxidane::molecule::mass_spec::{ParentOptions, ion_mass, parent_smiles};

fn main() {
    let parent = |smiles| parent_smiles(smiles, &ParentOptions::default()).unwrap();

    // Propranolol as the free base and as its hydrochloride, in two spellings.
    let free_base = parent("CC(C)NCC(O)COc1cccc2ccccc12");
    assert_eq!(parent("CC(C)NCC(O)COc1cccc2ccccc12.Cl"), free_base);
    assert_eq!(parent("CC(C)[NH2+]CC(O)COc1cccc2ccccc12.[Cl-]"), free_base);
    // Sodium acetate drawn with an O-Na bond is acetic acid.
    assert_eq!(parent("CC(=O)O[Na]"), parent("CC(=O)O"));

    // Caffeine and its [M+H]+ ion.
    let caffeine = MolecularGraph::from_smiles_single("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();
    let protonated = MolecularGraph::from_smiles_single("Cn1c[nH+]c2c1c(=O)n(C)c(=O)n2C").unwrap();
    assert!((caffeine.monoisotopic_mass() - 194.080376).abs() < 1e-5);
    assert!((ion_mass(&protonated) - 195.087652).abs() < 1e-5);
    // The neutral-atom sum overstates the ion by one electron mass.
    let neutral_sum = protonated.monoisotopic_mass();
    assert!((neutral_sum - ion_mass(&protonated) - 0.000549).abs() < 1e-5);
}
```

---

## 5. Fingerprints and similarity

Oxidane computes circular (ECFP-like), MACCS, atom-pair, topological-torsion
and MinHash fingerprints. The circular fingerprint below uses radius 2, which
corresponds to ECFP4, folded to 2048 bits. Codeine is morphine with one
O-methyl group, and the two share most environments. Diazepam shares almost
none. A useful similarity threshold depends on the fingerprint and the
question, so calibrate it on compounds whose relationship you know.

The stereostructures follow PubChem
([morphine](https://pubchem.ncbi.nlm.nih.gov/compound/5288826),
[codeine](https://pubchem.ncbi.nlm.nih.gov/compound/5284371)).

```rust
use oxidane::prelude::*;
use oxidane::molecule::fingerprint::{circular_fingerprint, maccs_keys};

fn main() {
    let morphine = MolecularGraph::from_smiles_single(
        "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O",
    )
    .unwrap();
    let codeine = MolecularGraph::from_smiles_single(
        "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)O[C@H]3[C@H](C=C4)O",
    )
    .unwrap();
    let diazepam =
        MolecularGraph::from_smiles_single("CN1C(=O)CN=C(c2ccccc2)c3cc(Cl)ccc13").unwrap();

    let ecfp4 = |m: &MolecularGraph| circular_fingerprint(m, 2).fingerprint.fold(2048);
    let close = ecfp4(&morphine).tanimoto(&ecfp4(&codeine));
    let distant = ecfp4(&morphine).tanimoto(&ecfp4(&diazepam));
    assert!((close - 0.778).abs() < 0.001);
    assert!((distant - 0.103).abs() < 0.001);

    // MACCS keys are coarser and rate the pair more similar still.
    assert!(maccs_keys(&morphine).tanimoto(&maccs_keys(&codeine)) > 0.85);
}
```

---

## 6. Scaffolds

The Bemis-Murcko scaffold keeps the rings, the linkers between them and atoms
double-bonded to either, and removes the side chains. The framework goes one
step further and turns every atom into carbon and every bond into a single
bond. Scaffold keys group a series and keep whole series on one side of a
train/test split (recipe 14).

```rust
use oxidane::prelude::*;
use oxidane::molecule::scaffold::{murcko_framework, murcko_scaffold, scaffold_key};

fn main() {
    let imatinib = MolecularGraph::from_smiles_single(
        "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc4nccc(n4)c5cccnc5",
    )
    .unwrap();

    let key = scaffold_key(&imatinib); // a SMILES string, for grouping
    assert!(!key.is_empty());

    let scaffold = murcko_scaffold(&imatinib);
    assert!(scaffold.len() < imatinib.len());

    let framework = murcko_framework(&imatinib);
    assert!(framework.atomic_numbers().iter().all(|&z| z == 6 || z == 1));
}
```

---

## 7. Common cores of a compound series

`find_common_core` returns the largest substructure shared by every molecule,
in the first molecule's atom indices. The options decide what counts as the
same. For a chemist's core, compare elements and let aromatic bonds match
single ones, keep ring atoms on rings, keep rings whole and ask for one
connected piece. The default options instead give the plain maximum common
edge subgraph.

`CommonCore::smarts` writes the core as a query that each input molecule
matches, which makes it reusable for searching a larger library. Give the
search a time budget and check `timed_out`: a timed-out core is common to all
molecules, but a larger one may exist.

```rust
use oxidane::prelude::*;
use oxidane::graph_algorithms::mcsplit::{
    self, AtomComparison, BondComparison, McsOptions,
};
use oxidane::io::parse_cxsmarts;
use std::time::Duration;

fn main() {
    // Paracetamol, phenacetin and paracetamol acetate.
    let series: Vec<MolecularGraph> =
        ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1", "CC(=O)Nc1ccc(OC(C)=O)cc1"]
            .iter()
            .map(|s| MolecularGraph::from_smiles_single(s).unwrap())
            .collect();

    let options = McsOptions {
        atoms: AtomComparison::Elements,
        bonds: BondComparison::AromaticAsSingle,
        ring_matches_ring_only: true,
        complete_rings_only: true,
        connected: true,
    };
    let core = mcsplit::find_common_core(&series, &options, Some(Duration::from_secs(10)))
        .expect("the series shares at least one bond");
    assert!(!core.timed_out);
    // The 4-acetamidophenol skeleton: 11 heavy atoms, 11 bonds.
    assert_eq!(core.reference_atoms.len(), 11);
    assert_eq!(core.reference_bonds.len(), 11);

    // As a query, the core finds every member of the series.
    let (smarts, _query_to_reference) = core.smarts(&series[0], &options);
    let query = parse_cxsmarts(&smarts).unwrap();
    assert!(series.iter().all(|molecule| molecule.contains(&query)));

    // For two molecules, the maximum common edge subgraph is a single call.
    let pair = mcsplit::find_maximum_common_edge_subgraph(&series[0], &series[1]).unwrap();
    assert_eq!(pair.bond_mapping.len(), 11);
}
```

---

## 8. Queries written from molecules

`MolecularGraph::to_smarts` writes a query whose atom `i` is graph atom `i`, so
a match maps query positions straight back to the molecule you started from.
The query constrains element, formal charge, stated isotopes and bond orders,
and keeps atom and double-bond stereo unless `drop_stereo` is set. It writes
every atom, explicit hydrogens included. To query a fragment, extract the
atoms you want first. The text is deterministic for a given atom order but not
canonical.

```rust
use oxidane::prelude::*;
use oxidane::io::parse_cxsmarts;

fn main() {
    // L-alanine, with explicit hydrogens after parsing.
    let alanine = MolecularGraph::from_smiles_single("C[C@@H](C(=O)O)N").unwrap();

    let with_stereo = alanine.to_smarts(false).unwrap();
    let without_stereo = alanine.to_smarts(true).unwrap();
    assert!(with_stereo.contains("@"));
    assert!(!without_stereo.contains("@"));

    // Query atom i is molecule atom i, so the identity mapping is a match.
    let query = parse_cxsmarts(&with_stereo).unwrap();
    assert!(alanine.contains(&query));

    // D-alanine fails the stereo query and passes the one without stereo.
    let d_alanine = MolecularGraph::from_smiles_single("C[C@H](C(=O)O)N").unwrap();
    assert!(!d_alanine.contains(&query));
    assert!(d_alanine.contains(&parse_cxsmarts(&without_stereo).unwrap()));
}
```

---

## 9. Stereocentres and stereo editing

`tetrahedral_stereocentres` lists every atom that could carry a tetrahedral
configuration, whether or not the input specified one, with its CIP label
where the configuration is known. A centre that is present but unassigned
marks a record whose stereochemistry is incomplete, which matters before
deduplicating or before generating 3D structures.

Configurations are stored per atom as `ChiralClass::TH(1)` or `TH(2)`,
relative to the atom's neighbours in index order. `remove_stereochemistry`
clears all of them, for example to compare constitutions.

```rust
use oxidane::prelude::*;
use oxidane::molecule::chirality::ChiralClass;
use oxidane::molecule::cip::CipConfig;

fn main() {
    // L-alanine is (S)-alanine.
    let alanine = MolecularGraph::from_smiles_single("C[C@@H](C(=O)O)N").unwrap();
    let centres = alanine.tetrahedral_stereocentres(true);
    assert_eq!(centres.len(), 1);
    assert_eq!(centres[0].atom, 1);
    assert!(centres[0].assigned);
    assert_eq!(centres[0].cip, Some(CipConfig::S));

    // Racemic ibuprofen: the centre exists, but no configuration is given.
    let ibuprofen = MolecularGraph::from_smiles_single("CC(C)Cc1ccc(cc1)C(C)C(=O)O").unwrap();
    let unassigned = ibuprofen.tetrahedral_stereocentres(true);
    assert_eq!(unassigned.len(), 1);
    assert!(!unassigned[0].assigned);
    assert!(ibuprofen.tetrahedral_stereocentres(false).is_empty());

    // Clear the configuration, then set the other one.
    let mut flat = alanine.clone();
    flat.remove_stereochemistry();
    assert_eq!(flat.to_smiles(), "CC(C(=O)O)N");
    flat.initialize_chiral_classes();
    flat.chiral_classes_mut().unwrap()[1] = ChiralClass::TH(1);
    assert_eq!(flat.tetrahedral_stereocentres(false)[0].cip, Some(CipConfig::R));
}
```

---

## 10. 3D conformers

Distance geometry turns the connection table into coordinates: it derives
lower and upper bounds on every interatomic distance, embeds them by
multidimensional scaling and refines the result against chiral volumes. By
default the best of several trials is then relaxed with MMFF94, or with UFF
where MMFF94 has no parameters. `EmbedConfig::fast()` runs one trial, which
suits large libraries. The result is one plausible conformer, not the global
minimum or the populated structure.

```rust
use oxidane::prelude::*;

fn main() {
    let caffeine = MolecularGraph::from_smiles_single("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();

    let conformer = caffeine.embed_3d().unwrap();
    assert_eq!(conformer.positions.len(), caffeine.len());

    let quick = caffeine.embed_3d_with_config(&EmbedConfig::fast()).unwrap();
    assert_eq!(quick.positions.len(), caffeine.len());
}
```

---

## 11. Reaction templates

A reaction SMARTS rewrites mapped atoms: bonds, charges and elements change as
the template says, and hydrogen counts are recomputed on the atoms it touches.
Every template atom needs its own map number, because unmapped reagents and
byproducts are not inferred. Each result from `apply_to` holds the whole
rewritten graph, so disconnected products come back as one molecule.
`check_mass_conservation` catches templates that create or lose atoms. A
template is a graph rewrite and predicts neither feasibility nor yield.

```rust
use oxidane::prelude::*;
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::molecule::reaction::ReactionSmarts;

fn main() {
    // Carboxylic acid + primary amine -> amide + water.
    let amide_coupling =
        ReactionSmarts::parse("[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]")
            .unwrap();
    assert!(amide_coupling.check_mass_conservation().is_ok());

    let benzoic_acid = MolecularGraph::from_smiles_single("c1ccccc1C(=O)O").unwrap();
    let methylamine = MolecularGraph::from_smiles_single("CN").unwrap();
    let products = amide_coupling.apply_to(&[&benzoic_acid, &methylamine]);
    assert!(!products.is_empty());

    // N-methylbenzamide and water, as two components of one result.
    let expected = canonicalize_and_sort_smiles("c1ccccc1C(=O)NC.O", false).unwrap();
    for product in products {
        assert_eq!(canonicalize_and_sort_smiles(&product.to_smiles(), false).unwrap(), expected);
    }
}
```

`to_svg` draws the template as a scheme of reactant and product patterns, with
the changed atoms and bonds coloured. `to_its_svg` draws both sides as one graph,
the imaginary transition state, in which formed, broken and changed bonds are
marked. `apply_to_svg` draws every outcome for given reactants. Bonds whose order
the template leaves open are dotted.

```rust
use oxidane::prelude::*;
use oxidane::molecule::draw::ReactionDrawOptions;
use oxidane::molecule::reaction::ReactionSmarts;

fn main() {
    let diels_alder = ReactionSmarts::parse(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]1",
    )
    .unwrap();
    assert!(diels_alder.to_svg().starts_with("<svg"));
    assert!(diels_alder.to_its_svg().starts_with("<svg"));

    // The same graph as data.
    let graph = diels_alder.to_its_graph();
    assert_eq!(graph.atoms().len(), 6);

    let butadiene = MolecularGraph::from_smiles_single("C=CC=C").unwrap();
    let ethene = MolecularGraph::from_smiles_single("C=C").unwrap();
    let options = ReactionDrawOptions::scheme();
    let outcomes = diels_alder.apply_to_svg(&[&butadiene, &ethene], &options);
    assert!(outcomes.starts_with("<svg"));
}
```

---

## 12. Depictions and highlights

`to_svg` lays out the molecule with ring templates and tetrahedral wedges and
returns a self-contained SVG. `DrawOptions` sets size and style. Highlights
colour atoms and bonds, for example the atoms a query matched, and can attach
notes or replace labels. Crowded bridged systems and macrocycles get a
best-effort layout, and allene and square-planar stereo are not drawn, so look
at complex structures before publishing a drawing.

```rust
use oxidane::prelude::*;
use oxidane::io::parse_cxsmarts;
use oxidane::molecule::draw::{Highlights, Rgb};

fn main() {
    let aspirin = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").unwrap();

    let svg = aspirin.to_svg();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));

    let options = DrawOptions { width: 800, height: 600, font_size: 18.0, ..Default::default() };
    assert!(aspirin.to_svg_with_options(&options).contains("width=\"800\""));

    // Colour the ester the query finds. Bonds between two highlighted atoms
    // of the same colour are highlighted with them.
    let ester = parse_cxsmarts("[CX3](=O)[OX2][c]").unwrap();
    let atoms = &ester.find_matches(&aspirin)[0];
    let highlights = Highlights {
        atoms: atoms.iter().map(|&atom| (atom, Rgb(120, 190, 255))).collect(),
        atom_notes: vec![(atoms[0], "ester".to_string())],
        ..Default::default()
    };
    let highlighted = aspirin.to_svg_with_highlights(&DrawOptions::default(), &highlights);
    assert!(highlighted.contains("#78beff") && highlighted.contains("ester"));

    // Bridged cages such as camphor draw more cleanly with cleanup enabled.
    let camphor = MolecularGraph::from_smiles_single("CC1(C)C2CCC1(C)C(=O)C2").unwrap();
    let cleaned = DrawOptions { cleanup: true, ..Default::default() };
    assert!(camphor.to_svg_with_options(&cleaned).starts_with("<svg"));
}
```

---

## 13. Isomers from a molecular formula

With the `surge` feature, `oxidane::surge` enumerates every constitutional
isomer of a formula. It is a port of surge 2.0 (McKay, Yirik and Steinbeck,
*J. Cheminform.* 14, 24 (2022)) and gives the same molecules in the same order
as the C program. `IsomerOptions` carries surge's restrictions: ring counts by
size, no triple bonds, planarity, forbidden substructures and the removal of
duplicate Kekulé structures. Counts grow steeply with size, so count before
you generate: C6H6 has 217 isomers, C9H9NO2 has 467 million.

`for_each_isomer` hands out borrowed views and is the fast path.
`isomers` builds a `MolecularGraph` for each one, which costs memory for large
sets. This module is under the Apache License 2.0, unlike the rest of oxidane.

```rust
#[cfg(feature = "surge")]
fn isomers() {
    use oxidane::molecular_formula::MolecularFormula;
    use oxidane::surge::IsomerOptions;
    use std::ops::ControlFlow;

    let benzene: MolecularFormula = "C6H6".parse().unwrap();
    assert_eq!(benzene.isomer_count().unwrap(), 217);

    // No three-membered rings and no triple bonds.
    let restricted = IsomerOptions {
        three_cycles: Some((0, Some(0))),
        no_triple_bonds: true,
        ..Default::default()
    };
    assert_eq!(benzene.isomer_count_with(&restricted).unwrap(), 40);

    // The first five isomers of C4H6, as SMILES, then stop.
    let butyne: MolecularFormula = "C4H6".parse().unwrap();
    let mut first = Vec::new();
    butyne
        .for_each_isomer(|isomer| {
            first.push(isomer.smiles());
            if first.len() == 5 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        })
        .unwrap();
    assert_eq!(first.len(), 5);

    // The same set on four threads, in the same order.
    let parallel = IsomerOptions { threads: 4, ..Default::default() };
    assert_eq!(butyne.isomers_with(&parallel).unwrap().len(), 9);
}

fn main() {
    #[cfg(feature = "surge")]
    isomers();
}
```

---

## 14. Machine-learning data preparation

### Scaffold splits

A random split puts close analogues on both sides and overstates how well a
model generalises to new chemistry. A scaffold split keeps each scaffold group
on one side. Whole groups move together, so the realised fractions only
approximate the requested ones.

```rust
use oxidane::prelude::*;
use oxidane::ml::split::{Fractions, scaffold_split};
use oxidane::molecule::scaffold::scaffold_key;

fn main() {
    let smiles = [
        "CC(=O)Nc1ccc(O)cc1",          // paracetamol, benzene scaffold
        "CC(=O)Oc1ccccc1C(=O)O",       // aspirin, benzene scaffold
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  // ibuprofen, benzene scaffold
        "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O", // morphine
        "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)O[C@H]3[C@H](C=C4)O", // codeine
    ];
    let keys: Vec<String> = smiles
        .iter()
        .map(|s| scaffold_key(&MolecularGraph::from_smiles_single(s).unwrap()))
        .collect();

    let split = scaffold_split(&keys, Fractions::new(0.8, 0.0, 0.2));
    assert_eq!(split.len(), smiles.len());
    // Molecules with the same scaffold always land on the same side.
    for i in 0..keys.len() {
        for j in 0..i {
            if keys[i] == keys[j] {
                assert_eq!(split.side_of(i), split.side_of(j));
            }
        }
    }
}
```

### Atom and bond features

`graph_features` returns one row per atom, explicit hydrogens included, and one
row per directed bond. Atom columns encode element, charge, aromaticity,
hybridisation and related properties. Bond columns encode order, conjugation,
ring membership and stereo. The layout carries a schema version,
`FEATURE_SCHEMA_VERSION`. Store it with any cached features and rebuild the
cache when it changes.

```rust
use oxidane::prelude::*;
use oxidane::molecule::featurize::{ATOM_FEATURE_WIDTH, FEATURE_SCHEMA_VERSION, graph_features};

fn main() {
    let caffeine = MolecularGraph::from_smiles_single("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();
    let features = graph_features(&caffeine);

    assert_eq!(features.atom_count, caffeine.len());
    assert_eq!(features.atom_row(0).len(), ATOM_FEATURE_WIDTH);
    assert!(features.edge_count > 0);
    assert!(FEATURE_SCHEMA_VERSION >= 9);
}
```

---

## 15. Reaction networks

With the `network` feature, `oxidane::network` grows a reaction network from
rules and answers questions about it without simulating it. `expand` applies
every rule to the start species, then to everything they make, round by round,
until nothing new appears or a limit is reached. Rules are `ReactionRule`s:
reaction SMARTS, or MØD GML rules applied as a double pushout. The result is
the same on any number of threads.

A saved network stores each species once and refers to it by index, with a
CRC-32 over the file, so it is a fraction of the size of JSON. Files record
the oxidane version that canonicalised their SMILES, and loading with
`Canonicalize::IfChanged` canonicalises them again only if that version
differs. `autocatalytic_cores` lists the minimal autocatalytic subnetworks
(Blokhuis, Lacoste and Nghe, *PNAS* 117, 25230 (2020)), following Golnik,
Gatter, Stadler and Vassena (arXiv:2511.18883). `hyperflows` finds integer
pathways to a target, fewest firings first, by exact integer programming.
`render_network` draws the network as one SVG.

```rust
#[cfg(feature = "network")]
fn networks() {
    use oxidane::molecule::CanonicalMolecule;
    use oxidane::molecule::rule::{ReactionRule, RuleArity};
    use oxidane::network::autocatalysis::{CoreOptions, autocatalytic_cores};
    use oxidane::network::expansion::{ExpansionLimits, expand};
    use oxidane::network::hyperflow::{FlowQuery, hyperflows};
    use oxidane::network::plot::{NetworkSpec, ReactionNode, SpeciesNode, render_network};
    use oxidane::network::{Canonicalize, Provenance, ReactionNetwork};

    // Formose chemistry: aldol addition, retro-aldol cleavage and keto-enol
    // isomerization, products capped at five carbons.
    const MAX_CARBONS: usize = 5;
    let rule = |name, smarts, arity| {
        ReactionRule::new(name, smarts, arity).unwrap().with_max_carbons(MAX_CARBONS)
    };
    let rules = [
        rule(
            "aldol",
            "[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]",
            RuleArity::Bimolecular,
        ),
        rule(
            "retro-aldol",
            "[C:2](=[O:3])-[C:1]-[C:4]-[O:5]>>[C:1]-[C:2]=[O:3].[C:4]=[O:5]",
            RuleArity::Unimolecular,
        ),
        rule(
            "keto-enol",
            "[O:1]-[C;!H0:2]-[C:3]=[O:4]>>[O:1]=[C:2]-[C:3]-[O:4]",
            RuleArity::Unimolecular,
        ),
    ];
    let start = ["C=O", "OCC=O"].map(|s| CanonicalMolecule::from_smiles(s).unwrap());
    let limits = ExpansionLimits { max_carbons: Some(MAX_CARBONS), ..Default::default() };
    let expansion = expand(&rules, &start, limits);
    let net = ReactionNetwork::from_expansion(&expansion, &start, Provenance::default());
    assert!(net.species.len() > 10 && !net.truncated);

    // Save and load again; `load` tells binary from JSON by the first bytes.
    let path = std::env::temp_dir().join("formose.onet");
    net.save(&path).unwrap();
    assert_eq!(ReactionNetwork::load(&path, Canonicalize::IfChanged).unwrap(), net);

    // Autocatalytic cores, with formaldehyde as food left out.
    let flows = net.flow_network();
    let food = flows.species_index(start[0].smiles()).unwrap();
    let options = CoreOptions { exclude: vec![food], ..Default::default() };
    let cores = autocatalytic_cores(&flows, &options).unwrap();
    assert!(!cores.is_empty());

    // The cheapest routes from formaldehyde and glycolaldehyde to a tetrose.
    let tetrose = CanonicalMolecule::from_smiles("OCC(O)C(O)C=O").unwrap();
    let query = FlowQuery {
        inputs: vec![food, flows.species_index(start[1].smiles()).unwrap()],
        outputs: Vec::new(),
        target: flows.species_index(tetrose.smiles()).unwrap(),
        amount: 1,
        autocatalytic: false,
        max_count: 4,
        max_firings: None,
        minimal: true,
        rounds: None,
    };
    let routes = hyperflows(&flows, &query, 2).unwrap();
    assert!(!routes.is_empty());

    // The network as an SVG, one colour per rule.
    let groups: Vec<String> = rules.iter().map(|r| r.name().to_string()).collect();
    let spec = NetworkSpec {
        species: net
            .species
            .iter()
            .map(|s| SpeciesNode { smiles: s.clone(), start: net.start.contains(s), ..Default::default() })
            .collect(),
        reactions: flows
            .reactions
            .iter()
            .map(|r| ReactionNode {
                reactants: r.reactants.clone(),
                products: r.products.clone(),
                group: groups.iter().position(|g| *g == r.label),
                ..Default::default()
            })
            .collect(),
        groups,
        ..Default::default()
    };
    assert!(render_network(&spec).unwrap().starts_with("<svg"));
}

fn main() {
    #[cfg(feature = "network")]
    networks();
}
```

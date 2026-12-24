//! Parent compounds, as a spectral library records them.
//!
//! Each case here is a way a spectral library or registry record really writes
//! a compound -- a salt, a sodium drawn as a bond, a zwitterion, the other
//! spelling of a sulfoxide -- and the property is that every writing of one
//! compound reduces to the same parent, while compounds that differ do not.

use crate::graph_algorithms::mol_canonization::{canonicalize_and_sort_smiles, reorder_molecule};
use crate::molecule::mass_spec::{COUNTERIONS, ParentOptions, parent_components, parent_smiles};
use crate::molecule::tautomer::{TautomerRules, normalized_smiles};
use crate::prelude::*;
use rand::{SeedableRng, seq::SliceRandom};

fn parent(smiles: &str) -> String {
    parent_smiles(smiles, &ParentOptions::default()).expect("the SMILES parses")
}

fn canonical(smiles: &str) -> String {
    canonicalize_and_sort_smiles(smiles, false).expect("the SMILES parses")
}

fn net_charge(smiles: &str) -> i32 {
    MolecularGraph::from_smiles(smiles)
        .expect("the SMILES parses")
        .iter()
        .map(|component| component.formal_charge())
        .sum()
}

fn options(disconnect_metals: bool, neutralize: bool, strip_salts: bool) -> ParentOptions {
    ParentOptions {
        disconnect_metals,
        neutralize,
        strip_salts,
        ..ParentOptions::default()
    }
}

/// Every group here is one compound, and all its writings give one parent.
#[test]
fn writings_of_one_compound_share_a_parent() {
    for writings in [
        // Salts and the free acid or base.
        &[
            "CCN",
            "CCN.Cl",
            "CC[NH3+].[Cl-]",
            "Cl.NCC",
            "CCN.OC(=O)C(F)(F)F",
        ][..],
        &[
            "CC(=O)O",
            "CC(=O)[O-].[Na+]",
            "[Na+].CC([O-])=O",
            "CC(=O)O[Na]",
        ],
        &["c1ccncc1", "c1cc[nH+]cc1.[Br-]", "c1ccncc1.O"],
        &["CS(=O)(=O)O", "CS(=O)(=O)[O-].[K+]", "CS(=O)(=O)O[K]"],
        &[
            "CN1CCC[C@H]1c1cccnc1",
            "OC(=O)/C=C\\C(=O)O.CN1CCC[C@H]1c1cccnc1",
            "C[NH+]1CCC[C@H]1c1cccnc1.OC(=O)C(O)C(O)C(=O)[O-]",
            "CCCCCCCCCCCCCCCCCC(=O)O.CN1CCC[C@H]1c1cccnc1",
            "CN1CCC[C@H]1c1cccnc1.CN1CCC[C@H]1c1cccnc1.OS(=O)(=O)O",
        ],
        // Dimenhydrinate, aminophylline and a methyl sulfate: the salt
        // formers the GNPS library deposits most beside a drug.
        &[
            "CN(C)CCOC(c1ccccc1)c1ccccc1",
            "CN(C)CCOC(c1ccccc1)c1ccccc1.Cn1c(=O)c2[nH]c(Cl)nc2n(C)c1=O",
        ],
        &[
            "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
            "Cn1c(=O)c2[nH]cnc2n(C)c1=O.Cn1c(=O)c2[nH]cnc2n(C)c1=O.NCCN",
        ],
        &[
            "C[N+](C)(C)CCOC(C)=O",
            "C[N+](C)(C)CCOC(C)=O.COS(=O)(=O)[O-]",
        ],
        // Phosphate esters: any degree of ionization.
        &[
            "COP(=O)(O)O",
            "COP(=O)([O-])O",
            "COP(=O)([O-])[O-].[Na+].[Na+]",
        ],
        // An amino acid is its neutral form, not its zwitterion.
        &["NCC(=O)O", "[NH3+]CC([O-])=O", "[NH3+]CC(=O)O.[Cl-]"],
        &[
            "C[C@H](N)C(=O)O",
            "C[C@H]([NH3+])C(=O)[O-]",
            "C[C@H](N)C(=O)O.Cl",
        ],
        // A fixed cation keeps the anion that balances it, from either side.
        &[
            "C[N+](C)(C)CC(=O)[O-]",
            "C[N+](C)(C)CC(=O)O",
            "C[N+](C)(C)CC(=O)O.[Cl-]",
        ],
        &[
            "C[N+](C)(C)CC(O)CC(=O)[O-]",
            "OC(C[N+](C)(C)C)CC(O)=O",
            "C[N+](C)(C)CC([O-])CC(=O)O",
        ],
        &[
            "C[N+](C)(C)CCOP(=O)([O-])OCC(O)CO",
            "C[N+](C)(C)CCOP(=O)(O)OCC(O)CO",
        ],
        // A fixed anion keeps the ammonium that balances it.
        &[
            "[NH3+]CC[B-](F)(F)F",
            "NCC[B-](F)(F)F",
            "NCC[B-](F)(F)F.[K+]",
        ],
        // A cation with nothing to balance it stays a cation, salt or not.
        &[
            "OCC[N+](C)(C)C",
            "OCC[N+](C)(C)C.[Cl-]",
            "[Cl-].OCC[N+](C)(C)C",
            "C[N+](C)(C)CC[O-]",
        ],
        &["C[n+]1ccccc1", "C[n+]1ccccc1.[I-]"],
        // A sodium drawn into an amide nitrogen as the [M+Na]+ ion was.
        &["CC(=O)N(C)CCO", "CC(=O)[N+](C)([Na])CCO"],
        // One spelling per group.
        &["CS(C)=O", "C[S+](C)[O-]"],
        &["CS(C)(=O)=O", "C[S+2](C)([O-])[O-]", "C[S+](C)([O-])=O"],
        &["CP(C)(C)=O", "C[P+](C)(C)[O-]"],
        &["CN=[N+]=[N-]", "CN=N#N"],
        &["CC(=O)C=[N+]=[N-]", "CC(=O)[CH-][N+]#N"],
        &["C[N+](=O)[O-]", "CN(=O)=O"],
        // A pyridone drawn as its betaine is the pyridone, and so is its
        // conjugate acid, protonated on the oxygen: losing that proton leaves
        // no charge and no ring less aromatic.
        &[
            "CN1C=CC=CC1=O",
            "[O-]c1cccc[n+]1C",
            "C[n+]1ccccc1[O-]",
            "OC1=CC=CC=[N+]1C",
            "Oc1cccc[n+]1C.[Cl-]",
        ],
        // A protonated heteroaromatic gives its proton back wherever the
        // canonical tautomer writes the charge: on the methylated nitrogen of
        // an imidazolium, or on the sulfur of a benzothiadiazole.
        &[
            "Cn1ccnc1",
            "C[n+]1cc[nH]c1",
            "Cn1cc[nH+]c1",
            "C[n+]1cc[nH]c1.[Cl-]",
        ],
        &[
            "Cc1ccc2[nH]c(=O)c(CN(CC3CCCO3)S(=O)(=O)c3cccc4nsnc34)cc2c1",
            "Cc1ccc2[nH+]c(O)c(CN(CC3CCCO3)[S+](=O)([O-])c3cccc4nsnc34)cc2c1",
        ],
        // A protonated nitro group beside a carboxylate, as GNPS deposits
        // p-nitrobenzoyl amino acids, is the nitro acid.
        &[
            "CC(C)C[C@H](NC(=O)c1ccc(cc1)[N+](=O)[O-])C(=O)O",
            "O[N+](=O)c1ccc(cc1)C(=O)N[C@@H](CC(C)C)C(=O)[O-]",
        ],
        // A λ5-phosphinine oxide, which only the default tautomer rules write.
        &["C1=CC=P(=O)C=C1", "[O-][p+]1ccccc1", "C1=CC=CC=[P+]1[O-]"],
        // An N-hydroxypyridinium is the protonated N-oxide.
        &["[O-][n+]1ccccc1", "O[n+]1ccccc1", "O[n+]1ccccc1.[Cl-]"],
        // Which of two terminal anions on a cationic centre takes the double
        // bond is not up to the order they were written in.
        &[
            "C[P+](C)([O-])[S-]",
            "C[P+](C)([S-])[O-]",
            "CP(C)(=S)O",
            "CP(C)(=O)S",
        ],
        &[
            "C[P+](C)([18O-])[O-]",
            "C[P+](C)([O-])[18O-]",
            "CP(C)(=[18O])O",
            "CP(C)(=O)[18OH]",
        ],
        // PubChem's three-coordinate phosphinic cation, its oxide pair and
        // the neutral form the tautomer writes for that pair.
        &["C[P+](=O)O", "C[P+](=O)[O-]", "CP(=O)=O"],
    ] {
        let first = parent(writings[0]);
        for writing in &writings[1..] {
            assert_eq!(parent(writing), first, "{writing} and {}", writings[0]);
        }
    }
}

/// Every pair here is two compounds, and keeps two parents.
#[test]
fn different_compounds_keep_different_parents() {
    for (first, second) in [
        // Stereoisomers.
        ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        ("C/C=[P+](/C)[O-]", "C/C=[P+](\\C)[O-]"),
        // Isotopes.
        ("[13CH3]C(=O)O", "CC(=O)O"),
        // A quaternary ammonium is not the tertiary amine it was made from.
        ("C[N+](C)(C)CC(=O)[O-]", "CN(C)CC(=O)O"),
        // Choline is not its dehydration product or its acid.
        ("OCC[N+](C)(C)C", "C=C[N+](C)(C)C"),
        // A carbocation has no proton to give: tropylium is not
        // cycloheptatriene, and the isopropyl cation is not propene.
        ("c1cc[cH+]ccc1", "C1=CC=CCC=C1"),
        ("C[CH+]C", "CC=C"),
        // A phenol is not acid enough to balance a quaternary ammonium, so
        // the cation keeps its proton; and a phenolate betaine, already
        // neutral, does not take one.
        ("C[N+](C)(C)CCc1ccc(O)cc1", "C[N+](C)(C)CCc1ccc([O-])cc1"),
        // A flavylium is a cation, not its quinoidal base.
        (
            "Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1",
            "Oc1cc(O)c2cc(O)c(=C3C=CC(=O)C(O)=C3)oc2c1",
        ),
        // Two compounds, neither a known counterion, are not reduced to one.
        ("CCCO.c1ccccc1N", "c1ccccc1N"),
    ] {
        assert_ne!(parent(first), parent(second), "{first} and {second}");
    }
}

/// The charge rules: as close to neutral as the fixed charges allow.
#[test]
fn net_charge_is_as_low_as_the_fixed_charges_allow() {
    for (smiles, expected) in [
        ("CC(=O)[O-]", 0),
        ("CC[NH3+]", 0),
        ("COP(=O)([O-])[O-]", 0),
        ("[O-]S(=O)(=O)c1ccccc1", 0),
        ("c1cc[nH+]cc1", 0),
        // Nitrate: one oxygen pairs with the nitrogen, the other is an anion.
        ("O=[N+]([O-])[O-].CCN", 0),
        // A protonated tertiary amine has a proton to give back.
        ("CC[NH+](C)C", 0),
        // A quaternary ammonium has none and nothing to pair with.
        ("OCC[N+](C)(C)C", 1),
        ("C[n+]1ccccc1", 1),
        // A phenol is not acid enough to be the balancing anion, and an NH
        // of a dye is no acid either.
        ("C[N+](C)(C)Cc1ccc(O)cc1", 1),
        ("Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1", 1),
        ("Cc1cc2nc3cc(C)c(N)cc3[n+](-c3ccccc3)c2cc1N", 1),
        (
            "Cc1cc2nc3c(C)c(N)ccc3[n+](-c3ccccc3)c2cc1NC(=O)c1ccc([N+](=O)[O-])s1",
            1,
        ),
        // A neutral zwitterion stays neutral: a phenolate betaine, resazurin
        // and a mesoionic sydnone imine.
        ("C[N+](C)(C)CCc1ccc([O-])cc1", 0),
        ("C1=CC2=C(C=C1O)OC3=CC(=O)C=CC3=[N+]2[O-]", 0),
        ("CC1CCCC(C)N1[n+]1cc(=N)o[n-]1", 0),
        // Two fixed cations take two acids' protons.
        ("C[N+](C)(C)CCC(=O)O.C[N+](C)(C)CCC(=O)O", 0),
        ("OC(=O)CC[N+](C)(C)CC[N+](C)(C)CCC(=O)O", 0),
        // A carbocation keeps its charge and its protons.
        ("c1cc[cH+]ccc1", 1),
        ("C[CH+]C", 1),
        // A fixed anion with a base takes its proton; without one it stays.
        ("NCC[B-](F)(F)F", 0),
        ("CNC(=N)CC[B-](F)(F)F", 0),
        ("CC[B-](F)(F)F", -1),
        ("c1ccc(N)cc1C[B-](F)(F)F", -1),
    ] {
        let out = parent(smiles);
        assert_eq!(net_charge(&out), expected, "{smiles} -> {out}");
    }
}

/// Charge pairs that are how a group is written are not ions to neutralize,
/// and their oxygen is not a base: the proton of an acid stays on the acid.
#[test]
fn charge_separated_groups_are_left_alone() {
    for smiles in [
        "OC(=O)c1ccc[n+]([O-])c1",
        "OC(=O)CCN=[N+]=[N-]",
        "O=[N+]([O-])c1ccc(O)cc1",
        "C[N+](C)(C)[O-]",
        "OC(=O)C/C=[P+](/C)[O-]",
    ] {
        let out = parent(smiles);
        assert_eq!(parent(&out), out, "{smiles}");
        assert_eq!(net_charge(&out), 0, "{smiles} -> {out}");
        assert!(
            !out.contains("C(=O)[O-]") && !out.contains("[O-]C(=O)"),
            "{smiles} -> {out}"
        );
    }
}

/// Of two acids that could balance one cation, the stronger holds the charge:
/// carnitine is the carboxylate, not the alkoxide, and a sulfonate is chosen
/// over a carboxylate and a phosphate over a carboxylate.
#[test]
fn the_strongest_acid_balances_the_cation() {
    for (expected, writings) in [
        (
            "C[N+](C)(C)CC(O)CC(=O)[O-]",
            &[
                "C[N+](C)(C)CC([O-])CC(=O)O",
                "C[N+](C)(C)CC(O)CC(=O)O",
                "C[N+](C)(C)CC(O)CC(=O)[O-]",
            ][..],
        ),
        (
            "C[N+](C)(C)CC(C(=O)O)S(=O)(=O)[O-]",
            &[
                "C[N+](C)(C)CC(C(=O)[O-])S(=O)(=O)[O-]",
                "C[N+](C)(C)CC(C(=O)[O-])S(=O)(=O)O",
                "C[N+](C)(C)CC(C(=O)O)S(=O)(=O)O",
            ],
        ),
        (
            "C[N+](C)(C)CC(C(=O)O)OP(=O)(O)[O-]",
            &[
                "C[N+](C)(C)CC(C(=O)[O-])OP(=O)(O)O",
                "C[N+](C)(C)CC(C(=O)O)OP(=O)(O)O",
            ],
        ),
        // A carboxylic acid before a phenol, whichever the record charged.
        (
            "C[N+](C)(C)C(Cc1ccc(O)cc1)C(=O)[O-]",
            &[
                "C[N+](C)(C)C(Cc1ccc([O-])cc1)C(=O)O",
                "C[N+](C)(C)C(Cc1ccc(O)cc1)C(=O)O",
            ],
        ),
    ] {
        for writing in writings {
            assert_eq!(parent(writing), canonical(expected), "{writing}");
        }
    }
}

/// The records the review found wrong in the first version of this step, each
/// now a fixed point that reads back.
#[test]
fn review_regressions_read_back_and_stay_put() {
    for smiles in [
        // A phosphaalkene oxide keeps its E/Z in either spelling of the oxide.
        "C/C=[P+](/C)[O-]",
        // A phosphinine oxide stays readable.
        "C1=CC=CC=[P+]1[O-]",
        "C1=CC=C2C=C3C(=CC2=C1)C=CC=[P+]3[O-]",
        // Carbocations keep their protons.
        "c1cc[cH+]ccc1",
        "[B-](F)(F)(F)F.C1=CC=C2C=CC=CC(=C1)[CH+]2",
        // PubChem's cationic phosphinic and sulfonic acids.
        "CC(C[P+](=O)O)C(=O)O",
        "C1[C@H]2[C@@H](C[S+]1(=O)O)N(C(=S)N2)C3=CC=CC=C3",
        "CCCC[P+](CCC)(CCCC)O",
        // An open-chain oxonium whose tautomer writes its stereo marks the
        // other way round from how they read back (PubChem CID 156642185).
        "CC1=CC(=CC(=C1)OC)/C=C/C=[O+]/C=C\\C=C(\\C(=O)C)/N",
        // Thiophosphates whose O and S anions were written in either order.
        "CCCCCCCCCCCCC1=C(C=C(C=C1)O[P+]([O-])([S-])[S-])CCCCCCCCCCCC.[Zn+2]",
    ] {
        let once = parent(smiles);
        assert_eq!(parent(&once), once, "{smiles}");
        assert_eq!(canonical(&once), once, "{smiles} -> {once}");
    }
    let oxide = parent("C/C=[P+](/C)[O-]");
    assert!(oxide.contains('/'), "{oxide}");
    assert_eq!(oxide, parent("C/C=P(/C)=O"));
}

/// What decides is the molecule, not how it was written down: every record
/// here gives one parent under shuffled atoms and shuffled components.
#[test]
fn the_parent_does_not_depend_on_writing_order() {
    for (first, second) in [
        // Two equal carboxylates, either one of which balances the cation.
        (
            "C[N+](C)(C)C(CC(=O)O)CC(=O)[O-]",
            "C[N+](C)(C)C(CC(=O)[O-])CC(=O)O",
        ),
        (
            "OC(=O)CC(CC([O-])=O)[N+](C)(C)C",
            "C[N+](C)(C)C(CC(=O)O)CC(=O)O",
        ),
        // Components in either order, and repeated.
        ("CCN.Cl", "Cl.CCN"),
        ("CCN.CCN.OS(=O)(=O)O", "CCN"),
    ] {
        assert_eq!(parent(first), parent(second), "{first} and {second}");
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(20261110);
    for smiles in [
        "OC(=O)C[N+](C)(C)CC(O)=O",
        "OC(=O)CC[N+](C)(C)CC[N+](C)(C)CCC(=O)O.[Cl-].[Cl-]",
        "C[N+](C)(C)CCOP(=O)(O)OP(=O)(O)OCC1OC(n2ccc(N)nc2=O)C(O)C1O",
        "Cc1c[n+](CCCCC(N)C(=O)O)cn1CCCCC(N)C(=O)O",
        "C[P+](C)([O-])[S-]",
        "C[P+](C)([18O-])[O-]",
        "C/C=[P+](/C)[O-]",
        "C[S@+](CC)[O-]",
        "CC(=O)O[Na].OC(=O)C(F)(F)F.CCN",
        "[O-]c1cccc[n+]1C",
        "NCC[B-](F)(F)F.[K+]",
        "C[N+](C)(C)C.[O-]C(=O)c1ccccc1",
        "CCCCCCCCCCCCCCCCCC(=O)O[Mg]OC(=O)CCCCCCCCCCCCCCCCC",
    ] {
        let expected = parent(smiles);
        let components = MolecularGraph::from_smiles(smiles).unwrap();
        for _ in 0..8 {
            let mut shuffled = components.clone();
            shuffled.shuffle(&mut rng);
            for component in &mut shuffled {
                let mut order: Vec<usize> = (0..component.len()).collect();
                order.shuffle(&mut rng);
                reorder_molecule(component, &order);
            }
            let parents = parent_components(shuffled, &ParentOptions::default());
            let written: Vec<String> = parents.iter().map(|part| part.to_smiles()).collect();
            assert_eq!(written.join("."), expected, "{smiles}");
        }
    }
}

/// Applying it twice changes nothing.
#[test]
fn the_parent_is_a_fixed_point() {
    for smiles in [
        "CC(=O)O[Na]",
        "C[N+](C)(C)CC(=O)O",
        "C[S+](C)[O-]",
        "CN=N#N",
        "OCC[N+](C)(C)C.[Cl-]",
        "C[C@H]([NH3+])C(=O)[O-]",
        "CC(=O)[N+](C)([Na])CCO",
        // A fixed cation and two equally acidic sites: which one balances it
        // must not move when the answer is read back in. From GNPS records.
        "Cc1c[n+](CCCCC(N)C(=O)O)cn1CCCCC(N)C(=O)O",
        "Cc1ncc(C[n+]2csc(CCOP(=O)(O)OP(=O)(O)O)c2C)c(N)n1",
        "C[N+](C)(C)CCOP(=O)(O)OP(=O)(O)OCC1OC(n2ccc(N)nc2=O)C(O)C1O",
        "C[N+](C)(C)CC(O)CC(=O)O",
        "NCC[B-](F)(F)F",
        "C1=CC2=C(C=C1O)OC3=CC(=O)C=CC3=[N+]2[O-]",
        "CC1CCCC(C)N1[n+]1cc(=N)o[n-]1",
        "Cc1cc(C(=O)NCCCCNCCCNC(=O)[c-]2cccc2)nn1C",
        "Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1",
    ] {
        let once = parent(smiles);
        assert_eq!(parent(&once), once, "{smiles}");
    }
}

/// Counterions are dropped only beside something else, repeated components
/// are written once, and two compounds neither of which is a counterion are
/// both kept rather than one being guessed at.
#[test]
fn salts_are_stripped_without_guessing() {
    for (smiles, expected) in [
        // A counterion larger than the drug is still the counterion.
        (
            "OCCOCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1.OC(=O)c1cc2ccccc2c(Cc2c(O)c(cc3ccccc23)C(O)=O)c1O",
            "OCCOCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1",
        ),
        (
            "CCCCCCCCCCCCCCCCCC(=O)O.CN1CCC[C@H]1c1cccnc1",
            "CN1CCC[C@H]1c1cccnc1",
        ),
        // A solvate is the compound.
        ("CC(=O)Nc1ccc(O)cc1.CCO.O", "CC(=O)Nc1ccc(O)cc1"),
        // Nothing but counterions: the ones with carbon.
        ("CC(=O)O", "CC(=O)O"),
        ("CC(=O)[O-].[Na+]", "CC(=O)O"),
        (
            "OC(=O)CC(O)(CC(=O)[O-])C(=O)[O-].[Na+].[Na+]",
            "OC(=O)CC(O)(CC(=O)O)C(=O)O",
        ),
        (
            "CCCCCCCCCCCCCCCCCC(=O)O[Mg]OC(=O)CCCCCCCCCCCCCCCCC",
            "CCCCCCCCCCCCCCCCCC(=O)O",
        ),
        (
            "C[N+](C)(C)C.[O-]C(=O)c1ccccc1",
            "C[N+](C)(C)C.OC(=O)c1ccccc1",
        ),
        // Two compounds: both stay.
        ("CCCO.c1ccccc1N", "CCCO.c1ccccc1N"),
        (
            "OCC(O)CO.CCCCCCCCCCCCCCCC(=O)O",
            "OCC(O)CO.CCCCCCCCCCCCCCCC(=O)O",
        ),
        // A racemate drawn as both enantiomers is both.
        (
            "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O",
            "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O",
        ),
        // Repeats are written once.
        ("CCN.CCN", "CCN"),
        // No carbon at all: the record as it was written.
        ("[Na+].[Cl-]", "[Na+].[Cl-]"),
        ("N.N.Cl[Pt]Cl", "N.N.Cl[Pt]Cl"),
    ] {
        assert_eq!(parent(smiles), canonical(expected), "{smiles}");
    }
}

/// The counterion table: every entry reads, no two are the same compound, an
/// entry on its own is kept, and beside a drug it is dropped.
#[test]
fn the_counterion_table_is_consistent() {
    let mut seen = std::collections::HashSet::new();
    let drug = "CN1CCC[C@H]1c1cccnc1";
    for &entry in COUNTERIONS {
        let alone = parent(entry);
        assert!(!alone.is_empty(), "{entry}");
        let mut plain = canonical(&alone);
        plain.retain(|c| !matches!(c, '@' | '/' | '\\'));
        assert!(seen.insert(plain), "{entry} is listed twice");
        assert_eq!(parent(&format!("{entry}.{drug}")), parent(drug), "{entry}");
    }
}

/// Transition metals are part of the compound: bonded, they stay bonded, and
/// written as a separate ion (heme as RefMet writes it) the complex is kept
/// whole rather than losing its metal as if it were a counterion.
#[test]
fn transition_metals_stay() {
    let out = parent("C1=CC=[N+]2C1=C[Fe-2]2");
    assert!(out.contains("Fe"), "{out}");
    let heme = "C=Cc1c(C)c2/C=C3/C(=C(CCC(=O)O)C(=N3)/C=c3/c(CCC(=O)O)c(C)/c(=C/C4=N/C(=C\\c1[n-]2)/C(=C4C=C)C)[n-]3)C.[Fe+2]";
    let out = parent(heme);
    assert!(out.contains("Fe") && out.contains("[n-]"), "{out}");
    assert_eq!(parent(&out), out);
    assert_eq!(
        parent("[Zn+2].OCC(O)C([O-])=O.OCC(O)C([O-])=O")
            .matches('.')
            .count(),
        2
    );
}

/// Each step can be switched off on its own.
#[test]
fn steps_can_be_switched_off() {
    let only = |options: ParentOptions, smiles: &str| parent_smiles(smiles, &options).unwrap();
    // Off, the input comes back as its components' canonical tautomers.
    assert_eq!(
        only(options(false, false, false), "CC[NH3+].[Cl-]"),
        canonical("CC[NH3+].[Cl-]")
    );
    assert!(only(options(true, false, true), "CC[NH3+].[Cl-]").contains('+'));
    assert!(only(options(true, true, false), "CCN.Cl").contains('.'));
    assert_eq!(
        only(options(true, true, false), "CCN.CCN")
            .matches('.')
            .count(),
        1
    );
    assert!(only(options(false, true, true), "CC(=O)O[Na]").contains("Na"));
}

/// The use it was written for: the parent, then the canonical tautomer, gives
/// one structure for a compound however the record wrote it.
#[test]
fn parent_then_tautomer_unifies_library_writings() {
    let harmonize = |smiles: &str| {
        normalized_smiles(&parent(smiles), &TautomerRules::new()).expect("the parent parses")
    };
    for (first, second) in [
        ("O=c1cccc[nH]1.Cl", "[O-]c1ccccn1.[Na+]"),
        ("CC(=O)N.O", "CC(O)=N"),
        ("C[N+](C)(C)CC(=O)O", "C[N+](C)(C)CC([O-])=O"),
    ] {
        assert_eq!(harmonize(first), harmonize(second), "{first} and {second}");
    }
}

/// The records the full PubChem sweep found: each is its own parent's parent,
/// and the parent of its canonical tautomer too.
#[test]
fn full_sweep_regressions_are_fixed_points() {
    for smiles in [
        // A diazo carbanion that already has its double bond is not
        // rewritten into a cumulene (CID 156008921).
        "CC(C)C1=C(C(=CC=C1)C(C)C)N2C=C[N+](=C2[C-]=[N+]=[N-])C3=C(C=CC=C3C(C)C)C(C)C.Cl[Au]",
        // A sodium selenide breaks into one anion whichever tautomer it was
        // written as (CIDs 58773492, 161671774).
        "C1=CC=C(C=C1)[Se](=[Se][Na])C2=CC=CC=C2",
        "C1=CC=C(C=C1)[Se](=[SeH][Na])C2=CC=CC=C2",
        // Amidine chains whose geometry cannot be written keep none, and the
        // tautomer is asked again without it (CIDs 154668272, 156487585).
        "CC/C=C/N=C/C=C(\\C)/C1=CC(=CC=C1)C(=C)N=C(NC(=O)CN)SC",
        "CCCC/C(=C\\N=C(C)NC(=N/C=C\\C)/C=C/CC)/CCC1=C(C=CC(=C1)N)C",
    ] {
        let once = parent(smiles);
        assert_eq!(parent(&once), once, "{smiles}");
        let tautomer = normalized_smiles(smiles, &TautomerRules::new()).unwrap();
        assert_eq!(parent(&tautomer), once, "{smiles}");
    }
}

fn as_drawn(smiles: &str) -> String {
    let options = ParentOptions {
        tautomer: false,
        ..ParentOptions::default()
    };
    parent_smiles(smiles, &options).expect("the SMILES parses")
}

/// Without the tautomer step the parent keeps the tautomer it was drawn as.
#[test]
fn without_the_tautomer_the_drawn_tautomer_stays() {
    assert_eq!(as_drawn("Oc1ccccn1"), canonical("Oc1ccccn1"));
    assert_eq!(as_drawn("O=c1cccc[nH]1"), canonical("O=c1cccc[nH]1"));
    assert_ne!(as_drawn("Oc1ccccn1"), as_drawn("O=c1cccc[nH]1"));
    assert_eq!(parent("Oc1ccccn1"), parent("O=c1cccc[nH]1"));
}

/// Charges, salts and metals are handled as with the tautomer step.
#[test]
fn without_the_tautomer_charges_and_salts_still_go() {
    assert_eq!(as_drawn("CC[NH3+].[Cl-]"), canonical("CCN"));
    assert_eq!(as_drawn("CC(=O)O[Na]"), canonical("CC(=O)O"));
    assert_eq!(as_drawn("CC(=O)[O-].[Na+]"), canonical("CC(=O)O"));
    assert_eq!(as_drawn("[NH3+]CC([O-])=O"), canonical("NCC(=O)O"));
    assert_eq!(
        as_drawn("C[N+](C)(C)CC(=O)O"),
        canonical("C[N+](C)(C)CC(=O)[O-]")
    );
    assert_eq!(as_drawn("C[N+](C)(C)CCO"), canonical("C[N+](C)(C)CCO"));
    assert_eq!(
        as_drawn("CC(C)NCC(O)COc1cccc2ccccc12.Cl"),
        canonical("CC(C)NCC(O)COc1cccc2ccccc12")
    );
}

/// For a structure with no tautomers the option changes nothing.
#[test]
fn without_the_tautomer_a_fixed_structure_has_the_same_parent() {
    for smiles in [
        "CCO",
        "CC[NH3+].[Cl-]",
        "C[N+](C)(C)CC(=O)[O-]",
        "c1ccccc1C(=O)[O-].[K+]",
        "C[C@H](N)C(=O)O",
    ] {
        assert_eq!(as_drawn(smiles), parent(smiles), "{smiles}");
    }
}

/// A parent is its own parent, with the tautomer step or without it.
#[test]
fn without_the_tautomer_the_parent_is_a_fixed_point() {
    for smiles in [
        "Oc1ccccn1",
        "CC(=O)[O-].[Na+]",
        "[NH3+]CC([O-])=O",
        "C[N+](C)(C)CC(=O)O",
        "OC(=O)C=CC(=O)O.CN1CCCC1",
        "C[S+](C)[O-]",
    ] {
        let once = as_drawn(smiles);
        assert_eq!(as_drawn(&once), once, "{smiles}");
    }
}

/// Each atom labelled with its own index plus one.
fn labelled(smiles: &str) -> Vec<MolecularGraph> {
    let parts = MolecularGraph::from_smiles(smiles).expect("the SMILES parses");
    let mut molecule = MolecularGraph::combine(&parts.iter().collect::<Vec<_>>());
    let count = molecule.atomic_numbers().len();
    *molecule.atom_classes_mut() = Some((1..=count).collect());
    molecule.split_components().expect("components split")
}

const TRACKED: &[&str] = &[
    "CCO",
    "CC[NH3+].[Cl-]",
    "CC(=O)O[Na]",
    "[NH3+]CC([O-])=O",
    "Oc1ccccn1",
    "C[S+](C)[O-]",
    "C[N+](C)(C)CC(=O)O",
    "CC(C)NCC(O)COc1cccc2ccccc12.Cl",
    "OC(=O)C=CC(=O)O.CN1CCCC1",
    "N=N#N",
    "C/C=C/C(=O)[O-].[K+]",
    "C[C@H](N)C(=O)[O-].[Na+]",
    "[13CH3]C(=O)[O-].[NH4+]",
];

/// Atom classes stay on the heavy atoms they were on, with the tautomer step
/// and without it, and do not change what the parent is.
#[test]
fn atom_classes_follow_their_atoms_into_the_parent() {
    for &smiles in TRACKED {
        let parts = MolecularGraph::from_smiles(smiles).unwrap();
        let source = MolecularGraph::combine(&parts.iter().collect::<Vec<_>>());
        for tautomer in [true, false] {
            let options = ParentOptions {
                tautomer,
                ..ParentOptions::default()
            };
            let parents = parent_components(labelled(smiles), &options);
            let plain: Vec<String> = parents.iter().map(|parent| parent.to_smiles()).collect();
            assert_eq!(
                plain.join("."),
                parent_smiles(smiles, &options).unwrap(),
                "{smiles}"
            );
            let mut seen = std::collections::BTreeSet::new();
            for parent in &parents {
                let classes = parent.atom_classes().clone().expect("classes kept");
                for (atom, &atomic_number) in parent.atomic_numbers().iter().enumerate() {
                    if atomic_number == 1 {
                        continue;
                    }
                    let class = classes[atom];
                    assert!(class > 0, "{smiles}: heavy atom {atom} lost its class");
                    assert!(seen.insert(class), "{smiles}: class {class} twice");
                    assert_eq!(
                        source.atomic_numbers()[class - 1],
                        atomic_number,
                        "{smiles}"
                    );
                }
            }
        }
    }
}

/// Without the tautomer step the proton goes to the atom that was charged.
#[test]
fn without_the_tautomer_the_charged_atom_takes_the_proton() {
    let options = ParentOptions {
        tautomer: false,
        ..ParentOptions::default()
    };
    // Atom 6 is the carboxylate oxygen, atom 5 the carbonyl.
    let parents = parent_components(labelled("C/C=C/C(=O)[O-].[K+]"), &options);
    assert_eq!(parents.len(), 1);
    let written = parents[0].to_smiles_with_atom_classes();
    assert!(written.contains("[OH:6]"), "{written}");
    assert!(written.contains("=[O:5]"), "{written}");
}

/// With `inorganic` a record without carbon is standardized too.
#[test]
fn inorganic_records_are_standardized_when_asked() {
    let options = ParentOptions {
        inorganic: true,
        tautomer: false,
        strip_salts: false,
        ..ParentOptions::default()
    };
    let parent = |smiles: &str| parent_smiles(smiles, &options).unwrap();
    assert_eq!(parent("[OH3+]"), canonical("O"));
    assert_eq!(parent("OP(=O)([O-])[O-]"), canonical("OP(=O)(O)O"));
    // The default leaves them alone.
    assert_eq!(
        super::mass_spec_tests::parent("[OH3+]"),
        canonical("[OH3+]")
    );
    // A complex keeps its charges.
    assert_eq!(parent("[F-].[F-].[Fe+2]"), canonical("[F-].[F-].[Fe+2]"));
}

#[test]
fn largest_component_as_rdkit_picks_it() {
    use crate::molecule::mass_spec::largest_component;
    let largest = |smiles: &str| {
        let parts = MolecularGraph::from_smiles(smiles).unwrap();
        canonical(&largest_component(parts).unwrap().to_smiles())
    };
    assert_eq!(
        largest("O.O.O=P([O-])([O-])[O-].[Fe+3]"),
        canonical("O=P([O-])([O-])[O-]")
    );
    assert_eq!(largest("ClCC1CO1.NCCN"), canonical("NCCN"));
    assert_eq!(largest("CCO"), canonical("CCO"));
}

/// A record that keeps its counterions is balanced as a whole: the charge of
/// a metal or a sulfonium is balanced by the strongest acid in the record.
#[test]
fn a_salt_kept_whole_stays_a_salt() {
    let options = ParentOptions {
        disconnect_metals: false,
        strip_salts: false,
        tautomer: false,
        inorganic: true,
        ..ParentOptions::default()
    };
    let parent = |smiles: &str| parent_smiles(smiles, &options).unwrap();
    // Calcium aspartate: one alpha-carboxylate on each aspartate.
    assert_eq!(
        parent("[Ca+2].[NH3+][C@@H](CC(=O)[O-])C(=O)[O-].[NH3+][C@@H](CC(=O)[O-])C(=O)[O-]"),
        canonical("[Ca+2].N[C@@H](CC(=O)O)C(=O)[O-].N[C@@H](CC(=O)O)C(=O)[O-]")
    );
    // The sulfonium keeps an iodide; the amine's goes as hydrogen iodide.
    assert_eq!(
        parent("CC[S+](CC)CCCCCC(C)(C)[NH3+].[I-].[I-]"),
        canonical("CC[S+](CC)CCCCCC(C)(C)N.I.[I-]")
    );
    assert_eq!(parent("C[NH3+].[Cl-]"), canonical("CN.Cl"));
    assert_eq!(parent("CC(=O)[O-].[Na+]"), canonical("CC(=O)[O-].[Na+]"));
}

/// A carbanion's parent is its carbon acid. Carbon monoxide and an
/// isonitrile are charge pairs and keep their charges.
#[test]
fn a_carbanion_takes_its_proton() {
    for (anion, acid) in [
        ("c1cc[cH-]c1", "C1=CC=CC1"),
        ("CC(=O)[CH-]C(C)=O", "CC(=O)CC(C)=O"),
        ("[C-]#N", "C#N"),
        ("[cH-]1c2ccccc2cc1", "C1=Cc2ccccc2C1"),
    ] {
        let parent = parent(anion);
        assert_eq!(net_charge(&parent), 0, "{anion} -> {parent}");
        assert_eq!(parent, self::parent(acid), "{anion}");
    }
    // The record's choice of carbon for the charge does not choose the diene.
    assert_eq!(
        parent("ClCCN(CCCl)Cc1cc[cH-]c1"),
        parent("ClCCN(CCCl)Cc1[cH-]ccc1")
    );
    assert_eq!(net_charge(&parent("ClCCN(CCCl)Cc1cc[cH-]c1")), 0);
    assert_eq!(
        parent("O=C(c1ccccc1)c1ccc[cH-]1"),
        parent("O=C(c1ccccc1)c1[cH-]ccc1")
    );
    assert_eq!(
        parent("O=C(c1ccccc1)c1ccc[cH-]1"),
        parent("O=C(c1ccccc1)c1cc[cH-]c1")
    );
    for paired in ["[C-]#[O+]", "C[N+]#[C-]"] {
        assert_eq!(parent(paired), canonical(paired), "{paired}");
    }
}

/// A label naming the element's most abundant isotope says nothing an
/// unlabelled atom does not, and the parent drops it; any other label is a
/// different compound and stays.
#[test]
fn natural_isotope_labels_are_dropped_and_others_kept() {
    assert_eq!(parent("[39K+].[Cl-]"), parent("[K+].[Cl-]"));
    assert_eq!(parent("[12CH3][12CH2]O"), parent("CCO"));
    assert_eq!(parent("[1H]OC"), parent("CO"));
    assert_ne!(parent("[13CH3]CO"), parent("CCO"));
    assert_ne!(parent("[2H]OC"), parent("CO"));
    // Copper's InChI reference mass, 64, is a radioisotope, not its main one.
    assert_ne!(parent("[64Cu+2]"), parent("[Cu+2]"));
    // A centre only the label made is no centre once it is gone.
    assert_eq!(parent("[12CH3][C@H](O)C"), parent("CC(O)C"));
    // Off, the labels stay as read.
    let keep = ParentOptions {
        natural_isotopes: false,
        ..ParentOptions::default()
    };
    assert_ne!(
        parent_smiles("[12CH3][12CH2]O", &keep).unwrap(),
        parent_smiles("CCO", &keep).unwrap()
    );
}

/// PubChem records the merge of the semipolar fold with the tautomer model
/// broke: each canonical form, normalized tautomer and parent reads back as
/// itself.
#[test]
fn fold_and_tautomer_agree_on_pubchem_records() {
    use crate::graph_algorithms::mol_canonization::canonize_mol;
    use crate::molecule::tautomer::{TautomerRules, normalized_smiles};
    let canonical_of = |smiles: &str| {
        canonize_mol(&MolecularGraph::from_smiles_single(smiles).unwrap()).to_smiles()
    };
    let rules = TautomerRules::new();
    for smiles in [
        // A terminal [N+]=S keeps its charge: S+ has no valence of one.
        "CC1CN([N+](=S)SC1)C",
        "[NH2+]=S",
        // A ring P=[NH+] is a Kekulé bond of the aromatic ring.
        "C1=CC=P[NH+]=C1",
        "C1=CC=P[O+]=C1",
        // Iminophosphoranes and phosphazenes, whose charges the tautomer
        // model moves.
        "C[NH2+]P(=NP(=NC)(Cl)Cl)(Cl)Cl",
        "CCCNP(=[N+]=P(N)(N)NCCC)(N)N",
        "CC(C)(C)COS(#N)(C1=CC=CC=C1)C2=CC=CC=C2",
        // Mesoionic thienopyrrole.
        "C[C-]1C2=C[N+](=CC2=C(S1)C)CC3=CC=CC=C3",
        // No [P+2] from writing hub charges back.
        "O[P+](=O)O[P+](=O)O[P+](=O)O",
        // A dative bond to a metal.
        "C1=CC=C(C=C1)[Se](=[Se][Na])C2=CC=CC=C2",
        // An aromatic [p+] whose balancing proton leaves a quinoid P=O.
        "CC(C)[C@@H]1C(=C(C(=O)N1CCC(C)(C)C)C2=NC3=C(C=C(C=C3)NS(=O)(=O)C)[P+](=O)N2)O",
    ] {
        let written = canonical_of(smiles);
        assert_eq!(canonical_of(&written), written, "{smiles}");
        let normal = normalized_smiles(smiles, &rules).expect("normalizes");
        assert_eq!(
            normalized_smiles(&normal, &rules).unwrap(),
            normal,
            "{smiles}"
        );
        let once = parent(smiles);
        assert_eq!(parent(&once), once, "{smiles}");
    }
}

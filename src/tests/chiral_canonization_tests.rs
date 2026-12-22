//! Stress tests for stereochemistry-aware SMILES canonization.
//!
//! Two properties are exercised:
//!
//! * **Invariance** — every way of writing the *same* molecule must produce the
//!   *same* canonical SMILES. Each `writings` list below holds several distinct
//!   SMILES (generated with RDKit's random writer and confirmed by RDKit to be
//!   the same molecule); they must all collapse to one canonical string.
//! * **Discrimination** — stereoisomers (enantiomers / diastereomers) are
//!   different molecules and must produce *different* canonical strings.
//!
//! Invariance assertions do not pin the exact canonical string
//! (that would bake in whatever the canonizer currently emits); they only
//! require agreement across writings, which is the property that matters.
//!
//! Known gaps are captured as `#[ignore]`d tests at the bottom with the
//! root cause, so `cargo test` stays green while the regressions stay visible.

#[cfg(test)]
mod chiral_canonization_tests {
    use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

    fn canon(smiles: &str) -> String {
        canonicalize_and_sort_smiles(smiles, false)
            .unwrap_or_else(|e| panic!("canonization failed for {smiles}: {e:?}"))
    }

    /// All `writings` must canonicalize to a single string.
    fn assert_invariant(name: &str, writings: &[&str]) {
        let mut canons: Vec<(String, String)> =
            writings.iter().map(|w| (w.to_string(), canon(w))).collect();
        canons.sort_by(|a, b| a.1.cmp(&b.1));
        let distinct: std::collections::BTreeSet<&String> = canons.iter().map(|(_, c)| c).collect();
        assert_eq!(
            distinct.len(),
            1,
            "INVARIANCE FAILED for {name}: {} distinct canonical forms:\n{}",
            distinct.len(),
            canons
                .iter()
                .map(|(w, c)| format!("    {w:45} -> {c}"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }

    /// Each SMILES in `stereoisomers` must canonicalize to a distinct string.
    fn assert_distinct(name: &str, stereoisomers: &[&str]) {
        let canons: Vec<String> = stereoisomers.iter().map(|s| canon(s)).collect();
        let distinct: std::collections::BTreeSet<&String> = canons.iter().collect();
        assert_eq!(
            distinct.len(),
            stereoisomers.len(),
            "DISCRIMINATION FAILED for {name}: {} isomers collapsed to {}:\n{}",
            stereoisomers.len(),
            distinct.len(),
            stereoisomers
                .iter()
                .zip(&canons)
                .map(|(s, c)| format!("    {s:45} -> {c}"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }

    // ---- INVARIANCE: single tetrahedral centre ---------------------------

    #[test]
    fn invariance_alanine_l() {
        assert_invariant(
            "L-alanine",
            &[
                "[C@H](C)(C(=O)O)N",
                "C(O)(=O)[C@@H](N)C",
                "[C@@H](C)(N)C(=O)O",
                "OC(=O)[C@@H](N)C",
                "O=C([C@H](C)N)O",
                "N[C@H](C(=O)O)C",
            ],
        );
    }

    #[test]
    fn invariance_alanine_d() {
        assert_invariant(
            "D-alanine",
            &[
                "O=C(O)[C@H](N)C",
                "N[C@H](C)C(=O)O",
                "C[C@@H](N)C(O)=O",
                "N[C@@H](C(O)=O)C",
                "OC([C@@H](C)N)=O",
            ],
        );
    }

    #[test]
    fn invariance_2_butanol() {
        assert_invariant(
            "2-butanol",
            &[
                "C[C@@H](CC)O",
                "[C@@H](CC)(C)O",
                "CC[C@@H](O)C",
                "O[C@@H](C)CC",
                "O[C@H](CC)C",
            ],
        );
    }

    #[test]
    fn invariance_bromochlorofluoromethane() {
        assert_invariant(
            "CHFClBr",
            &[
                "[C@@H](Br)(F)Cl",
                "Cl[C@H](Br)F",
                "F[C@H](Cl)Br",
                "Br[C@@H](Cl)F",
                "F[C@@H](Br)Cl",
            ],
        );
    }

    #[test]
    fn invariance_quaternary_center() {
        // No hydrogen on the stereocentre — the four substituents are the only
        // neighbors, exercising the root-atom (no-parent) listing case.
        assert_invariant(
            "C[C@](N)(O)F",
            &[
                "C[C@](F)(N)O",
                "C[C@](N)(O)F",
                "F[C@](N)(C)O",
                "O[C@@](N)(C)F",
                "O[C@](N)(F)C",
                "O[C@](F)(C)N",
            ],
        );
    }

    #[test]
    fn invariance_serine() {
        assert_invariant(
            "serine",
            &[
                "[C@H](N)(C(=O)O)CO",
                "C([C@H](N)CO)(O)=O",
                "C(=O)(O)[C@@H](CO)N",
                "[C@@H](C(O)=O)(N)CO",
                "OC[C@H](C(O)=O)N",
            ],
        );
    }

    // ---- INVARIANCE: multiple stereocentres ------------------------------

    #[test]
    fn invariance_threonine() {
        assert_invariant(
            "threonine",
            &[
                "O=C(O)[C@H](N)[C@@H](C)O",
                "N[C@@H](C(=O)O)[C@@H](C)O",
                "C([C@@H]([C@@H](C)O)N)(O)=O",
                "O[C@@H]([C@H](C(O)=O)N)C",
                "O=C([C@H](N)[C@@H](C)O)O",
            ],
        );
    }

    #[test]
    fn invariance_tartaric_acid() {
        assert_invariant(
            "tartaric acid (R,R)",
            &[
                "OC([C@@H]([C@H](C(=O)O)O)O)=O",
                "C([C@H](O)[C@H](C(=O)O)O)(=O)O",
                "O=C(O)[C@H](O)[C@@H](O)C(O)=O",
                "[C@@H]([C@@H](O)C(=O)O)(C(=O)O)O",
                "O[C@H]([C@H](C(O)=O)O)C(=O)O",
            ],
        );
    }

    #[test]
    fn invariance_cysteine() {
        assert_invariant(
            "L-cysteine",
            &[
                "[C@H](CS)(C(O)=O)N",
                "SC[C@@H](C(O)=O)N",
                "C(S)[C@@H](C(O)=O)N",
                "N[C@H](C(O)=O)CS",
                "OC(=O)[C@H](CS)N",
            ],
        );
    }

    #[test]
    fn invariance_open_chain_sugar() {
        assert_invariant(
            "acyclic polyol",
            &[
                "O[C@@H](C(O)[C@@H](CO)O)CO",
                "[C@H](C([C@H](O)CO)O)(CO)O",
                "OC[C@H](C(O)[C@@H](CO)O)O",
                "OC[C@@H](O)C(O)[C@@H](CO)O",
                "[C@H](C(O)[C@@H](CO)O)(CO)O",
            ],
        );
    }

    // ---- INVARIANCE: single ring + aromatic ------------------------------

    #[test]
    fn invariance_epoxide() {
        assert_invariant(
            "2,3-epoxybutane",
            &[
                "[C@@H]1(O[C@@H]1C)C",
                "O1[C@H](C)[C@H]1C",
                "C[C@@H]1[C@@H](C)O1",
                "O1[C@@H]([C@H]1C)C",
                "C[C@H]1O[C@@H]1C",
            ],
        );
    }

    #[test]
    fn invariance_proline() {
        assert_invariant(
            "proline",
            &[
                "C1CN[C@@H](C1)C(=O)O",
                "N1[C@@H](CCC1)C(O)=O",
                "C1CC[C@@H](C(O)=O)N1",
                "C([C@H]1NCCC1)(=O)O",
                "C1[C@@H](C(O)=O)NCC1",
            ],
        );
    }

    #[test]
    fn invariance_menthol() {
        assert_invariant(
            "menthol",
            &[
                "[C@@H]1(C(C)C)CC[C@@H](C)C[C@H]1O",
                "C1C[C@@H](C)C[C@@H](O)[C@@H]1C(C)C",
                "C[C@@H]1CC[C@@H](C(C)C)[C@@H](C1)O",
                "[C@H]1(C(C)C)[C@H](O)C[C@@H](CC1)C",
                "C[C@H]1C[C@@H](O)[C@@H](CC1)C(C)C",
            ],
        );
    }

    #[test]
    fn invariance_pyranose_sugar() {
        assert_invariant(
            "pyranose",
            &[
                "[C@H]1([C@@H](O)[C@@H]([C@H](C(O)O1)O)O)CO",
                "OC[C@H]1OC(O)[C@@H]([C@H]([C@@H]1O)O)O",
                "O[C@H]1C(O)O[C@@H]([C@@H](O)[C@@H]1O)CO",
                "OC1O[C@H](CO)[C@H]([C@@H]([C@H]1O)O)O",
            ],
        );
    }

    #[test]
    fn invariance_phenylglycine() {
        assert_invariant(
            "phenylglycine",
            &[
                "c1cc(ccc1)[C@@H](C(O)=O)N",
                "N[C@H](C(=O)O)c1ccccc1",
                "OC(=O)[C@@H](N)c1ccccc1",
                "O=C(O)[C@H](c1ccccc1)N",
                "c1ccccc1[C@@H](C(O)=O)N",
            ],
        );
    }

    #[test]
    fn invariance_aromatic_with_chiral_sidechain() {
        assert_invariant(
            "ibuprofen skeleton",
            &[
                "c1([C@H](C)C(=O)O)ccc(cc1)CC(C)C",
                "[C@H](C)(c1ccc(CC(C)C)cc1)C(=O)O",
                "[C@H](C(O)=O)(C)c1ccc(cc1)CC(C)C",
                "O=C([C@H](c1ccc(cc1)CC(C)C)C)O",
                "O=C(O)[C@H](c1ccc(cc1)CC(C)C)C",
            ],
        );
    }

    // ---- DISCRIMINATION --------------------------------------------------

    #[test]
    fn discriminate_alanine_enantiomers() {
        assert_distinct("alanine", &["N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"]);
    }

    #[test]
    fn discriminate_butanol_enantiomers() {
        assert_distinct("2-butanol", &["C[C@H](O)CC", "C[C@@H](O)CC"]);
    }

    #[test]
    fn discriminate_halomethane_enantiomers() {
        assert_distinct("CHFClBr", &["F[C@H](Cl)Br", "F[C@@H](Cl)Br"]);
    }

    #[test]
    fn discriminate_quaternary_enantiomers() {
        assert_distinct("C[C@](N)(O)F", &["C[C@](N)(O)F", "C[C@@](N)(O)F"]);
    }

    #[test]
    fn discriminate_threonine_diastereomers() {
        assert_distinct(
            "threonine diastereomers",
            &["C[C@@H](O)[C@@H](N)C(=O)O", "C[C@H](O)[C@@H](N)C(=O)O"],
        );
    }

    #[test]
    fn discriminate_tartaric_chiral_vs_meso() {
        assert_distinct(
            "tartaric (R,R) vs meso",
            &[
                "OC(=O)[C@H](O)[C@@H](O)C(=O)O",
                "OC(=O)[C@H](O)[C@H](O)C(=O)O",
            ],
        );
    }

    #[test]
    fn discriminate_epoxide_cis_trans() {
        assert_distinct("epoxybutane", &["C[C@H]1O[C@@H]1C", "C[C@H]1O[C@H]1C"]);
    }

    #[test]
    fn discriminate_all_four_halomethane_writings_two_groups() {
        // Two enantiomers, three writings each: exactly two distinct outputs.
        let group_r = ["F[C@H](Cl)Br", "Cl[C@H](Br)F", "Br[C@@H](Cl)F"];
        let group_s = ["F[C@@H](Cl)Br", "Cl[C@@H](Br)F", "Br[C@H](Cl)F"];
        for w in &group_r {
            assert_eq!(canon(w), canon(group_r[0]), "R writing {w} disagreed");
        }
        for w in &group_s {
            assert_eq!(canon(w), canon(group_s[0]), "S writing {w} disagreed");
        }
        assert_ne!(
            canon(group_r[0]),
            canon(group_s[0]),
            "enantiomers collapsed"
        );
    }

    // ---- KNOWN GAPS (documented, currently failing) ----------------------
    //
    // These reproduce open bugs. They are ignored so the suite stays green
    // while keeping the regressions visible; remove `#[ignore]` when fixed.

    // Fused / bridged polycyclic stereocentres (atoms that open more than one
    // ring bond). These exercise the parse-time capture of the true written
    // ring-digit order feeding the index-sorted chirality reference.

    #[test]
    fn invariance_fused_bicyclic() {
        assert_invariant(
            "fused bicyclic",
            &[
                "[C@@H]1(C)C[C@H]2CCCC[C@H]2CC1",
                "[C@@H]1(CC[C@@H]2CCCC[C@@H]2C1)C",
                "C1C[C@@H]2C[C@H](CC[C@@H]2CC1)C",
                "C1[C@@H](C[C@H]2CCCC[C@H]2C1)C",
                "[C@H]12CCCC[C@H]1CC[C@@H](C2)C",
            ],
        );
    }

    #[test]
    fn invariance_camphor() {
        assert_invariant(
            "camphor",
            &[
                "CC1([C@@H]2CC[C@@]1(C(=O)C2)C)C",
                "C1[C@@H]2CC([C@@](C1)(C2(C)C)C)=O",
                "C1[C@@H]2CC([C@](C)(C2(C)C)C1)=O",
                "CC1(C)[C@@H]2CC[C@]1(C)C(=O)C2",
                "C1[C@@]2(C(=O)C[C@@H](C1)C2(C)C)C",
            ],
        );
    }

    #[test]
    fn invariance_bridged_multiring() {
        assert_invariant(
            "bridged multi-ring",
            &[
                "C1CCC[C@@]2([C@H]1C[C@@H](O)CC2)C",
                "C1C[C@@]2(C)[C@@H](C[C@H]1O)CCCC2",
                "C1[C@H](CC[C@]2(C)CCCC[C@@H]21)O",
                "C1[C@@H](C[C@@H]2[C@@](C1)(C)CCCC2)O",
                "C1CCC[C@]2(CC[C@H](O)C[C@H]21)C",
            ],
        );
    }

    // ---- cis/trans double bonds (emitted as directional `/`,`\` bonds) ------

    #[test]
    fn invariance_cis_trans_alkene() {
        assert_invariant("2-butene (E)", &["C/C=C/C", "C(\\C)=C/C", "C(=C/C)\\C"]);
    }

    #[test]
    fn discriminate_cis_trans_alkene() {
        assert_distinct("2-butene E vs Z", &["C/C=C/C", "C/C=C\\C"]);
    }

    #[test]
    fn discriminate_difluoroethene() {
        assert_distinct("difluoroethene E vs Z", &["F/C=C/F", "F/C=C\\F"]);
    }

    #[test]
    fn invariance_maleic_fumaric() {
        // Fumaric acid (E). Different writings must agree.
        assert_invariant(
            "fumaric acid",
            &[
                "OC(=O)/C=C/C(=O)O",
                "O=C(O)/C=C/C(O)=O",
                "OC(=O)/C=C/C(O)=O",
            ],
        );
    }

    /// Writing an allene from the other end reverses the order of all four
    /// carriers, which is an odd permutation, so the equivalent spelling
    /// carries the opposite tag.
    ///
    /// The two spellings this test used to list alongside the first --
    /// `CC(Br)=[C@]=C(C)O` and `OC(C)=[C@@]=C(C)Br` -- are its *enantiomer*:
    /// each transposes one end's two substituents while keeping the tag. They
    /// only passed as invariants while an allene tag meant nothing, which is
    /// what `index_sorted_allene_carriers` fixed.
    #[test]
    fn invariance_allene() {
        assert_invariant(
            "chiral allene",
            &["CC(Br)=[C@]=C(O)C", "OC(C)=[C@@]=C(Br)C"],
        );
        assert_invariant(
            "chiral allene, the other hand",
            &["CC(Br)=[C@@]=C(O)C", "OC(C)=[C@]=C(Br)C"],
        );
    }

    #[test]
    fn discriminate_allene_enantiomers() {
        assert_distinct(
            "allene enantiomers",
            &["CC(Br)=[C@]=C(O)C", "CC(Br)=[C@@]=C(O)C"],
        );
        // Transposing one end's substituents inverts the centre just as
        // surely as flipping the tag does.
        assert_distinct(
            "allene, one end transposed",
            &["CC(Br)=[C@]=C(O)C", "CC(Br)=[C@]=C(C)O"],
        );
    }

    #[test]
    fn discriminate_two_stereogenic_double_bonds() {
        // Two independent E/Z centers separated by a saturated linker.
        assert_distinct(
            "diene with two E/Z centers",
            &[
                "C/C=C/C/C=C/F",
                "C/C=C/C/C=C\\F",
                "C/C=C\\C/C=C/F",
                "C/C=C\\C/C=C\\F",
            ],
        );
    }

    #[test]
    fn invariance_conjugated_diene() {
        assert_invariant(
            "conjugated diene (E,E)",
            &[
                "C/C=C/C=C/C",
                "C(=C/C)\\C=C\\C",
                "C(=C/C=C/C)\\C",
                "C(/C=C/C)=C\\C",
            ],
        );
    }

    #[test]
    fn discriminate_conjugated_diene() {
        // Non-symmetric conjugated diene: four distinct stereoisomers (RDKit).
        assert_distinct(
            "1-fluoro-hexadiene isomers",
            &[
                "C/C=C/C=C/F",
                "C/C=C/C=C\\F",
                "C/C=C\\C=C/F",
                "C/C=C\\C=C\\F",
            ],
        );
    }

    #[test]
    fn invariance_conjugated_triene() {
        assert_invariant(
            "conjugated triene",
            &[
                "OC(=O)/C=C/C=C/C=C/C(O)=O",
                "C(=C/C=C/C(=O)O)\\C=C\\C(O)=O",
                "C(=C/C(=O)O)\\C=C\\C=C\\C(=O)O",
            ],
        );
    }

    #[test]
    fn discriminate_two_stereogenic_double_bonds_linker() {
        // Two E/Z centers separated by one carbon, RDKit-verified as 4 isomers.
        assert_distinct(
            "F/C=C/CC=CC isomers",
            &[
                "C/C=C/C/C=C/F",
                "C/C=C/C/C=C\\F",
                "C/C=C\\C/C=C/F",
                "C/C=C\\C/C=C\\F",
            ],
        );
    }

    #[test]
    fn invariance_base_canonization_symmetric() {
        // Achiral graph-symmetric skeleton (palindromic chain, N one end / O the
        // other) — nauty must use the atom colouring to pin the labeling.
        assert_invariant(
            "symmetric backbone",
            &["NC(C)CCCCCCC(O)C", "OC(C)CCCCCCC(N)C", "CC(N)CCCCCCC(C)O"],
        );
    }

    #[test]
    fn invariance_ring_bridge_automorphism() {
        // Para-disubstituted cyclohexane: the two -CH2CH2- bridges swap under a
        // graph automorphism that flips both stereocentre tags. Canonicalizing the
        // tag assignment under the automorphism group makes it deterministic.
        assert_invariant(
            "para-halocyclohexane",
            &[
                "C1C[C@H](CC[C@H]1Br)Cl",
                "C1[C@H](CC[C@H](C1)Br)Cl",
                "Cl[C@H]1CC[C@H](CC1)Br",
                "Br[C@H]1CC[C@@H](Cl)CC1",
            ],
        );
    }

    // ---- Higher-order stereo: octahedral / trigonal-bipyramidal / square-planar

    #[test]
    fn invariance_octahedral() {
        assert_invariant(
            "octahedral cobalt",
            &[
                "[Co@OH18]([SH])([Br])([I])([CH3])([F])[Cl]",
                "[I][Co@OH28]([Cl])([Br])([F])([CH3])[SH]",
                "[Br][Co@OH2]([CH3])([I])([SH])([Cl])[F]",
                "[CH3][Co@OH5]([F])([Cl])([I])([SH])[Br]",
            ],
        );
    }

    #[test]
    fn invariance_trigonal_bipyramidal() {
        assert_invariant(
            "trigonal bipyramidal arsenic",
            &[
                "S[As@TB1](Br)(F)(Cl)N",
                "N[As@TB4](F)(Cl)(S)Br",
                "[As@TB16](Cl)(F)(N)(S)Br",
                "F[As@TB17](Br)(Cl)(N)S",
            ],
        );
    }

    #[test]
    fn invariance_square_planar() {
        assert_invariant(
            "square planar platinum",
            &[
                "[Pt@SP2]([NH2])([Cl])([Br])[F]",
                "[NH2][Pt@SP2]([Cl])([F])[Br]",
                "[NH2][Pt@SP1]([Br])([Cl])[F]",
                "[NH2][Pt@SP3]([Br])([F])[Cl]",
            ],
        );
    }

    #[test]
    fn discriminate_octahedral_isomers() {
        assert_distinct(
            "octahedral isomers",
            &[
                "S[Co@OH1](F)(I)(Cl)(C)Br",
                "S[Co@OH2](F)(I)(Cl)(C)Br",
                "S[Co@OH5](F)(I)(Cl)(C)Br",
            ],
        );
    }

    #[test]
    fn a_labelled_hydrogen_on_a_stereocentre_keeps_its_tag() {
        // The order a tag is read against has to be the order the writer uses,
        // and a `[2H]` cannot fold into an `H` count -- it is written as its own
        // atom, at the end of the branch list rather than at the front where a
        // folded hydrogen goes. Reading it at the front is an odd permutation,
        // so the tag flipped on every rewrite and the canonical form alternated
        // between `@` and `@@` for ever. PubChem's CIDs 101060209 and 101060211
        // are the deuterated silicon stereocentres that found it.
        for smiles in [
            "[2H][Si@](C)(N)O",
            "[Si@]([2H])(C)(N)O",
            "[2H][C@](C)(N)O",
            "[3H][C@@](C)(N)O",
            "[2H][Si@](C1=CC=CC=C1)(C2=CC=CC3=C2C(=CC=C3)N(C)C)OC(C)C",
        ] {
            let once = canon(smiles);
            let twice = canon(&once);
            assert_eq!(once, twice, "{smiles} was not stable: {once} then {twice}");
        }
    }

    #[test]
    fn several_copies_of_one_arm_do_not_leave_the_tags_to_the_input_order() {
        // A canonical labelling is unique only up to the graph's automorphisms,
        // and a chirality tag is not part of the graph. This tryptophan
        // dendrimer (PubChem CID 129909078) carries nine copies of one arm with
        // the tags spread across them, so nothing in the coloured graph says
        // which copy belongs at which canonical position and the tags came out
        // in whatever order the input held them. The two writings below are the
        // same molecule -- the second is what the canonizer made of the first --
        // and they used to canonicalize apart.
        //
        // Taking the smallest tag vector the automorphism group can produce is
        // the other way to settle this, and it is what the canonizer does for
        // symmetric molecules, but it has to walk the group and this one's runs
        // to millions. A dendrimer is the case that needs the tag in the
        // colouring rather than a truncated walk, which is why the test uses a
        // real one instead of something shorter.
        assert_invariant(
            "tryptophan dendrimer, nine arms",
            &[
                "C1=CC=C2C(=C1)C(=CN2)C[C@H](C(=O)O)NC(=O)CCC(CCC(=O)N[C@H](CC3=CNC4=CC=CC=C43)C(=O)O)(CCC(=O)N[C@@H](CC5=CNC6=CC=CC=C65)C(=O)O)NC(=O)CCOCC(COCCC(=O)NC(CCC(=O)N[C@H](CC7=CNC8=CC=CC=C87)C(=O)O)(CCC(=O)N[C@H](CC9=CNC1=CC=CC=C19)C(=O)O)CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O)(COCCC(=O)NC(CCC(=O)N[C@H](CC1=CNC2=CC=CC=C21)C(=O)O)(CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O)CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O)COCCC(=O)NC(CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O)(CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O)CCC(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O",
                "OC(=O)[C@H](NC(=O)CCC(NC(=O)CCOCC(COCCC(=O)NC(CCC(=O)N[C@H](Cc1c[nH]c2ccccc21)C(O)=O)(CCC(=O)N[C@H](Cc3c[nH]c4ccccc43)C(O)=O)CCC(=O)N[C@@H](Cc5c[nH]c6ccccc65)C(O)=O)(COCCC(=O)NC(CCC(=O)N[C@H](Cc7c[nH]c8ccccc87)C(O)=O)(CCC(=O)N[C@H](Cc9c[nH]c%10ccccc%109)C(O)=O)CCC(=O)N[C@@H](Cc%11c[nH]c%12ccccc%12%11)C(O)=O)COCCC(=O)NC(CCC(=O)N[C@@H](Cc%13c[nH]c%14ccccc%14%13)C(O)=O)(CCC(=O)N[C@@H](Cc%15c[nH]c%16ccccc%16%15)C(O)=O)CCC(=O)N[C@@H](Cc%17c[nH]c%18ccccc%18%17)C(O)=O)(CCC(=O)N[C@@H](Cc%19c[nH]c%20ccccc%20%19)C(O)=O)CCC(=O)N[C@@H](Cc%21c[nH]c%22ccccc%22%21)C(O)=O)Cc%23c[nH]c%24ccccc%24%23",
            ],
        );
    }

    #[test]
    fn discriminate_trigonal_bipyramidal_isomers() {
        assert_distinct(
            "TB isomers",
            &["S[As@TB1](F)(Cl)(Br)N", "S[As@TB2](F)(Cl)(Br)N"],
        );
    }

    /// A geometry whose one end carries only a hydrogen the writer folds into
    /// its atom cannot be written, and must not steer the rest of the
    /// canonical form either. RDKit issue 7759.
    #[test]
    fn unwritable_geometry_does_not_steer_the_canonical_form() {
        use crate::graph_algorithms::mol_canonization::canonize_mol;
        use crate::prelude::*;
        for smiles in [
            "[H]/[O+]=C1/[C@H]2C[C@H](C2)[C@]12CC2",
            "[OH+]=C1[C@H]2C[C@H](C2)[C@@]13CC3",
            "[H]/N=C(/C)CC",
        ] {
            let molecule = MolecularGraph::from_smiles_single(smiles).expect("parses");
            let written = canonize_mol(&molecule).to_smiles();
            let reread = MolecularGraph::from_smiles_single(&written).expect("reads back");
            assert_eq!(canonize_mol(&reread).to_smiles(), written, "{smiles}");
        }
        let one = MolecularGraph::from_smiles_single("[H]/[O+]=C1/[C@H]2C[C@H](C2)[C@]12CC2")
            .expect("parses");
        let other = MolecularGraph::from_smiles_single("[OH+]=C1[C@H]2C[C@H](C2)[C@@]13CC3")
            .expect("parses");
        assert_eq!(
            canonize_mol(&one).to_smiles(),
            canonize_mol(&other).to_smiles()
        );
        // A deuterium is written as an atom, so its geometry stays.
        let deuterated = MolecularGraph::from_smiles_single("[2H]/N=C(/C)CC").expect("parses");
        assert!(canonize_mol(&deuterated).to_smiles().contains('/'));
    }

    /// A tag is kept exactly when inverting it gives another molecule, so a
    /// tag on a centre or double bond with two equivalent substituents goes,
    /// whatever the substituents are, and the molecule written with it equals
    /// the molecule written without it.
    #[test]
    fn tags_that_make_no_stereoisomer_are_dropped() {
        use crate::graph_algorithms::mol_canonization::canonize_mol;
        use crate::prelude::*;
        let canonical = |smiles: &str| {
            canonize_mol(&MolecularGraph::from_smiles_single(smiles).expect("parses")).to_smiles()
        };
        for (tagged, plain) in [
            ("C/C=C(/F)F", "CC=C(F)F"),
            ("C/C=C(\\F)F", "CC=C(F)F"),
            ("C/C=[N+](/O)O", "CC=[N+](O)O"),
            ("C/C(C)=N/C", "CC(C)=NC"),
            ("C[C@H](C)O", "CC(C)O"),
            ("F[C@](Cl)(CC)CC", "FC(Cl)(CC)CC"),
        ] {
            assert_eq!(canonical(tagged), canonical(plain), "{tagged}");
        }
    }

    /// Dependent stereo survives: the substituents of each centre are
    /// equivalent, but inverting one centre gives a different diastereomer.
    #[test]
    fn dependent_stereo_is_kept() {
        use crate::graph_algorithms::mol_canonization::canonize_mol;
        use crate::prelude::*;
        let canonical = |smiles: &str| {
            canonize_mol(&MolecularGraph::from_smiles_single(smiles).expect("parses")).to_smiles()
        };
        for (one, other) in [
            // cis- and trans-1,4-dimethylcyclohexane
            ("C[C@H]1CC[C@@H](C)CC1", "C[C@H]1CC[C@H](C)CC1"),
            // cis- and trans-1,3-dimethylcyclobutane
            ("C[C@H]1C[C@@H](C)C1", "C[C@H]1C[C@H](C)C1"),
            // meso- and (R,R)-tartaric acid
            (
                "O[C@@H]([C@@H](O)C(O)=O)C(O)=O",
                "O[C@H]([C@@H](O)C(O)=O)C(O)=O",
            ),
            // ribitol and xylitol: C3 is pseudo-asymmetric
            (
                "OC[C@H](O)[C@@H](O)[C@H](O)CO",
                "OC[C@H](O)[C@H](O)[C@H](O)CO",
            ),
            // (E)- and (Z)-cyclodecene: rings of eight or more keep geometry
            ("C1CCC/C=C/CCCC1", "C1CCC/C=C\\CCCC1"),
        ] {
            let (a, b) = (canonical(one), canonical(other));
            assert_ne!(a, b, "{one} vs {other}");
            assert!(
                a.contains('@') || a.contains('/') || a.contains('\\'),
                "{one} lost its stereo"
            );
        }
    }

    /// Every assignment of `@`/`@@` to the three marked centres of `template`
    /// (written with `{}` for each mark), grouped by canonical string.
    fn spellings_by_canonical_form(
        template: &str,
    ) -> std::collections::BTreeMap<String, Vec<String>> {
        let mut groups: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for bits in 0..8u8 {
            let mut smiles = template.to_string();
            for centre in 0..3 {
                let mark = if bits >> centre & 1 == 1 { "@@" } else { "@" };
                smiles = smiles.replacen("{}", mark, 1);
            }
            groups.entry(canon(&smiles)).or_default().push(smiles);
        }
        groups
    }

    /// Two descriptors can each be removable alone but not together. In
    /// cis,cis,trans-1,3,5-trimethylcyclohexane, inverting either centre of
    /// the cis pair gives the same isomer, but inverting both gives the
    /// all-cis isomer, so all three descriptors stay. The eight spellings fall
    /// into the two isomers InChI and RDKit find, six and two.
    #[test]
    fn descriptors_removable_alone_but_not_together_are_kept() {
        for (template, sizes) in [
            ("C[C{}H]1C[C{}H](C)C[C{}H](C)C1", vec![2, 6]),
            ("O[C{}H]1C[C{}H](O)C[C{}H](O)C1", vec![2, 6]),
            ("C[C{}H]1[C{}H](C)[C{}H]1C", vec![2, 6]),
        ] {
            let groups = spellings_by_canonical_form(template);
            let mut found: Vec<usize> = groups.values().map(Vec::len).collect();
            found.sort_unstable();
            assert_eq!(found, sizes, "{template}: {groups:#?}");
            for canonical in groups.keys() {
                assert_eq!(canonical.matches("[C@").count(), 3, "{canonical}");
            }
        }
    }

    /// 2,3,4-Trihydroxyglutaric acid has two meso forms, in which C3 is
    /// pseudo-asymmetric and keeps its descriptor, and a pair of enantiomers,
    /// in which C3 is not stereogenic and loses it.
    #[test]
    fn a_pseudo_asymmetric_centre_keeps_its_descriptor_only_in_the_meso_forms() {
        let groups = spellings_by_canonical_form("OC(=O)[C{}H](O)[C{}H](O)[C{}H](O)C(=O)O");
        let mut marks: Vec<(usize, usize)> = groups
            .iter()
            .map(|(canonical, spellings)| (canonical.matches("[C@").count(), spellings.len()))
            .collect();
        marks.sort_unstable();
        assert_eq!(marks, [(2, 2), (2, 2), (3, 2), (3, 2)], "{groups:#?}");
    }

    /// A chain of eleven quaternary carbons, each carrying two identical
    /// stereo branches, has 2^11 symmetries that permute its descriptors,
    /// more than are listed one by one, so its configuration is labelled with
    /// gadgets. Two spellings are the same molecule exactly when every unit
    /// carries the same pair of configurations, in either order.
    #[test]
    fn a_configuration_with_many_symmetries_is_labelled_exactly() {
        const UNITS: usize = 11;
        let write = |pairs: &[(bool, bool)]| {
            let mark = |clockwise: bool| if clockwise { "@@" } else { "@" };
            let units: String = pairs
                .iter()
                .map(|&(a, b)| format!("C(C[C{}H](F)Cl)(C[C{}H](F)Cl)", mark(a), mark(b)))
                .collect();
            format!("OC{units}N")
        };
        let configurations: Vec<Vec<(bool, bool)>> = (0..4u32)
            .map(|seed| {
                (0..UNITS)
                    .map(|unit| {
                        let bits = (seed * 7 + unit as u32 * 3) % 4;
                        (bits & 1 == 1, bits & 2 == 2)
                    })
                    .collect()
            })
            .collect();
        let mut forms = std::collections::BTreeMap::new();
        for (index, pairs) in configurations.iter().enumerate() {
            let swapped: Vec<(bool, bool)> = pairs
                .iter()
                .enumerate()
                .map(|(unit, &(a, b))| if unit % 2 == 0 { (b, a) } else { (a, b) })
                .collect();
            let (one, other) = (canon(&write(pairs)), canon(&write(&swapped)));
            assert_eq!(one, other, "configuration {index}");
            assert_eq!(one.matches("[C@").count(), 2 * UNITS, "{one}");
            let unordered: Vec<(bool, bool)> =
                pairs.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
            forms.entry(one).or_insert_with(Vec::new).push(unordered);
        }
        for (form, keys) in &forms {
            assert!(
                keys.windows(2).all(|w| w[0] == w[1]),
                "{form} merges {keys:?}"
            );
        }
        let distinct: std::collections::BTreeSet<_> = configurations
            .iter()
            .map(|pairs| {
                pairs
                    .iter()
                    .map(|&(a, b)| (a.min(b), a.max(b)))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(forms.len(), distinct.len());
    }

    /// Square-planar descriptors are cleaned like tetrahedral ones: with four
    /// equal ligands every arrangement is the same and the descriptor goes;
    /// with two pairs, the cis and the trans arrangement stay apart.
    #[test]
    fn square_planar_descriptors_are_kept_exactly_when_they_tell_isomers_apart() {
        for smiles in ["[Pt@SP1](Cl)(Cl)(Cl)Cl", "[Pt@SP2](Cl)(Cl)(Cl)Cl"] {
            assert!(!canon(smiles).contains('@'), "{smiles}");
        }
        let forms: std::collections::BTreeSet<String> = [
            "[Pt@SP1](N)(N)(Cl)Cl",
            "[Pt@SP2](N)(N)(Cl)Cl",
            "[Pt@SP3](N)(N)(Cl)Cl",
        ]
        .iter()
        .map(|smiles| canon(smiles))
        .collect();
        assert_eq!(forms.len(), 2, "{forms:?}");
        assert!(forms.iter().all(|form| form.contains("@SP")), "{forms:?}");
    }

    /// A double bond in a ring of fewer than eight atoms has no geometry to
    /// state; a mark on it is dropped.
    #[test]
    fn small_ring_double_bonds_carry_no_geometry() {
        use crate::graph_algorithms::mol_canonization::canonize_mol;
        use crate::prelude::*;
        let molecule = MolecularGraph::from_smiles_single("C1C/C=C\\CCC1").expect("parses");
        let written = canonize_mol(&molecule).to_smiles();
        assert!(
            !written.contains('/') && !written.contains('\\'),
            "{written}"
        );
    }

    /// Every double bond of an annulene states a geometry, and canonizing the
    /// canonical form changes nothing. The inversion test compared SMILES, and
    /// the writer spells a [16]annulene with one bond inverted the same as
    /// the annulene, so it dropped two stereogenic bonds. PubChem CIDs
    /// 5382015, 5463130 and 6221721.
    #[test]
    fn annulene_geometry_is_kept_and_canonical_twice_is_canonical() {
        use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
        for smiles in [
            "COC(=O)/C/1=C(/C=C\\C=C/C=C1)\\C(=O)OC",
            "C\\1=C/C=C\\C=C\\C=C/C=C/C=C\\C=C\\C=C1",
            "C\\1=C/C=C\\C=C\\C=C\\C=C/C=C/C=C/C=C1",
        ] {
            let once = canonicalize_and_sort_smiles(smiles, true).expect("parses");
            let twice = canonicalize_and_sort_smiles(&once, true).expect("reparses");
            assert_eq!(once, twice, "{smiles}");
            let marks = once.matches(['/', '\\']).count();
            assert!(marks >= 4, "{smiles} lost its geometry: {once}");
        }
    }

    /// Every geometry of a conjugated ring survives writing and reading.
    ///
    /// Around a ring of conjugated double bonds each single bond's mark serves
    /// the double bonds on both sides of it, which ties the geometries by a
    /// parity: with marks on ring bonds alone, only the patterns with an even
    /// number of cis bonds (as seen from the ring) can be spelled, and the rest
    /// came back with one bond flipped. RDKit's writer has the same limit. The
    /// writer now spells the others by writing one hydrogen at each end of one
    /// ring bond as an atom, `C(/[H])`, and every pattern of cyclooctatetraene,
    /// [12]annulene and a cyclooctatetraene diester reads back as written.
    #[test]
    fn every_conjugated_ring_geometry_is_written_losslessly() {
        use crate::graph_algorithms::mol_canonization::canonize_mol;
        use crate::molecule::chirality::ChiralClass;
        use crate::prelude::*;
        let is_ct = |c: ChiralClass| {
            matches!(
                c,
                ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
            )
        };
        // Per ring double bond, sorted, whether its two ring neighbours are cis.
        let ring_geometry = |m: &MolecularGraph| -> Vec<bool> {
            let carbon_subs = |x: usize, y: usize| -> Vec<usize> {
                m.atom_bonds()[x]
                    .iter()
                    .map(|bond| bond.target())
                    .filter(|&s| s != y)
                    .collect()
            };
            let mut cis = Vec::new();
            for a in 0..m.len() {
                for bond in &m.atom_bonds()[a] {
                    let b = bond.target();
                    if bond.bond_order() != BondOrder::Double
                        || b < a
                        || !is_ct(m.get_chiral_class(a))
                        || !is_ct(m.get_chiral_class(b))
                    {
                        continue;
                    }
                    let (sa, sb) = (carbon_subs(a, b), carbon_subs(b, a));
                    // The ring neighbour is the carbon that is itself an end of
                    // another ring double bond.
                    let ring = |subs: &[usize]| {
                        *subs
                            .iter()
                            .find(|&&s| is_ct(m.get_chiral_class(s)))
                            .expect("ring neighbour")
                    };
                    let (ra, rb) = (ring(&sa), ring(&sb));
                    let trans = (m.get_chiral_class(a) != m.get_chiral_class(b))
                        ^ (ra != sa[0])
                        ^ (rb != sb[0]);
                    cis.push(!trans);
                }
            }
            cis
        };
        for smiles in [
            "C1=CC=CC=CC=C1",
            "C1=CC=CC=CC=CC=CC=C1",
            "COC(=O)C1=C(C=CC=CC=C1)C(=O)OC",
        ] {
            let base = MolecularGraph::from_smiles_single(smiles).expect("parses");
            let doubles: Vec<(usize, usize)> = (0..base.len())
                .flat_map(|a| {
                    base.atom_bonds()[a]
                        .iter()
                        .filter(move |bond| {
                            bond.bond_order() == BondOrder::Double && a < bond.target()
                        })
                        .map(move |bond| (a, bond.target()))
                })
                .filter(|&(a, b)| base.atomic_numbers()[a] == 6 && base.atomic_numbers()[b] == 6)
                .collect();
            for pattern in 0u32..(1 << doubles.len()) {
                let mut m = base.clone();
                m.initialize_chiral_classes();
                let classes = m.chiral_classes_mut().expect("initialized");
                for (k, &(a, b)) in doubles.iter().enumerate() {
                    classes[a] = ChiralClass::CisTransCounterclockwise;
                    classes[b] = if pattern >> k & 1 == 1 {
                        ChiralClass::CisTransClockwise
                    } else {
                        ChiralClass::CisTransCounterclockwise
                    };
                }
                let once = canonize_mol(&m);
                let written = once.to_smiles();
                let back =
                    canonize_mol(&MolecularGraph::from_smiles_single(&written).expect("reparses"));
                let mut expected = ring_geometry(&once);
                let mut found = ring_geometry(&back);
                expected.sort_unstable();
                found.sort_unstable();
                assert_eq!(expected, found, "{smiles} pattern {pattern:b}: {written}");
                assert_eq!(written, back.to_smiles(), "{smiles} pattern {pattern:b}");
            }
        }
    }

    /// A three-coordinate centre's lone pair stands where an implicit hydrogen
    /// would: right after the from-atom, or first when the centre starts the
    /// string, with the atom's own bracket hydrogen after it. Read lone pair
    /// last, a centre written first meant the mirror image of the same centre
    /// written later, so RDKit's writings of RDKit issue #8089's
    /// bis(phosphine) canonized to two molecules.
    #[test]
    fn lone_pair_takes_the_implicit_hydrogen_slot() {
        use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
        let canon = |s: &str| canonicalize_and_sort_smiles(s, true).expect("parses");
        for (first, later) in [
            ("[S@@](C)(=O)CC", "C[S@](=O)CC"),
            ("[P@H](C)CC", "C[P@H]CC"),
            ("[P@@]([H])(C)CC", "C[P@@H]CC"),
            ("[B@@-](C)(F)Cl", "C[B@-](F)Cl"),
            ("[N@@](C)(F)Cl", "C[N@](F)Cl"),
            (
                "[P@@H](/C(=C\\[P@H]C#N)P=O)C#N",
                "N#C[P@@H]/C=C(/P=O)[P@@H]C#N",
            ),
        ] {
            assert_eq!(canon(first), canon(later), "{first} vs {later}");
        }
        // A bracket hydrogen and an explicit one in the same place agree.
        assert_eq!(canon("C[P@@H]CC"), canon("C[P@@]([H])CC"));
        // And the two configurations stay two.
        assert_ne!(canon("[S@](C)(=O)CC"), canon("C[S@](=O)CC"));
    }
}

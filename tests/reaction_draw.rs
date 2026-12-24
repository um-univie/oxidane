use oxidane::molecule::draw::{
    ItsAtomRole, ItsBondChange, ItsGraph, ReactionDrawMode, ReactionDrawOptions, reaction_to_svg,
};
use oxidane::molecule::reaction::ReactionSmarts;
use oxidane::prelude::*;

fn mol(s: &str) -> MolecularGraph {
    MolecularGraph::from_smiles_single(s).unwrap()
}

#[test]
fn diels_alder_rule_scheme_and_its() {
    let rxn = ReactionSmarts::parse(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]-1",
    )
    .unwrap();

    let its = rxn.to_its_graph();
    assert_eq!(its.atoms().len(), 6);
    assert_eq!(its.bonds().len(), 6);
    let formed = its
        .bonds()
        .iter()
        .filter(|b| matches!(b.change, ItsBondChange::Formed(_)))
        .count();
    let changed = its
        .bonds()
        .iter()
        .filter(|b| matches!(b.change, ItsBondChange::Changed { .. }))
        .count();
    assert_eq!(formed, 2);
    assert_eq!(changed, 4);

    let scheme_svg = rxn.to_svg();
    assert!(scheme_svg.starts_with("<svg"));
    assert!(scheme_svg.contains("data-reaction-mode=\"scheme\""));
    assert!(scheme_svg.contains("data-reaction-arrow=\"true\""));
    assert!(scheme_svg.contains(">+<"));
    assert!(!scheme_svg.contains("NaN") && !scheme_svg.contains("inf"));

    let its_svg = rxn.to_its_svg();
    assert!(its_svg.starts_with("<svg"));
    assert!(its_svg.contains("data-reaction-mode=\"its\""));
    assert_eq!(its_svg.matches("data-its-change=\"formed\"").count(), 2);
    assert_eq!(its_svg.matches("data-its-change=\"changed\"").count(), 4);
    assert!(its_svg.contains("data-its-legend=\"true\""));
    assert!(!its_svg.contains("NaN") && !its_svg.contains("inf"));
}

#[test]
fn dpo_enolization_keeps_transferring_hydrogen_visible() {
    let rxn =
        ReactionSmarts::parse_dpo("[C:1](-[H:4])-[C:2]=[O:3]>>[C:1]=[C:2]-[O:3]-[H:4]").unwrap();
    let its = rxn.to_its_graph();
    assert_eq!(its.atoms().len(), 4);
    assert!(its.atoms().iter().all(|a| a.keep_visible));
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Formed(_)))
            .count(),
        1
    );
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Broken(_)))
            .count(),
        1
    );
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Changed { .. }))
            .count(),
        2
    );

    let mut opts = ReactionDrawOptions::its();
    opts.show_bond_labels = true;
    opts.show_atom_maps = Some(true);
    let svg = rxn.to_its_svg_with_options(&opts);
    assert!(svg.contains("data-its-bond-labels=\"true\""));
    assert!(svg.contains("0→1"));
    assert!(svg.contains("1→0"));
    assert!(svg.contains("1→2"));
    assert!(svg.contains("2→1"));
    assert!(svg.contains(">H<"));
}

#[test]
fn concrete_applied_its_and_scheme() {
    let aldol =
        ReactionSmarts::parse("[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]")
            .unwrap();
    let gly = mol("OCC=O");
    let hcho = mol("C=O");
    let graphs = aldol.apply_to_its(&[&gly, &hcho]);
    assert!(!graphs.is_empty());

    // Formed C-C bond and 2->1 carbonyl C=O change are both present.
    assert!(
        graphs[0]
            .bonds()
            .iter()
            .any(|b| matches!(b.change, ItsBondChange::Formed(_)))
    );
    assert!(graphs[0].bonds().iter().any(|b| matches!(
        b.change,
        ItsBondChange::Changed {
            from: oxidane::molecule::bond::BondOrder::Double,
            to: oxidane::molecule::bond::BondOrder::Single
        }
    )));

    let scheme_svg = aldol.apply_to_svg(&[&gly, &hcho], &ReactionDrawOptions::scheme());
    assert!(scheme_svg.contains("data-reaction-mode=\"scheme\""));
    assert!(scheme_svg.contains("data-highlights=\"true\""));

    let its_svg = aldol.apply_to_svg(&[&gly, &hcho], &ReactionDrawOptions::its());
    assert!(its_svg.contains("data-reaction-mode=\"its\""));
    assert!(its_svg.contains("data-its-change=\"formed\""));
}

#[test]
fn charge_change_and_empty_sides() {
    let deprot = ReactionSmarts::parse("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]").unwrap();
    let its = deprot.to_its_graph();
    assert!(its.atoms().iter().any(|a| a.role == ItsAtomRole::Modified));
    let svg = deprot.to_its_svg();
    assert!(svg.contains("0→−"));

    let a = mol("CCO");
    let b = mol("CC=O");
    let empty_r = reaction_to_svg::<MolecularGraph>(&[], &[&b], &ReactionDrawOptions::scheme());
    assert!(empty_r.contains("∅"));
    let empty_p = reaction_to_svg::<MolecularGraph>(&[&a], &[], &ReactionDrawOptions::scheme());
    assert!(empty_p.contains("∅"));

    let mut mapped_r = mol("[C:1]-[O:2]");
    mapped_r.atom_classes = Some(vec![1, 2, 0, 0, 0, 0]);
    let mut mapped_p = mol("[C:1]=[O:2]");
    mapped_p.atom_classes = Some(vec![1, 2, 0, 0]);
    let mapped_its = ItsGraph::from_mapped_molecules(&[&mapped_r], &[&mapped_p]);
    let mut opts = ReactionDrawOptions::its();
    opts.mode = ReactionDrawMode::Its;
    let mapped_svg = mapped_its.to_svg_with_options(&opts);
    assert!(mapped_svg.contains("data-its-change=\"changed\""));
}

#[test]
fn visual_previews_render() {
    // The previews are written for inspection only when this names a directory.
    let out_dir = std::env::var_os("OXIDANE_PREVIEW_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &out_dir {
        std::fs::create_dir_all(dir).unwrap();
    }

    let write_svg = |name: &str, svg: String| {
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>"), "{name}");
        let Some(out_dir) = &out_dir else {
            return;
        };
        // Add white background so PNG conversion is crisp on dark/light viewers.
        let with_bg = svg.replacen(
            "</title>",
            "</title><rect width=\"100%\" height=\"100%\" fill=\"white\"/>",
            1,
        );
        std::fs::write(out_dir.join(format!("{name}.svg")), with_bg).unwrap();
    };

    // 1. Diels-Alder rule (Scheme + ITS + ITS with bond labels)
    let da = ReactionSmarts::parse(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]-1",
    )
    .unwrap();
    let mut s_opts = ReactionDrawOptions::scheme();
    s_opts.title = Some("Diels-Alder (rule scheme)".into());
    write_svg("01_diels_alder_scheme", da.to_svg_with_options(&s_opts));

    let mut i_opts = ReactionDrawOptions::its();
    i_opts.title = Some("Diels-Alder (rule ITS)".into());
    i_opts.show_atom_maps = Some(true);
    i_opts.show_bond_labels = true;
    write_svg("02_diels_alder_its", da.to_its_svg_with_options(&i_opts));

    // 2. DPO Keto-Enol (explicit H transfer)
    let enol =
        ReactionSmarts::parse_dpo("[C:1](-[H:4])-[C:2]=[O:3]>>[C:1]=[C:2]-[O:3]-[H:4]").unwrap();
    let mut e_s = ReactionDrawOptions::scheme();
    e_s.title = Some("Keto-enol DPO (scheme)".into());
    write_svg("03_enol_dpo_scheme", enol.to_svg_with_options(&e_s));

    let mut e_i = ReactionDrawOptions::its();
    e_i.title = Some("Keto-enol DPO (ITS)".into());
    e_i.show_atom_maps = Some(true);
    write_svg("04_enol_dpo_its", enol.to_its_svg_with_options(&e_i));

    // 3. Concrete Aldol addition: glycolaldehyde + formaldehyde
    let aldol =
        ReactionSmarts::parse("[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]")
            .unwrap();
    let gly = mol("OCC=O");
    let hcho = mol("C=O");
    let mut a_s = ReactionDrawOptions::scheme();
    a_s.title = Some("Aldol: glycolaldehyde + formaldehyde".into());
    write_svg(
        "05_aldol_concrete_scheme",
        aldol.apply_to_svg(&[&gly, &hcho], &a_s),
    );

    let mut a_i = ReactionDrawOptions::its();
    a_i.title = Some("Aldol ITS: glycolaldehyde + formaldehyde".into());
    a_i.show_bond_labels = true;
    write_svg(
        "06_aldol_concrete_its",
        aldol.apply_to_svg(&[&gly, &hcho], &a_i),
    );

    // 4. Concrete Amide coupling: benzoic acid + methylamine
    let amide =
        ReactionSmarts::parse("[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]").unwrap();
    let acid = mol("c1ccccc1C(=O)O");
    let amine = mol("CN");
    let mut m_s = ReactionDrawOptions::scheme();
    m_s.title = Some("Amide coupling (scheme)".into());
    write_svg(
        "07_amide_concrete_scheme",
        amide.apply_to_svg(&[&acid, &amine], &m_s),
    );

    let mut m_i = ReactionDrawOptions::its();
    m_i.title = Some("Amide coupling (ITS)".into());
    write_svg(
        "08_amide_concrete_its",
        amide.apply_to_svg(&[&acid, &amine], &m_i),
    );

    // 5. Deprotonation (charge change)
    let deprot = ReactionSmarts::parse("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]").unwrap();
    let acetic = mol("CC(=O)O");
    let mut d_i = ReactionDrawOptions::its();
    d_i.title = Some("Acetic acid deprotonation (ITS)".into());
    write_svg(
        "09_deprot_concrete_its",
        deprot.apply_to_svg(&[&acetic], &d_i),
    );
}

/// The scheme of `molecule >> water`.
fn scheme(molecule: &MolecularGraph) -> String {
    reaction_to_svg(&[molecule], &[&mol("O")], &ReactionDrawOptions::scheme())
}

#[test]
fn schemes_tell_stereoisomers_apart() {
    for (one, other) in [
        ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),
        ("C/C=C/C", "C/C=C\\C"),
    ] {
        assert_ne!(scheme(&mol(one)), scheme(&mol(other)), "{one} and {other}");
        assert_eq!(scheme(&mol(one)), scheme(&mol(one)));
    }
}

#[test]
fn applied_schemes_keep_the_stereochemistry_of_spectators() {
    let oxidation = ReactionSmarts::parse("[CH2:1][OH:2]>>[C:1]=[O:2]").unwrap();
    let draw = |smiles| oxidation.apply_to_svg(&[&mol(smiles)], &ReactionDrawOptions::scheme());
    assert_ne!(draw("C[C@H](N)CO"), draw("C[C@@H](N)CO"));
}

/// Broken, formed and otherwise changed bonds of a mapped reaction.
fn changes(reactant: &str, product: &str) -> (usize, usize, usize) {
    let its = ItsGraph::from_mapped_molecules(&[&mol(reactant)], &[&mol(product)]);
    let count =
        |test: fn(&ItsBondChange) -> bool| its.bonds().iter().filter(|b| test(&b.change)).count();
    (
        count(|c| matches!(c, ItsBondChange::Broken(_))),
        count(|c| matches!(c, ItsBondChange::Formed(_))),
        count(|c| matches!(c, ItsBondChange::Changed { .. })),
    )
}

#[test]
fn hydrogens_of_mapped_atoms_change_only_by_their_number() {
    assert_eq!(changes("[CH3:1][CH3:2]", "[CH3:1][CH3:2]"), (0, 0, 0));
    assert_eq!(
        changes("[CH3:1][CH2:2][Br:3]", "[CH3:1][CH2:2][Cl:4]"),
        (1, 1, 0)
    );
    // Methanol to formaldehyde loses one hydrogen on each atom.
    assert_eq!(changes("[CH3:1][OH:2]", "[CH2:1]=[O:2]"), (2, 0, 1));
    // A deuterium is not a hydrogen.
    assert_eq!(changes("[CH3:1][OH:2]", "[CH2:1]([2H])[OH:2]"), (1, 1, 0));
}

#[test]
fn atoms_with_more_bonds_than_a_molecule_allows_are_drawn() {
    // Six broken and six formed bonds at one sulfur.
    let sulfur = mol("F[S:1](F)(F)(F)(F)F");
    let its = ItsGraph::from_mapped_molecules(&[&sulfur], &[&sulfur]);
    assert_eq!(its.bonds().len(), 12);
    let svg = its.to_svg();
    assert_eq!(svg.matches("data-its-change=\"broken\"").count(), 6);
    assert_eq!(svg.matches("data-its-change=\"formed\"").count(), 6);
    assert!(!svg.contains("NaN") && !svg.contains("inf"));

    let crowded = format!(
        "[U:1]{}[F:12]",
        (2..12).map(|i| format!("([F:{i}])")).collect::<String>()
    );
    let rule = ReactionSmarts::parse(&format!("{crowded}>>{crowded}")).unwrap();
    assert!(rule.to_its_svg().starts_with("<svg"));
    assert!(rule.to_svg().contains("more than 10 neighbours"));
}

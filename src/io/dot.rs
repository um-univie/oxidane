use crate::io::ToSMILES;
use crate::molecule::Molecule;
use crate::molecule::graph::GraphInternals;
use petgraph::dot::Dot;
use std::io::Write;

/// Writes the molecule's graph, with bonds as nodes and implicit hydrogens
/// drawn, as Graphviz DOT.
///
/// Without a `file_name` the file is named after the molecule's SMILES, with
/// every character a file name cannot safely hold -- `/`, `\`, `*`, `:` and
/// the like -- replaced by `_`.
///
/// # Errors
///
/// Any error creating or writing the file.
pub fn to_dot_file<T: Molecule + ToSMILES>(
    mol: &T,
    file_name: Option<&str>,
) -> std::io::Result<()> {
    let file_name = if let Some(file_name) = file_name {
        file_name.to_string()
    } else {
        let mol_name: String = mol
            .to_smiles()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || "()[]=#@+-.%".contains(c) {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        format!("{}.dot", mol_name)
    };
    let graph = mol.to_ungraph_with_edge_nodes_and_implicit_hydrogens();
    let mut output = std::fs::File::create(file_name)?;
    let dot = Dot::new(&graph);
    write!(output, "{:?}", dot)
}

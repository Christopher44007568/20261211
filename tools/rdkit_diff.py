#!/usr/bin/env python3
"""Optional independent topology differential against RDKit.

The delivered project does not depend on RDKit. This script is a development
oracle. It uses the CLI batch JSONL output and compares graph topology and
atom metadata for a curated SMILES corpus.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "smiles_cli"

RDKIT_SITE = os.environ.get("RDKIT_PYTHONPATH", "/tmp/smiles-oracle/site")
if Path(RDKIT_SITE).exists():
    sys.path.insert(0, RDKIT_SITE)


VALID_CASES = [
    "C",
    "O",
    "N",
    "CC",
    "C=C",
    "C#C",
    "CCO",
    "CO",
    "CC(=O)O",
    "CC(=O)C",
    "C=O",
    "COC",
    "CN",
    "CCl",
    "ClCCl",
    "ClC(Cl)Cl",
    "ClC(Cl)(Cl)Cl",
    "CCBr",
    "CI",
    "O=C=O",
    "[C-]#[O+]",
    "NC(N)=O",
    "NCC(=O)O",
    "N[C@@H](C)C(=O)O",
    "C[C@H](O)C(=O)O",
    "O=C(O)[C@@H](O)[C@@H](O)C(=O)O",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "OS(=O)(=O)O",
    "OP(=O)(O)O",
    "[O-][N+](=O)[O-]",
    "[O-]S(=O)(=O)[O-]",
    "[O-]P(=O)([O-])[O-]",
    "[NH4+]",
    "[OH-]",
    "[OH3+]",
    "[Na+].[Cl-]",
    "[Fe+2]",
    "[Fe+3]",
    "[Mg+2]",
    "[Ca+2]",
    "[Zn+2]",
    "[13C]",
    "[14C]",
    "[15N]",
    "[18O]",
    "[32S]",
    "[35Cl]",
    "[79Br]",
    "[127I]",
    "[235U]",
    "[238U]",
    "[2H]O[2H]",
    "[13CH4]",
    "[C@@H]",
    "[C:12]",
    "*C",
    "[*]",
    "[*:7]",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "O=C(O)c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "O=[N+]([O-])c1ccccc1",
    "c1ccc2ccccc2c1",
    "c1ccc2cc3ccccc3cc2c1",
    "c1ccc(-c2ccccc2)cc1",
    "C1CC1",
    "C1CCC1",
    "C1CCCC1",
    "C1CCCCC1",
    "C1=CCCCC1",
    "C1=CC=CC=C1",
    "C=1CCCCC1",
    "C1CCCCC=1",
    "C%10CC%10",
    "C1CC1C1CC1",
    "C1CC1.C1CC1",
    "C1CC2CCC1C2",
    "C1C2CC3CC1CC(C2)C3",
    "C12C3C4C1C5C4C3C25",
    "C/C=C/F",
    "F/C=C\\F",
    "C/C=C\\C",
    "c1cc[nH]c1",
    "[nH]1cccc1",
    "n1ccccc1",
    "c1ccoc1",
    "c1ccsc1",
    "c1nccnc1",
    "c1ccc2[nH]ccc2c1",
    "C[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
]

INVALID_CASES = [
    "C(C)(C)(C)(C)C",
    "C#C#C",
    "C1.C1",
    "C1",
    "C(",
    "C()",
    "[",
    "[13X]",
    "C%1",
    ".C",
    "C.",
    "C..C",
    "C?",
]


def bond_type_name(rdkit_bond_type: object) -> str:
    name = str(rdkit_bond_type).split(".")[-1]
    return {
        "SINGLE": "single",
        "DOUBLE": "double",
        "TRIPLE": "triple",
        "AROMATIC": "aromatic",
        "UNSPECIFIED": "unspecified",
    }.get(name, name.lower())


def edge_set(graph: dict) -> set[tuple[int, int, str]]:
    edges = set()
    for bond in graph["bonds"]:
        left, right = sorted((bond["begin"], bond["end"]))
        edges.add((left, right, bond["type"]))
    return edges


def main() -> int:
    try:
        from rdkit import Chem  # type: ignore
    except ImportError:
        print("RDKit not available; skipping optional differential test")
        return 0

    if not BINARY.exists():
        raise SystemExit(f"missing {BINARY}; run make first")

    corpus = VALID_CASES + INVALID_CASES
    with tempfile.NamedTemporaryFile("w", suffix=".smi", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(corpus) + "\n")
        corpus_path = Path(tmp.name)
    try:
        completed = subprocess.run(
            [str(BINARY), "batch", "--file", str(corpus_path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            print(completed.stderr)
            return 1
        records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
        by_input = {record["input"]: record["result"] for record in records}
    finally:
        corpus_path.unlink(missing_ok=True)

    mismatches: list[dict] = []
    compared = 0
    for smiles in VALID_CASES:
        ours = by_input[smiles]
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            mismatches.append({"smiles": smiles, "problem": "RDKit rejected curated valid case"})
            continue
        if not ours["ok"]:
            mismatches.append(
                {"smiles": smiles, "problem": "our parser rejected", "error": ours.get("error")}
            )
            continue
        compared += 1
        graph = ours["graph"]
        if len(graph["atoms"]) != mol.GetNumAtoms():
            mismatches.append(
                {
                    "smiles": smiles,
                    "problem": "atom count",
                    "ours": len(graph["atoms"]),
                    "rdkit": mol.GetNumAtoms(),
                }
            )
            continue
        for index, atom in enumerate(graph["atoms"]):
            rdkit_atom = mol.GetAtomWithIdx(index)
            if atom["atomic_number"] != rdkit_atom.GetAtomicNum():
                mismatches.append({"smiles": smiles, "problem": f"atomic number {index}"})
            if atom["isotope"] != rdkit_atom.GetIsotope():
                mismatches.append({"smiles": smiles, "problem": f"isotope {index}"})
            if atom["charge"] != rdkit_atom.GetFormalCharge():
                mismatches.append({"smiles": smiles, "problem": f"charge {index}"})
            if atom["hydrogen_count"] != rdkit_atom.GetNumExplicitHs():
                mismatches.append(
                    {
                        "smiles": smiles,
                        "problem": f"explicit H {index}",
                        "ours": atom["hydrogen_count"],
                        "rdkit": rdkit_atom.GetNumExplicitHs(),
                    }
                )
            if atom["atom_class"] != rdkit_atom.GetAtomMapNum():
                mismatches.append({"smiles": smiles, "problem": f"atom class {index}"})

        rdkit_edges = set()
        for bond in mol.GetBonds():
            left, right = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            rdkit_edges.add((left, right, bond_type_name(bond.GetBondType())))
        if edge_set(graph) != rdkit_edges:
            mismatches.append(
                {
                    "smiles": smiles,
                    "problem": "edge set",
                    "ours_only": sorted(edge_set(graph) - rdkit_edges),
                    "rdkit_only": sorted(rdkit_edges - edge_set(graph)),
                }
            )

    rejected_invalid = 0
    for smiles in INVALID_CASES:
        if not by_input[smiles]["ok"]:
            rejected_invalid += 1
        else:
            mismatches.append({"smiles": smiles, "problem": "invalid case was accepted"})

    report = {
        "ok": not mismatches,
        "valid_compared": compared,
        "valid_cases": len(VALID_CASES),
        "invalid_cases": len(INVALID_CASES),
        "invalid_rejected": rejected_invalid,
        "mismatches": mismatches,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "rdkit-diff-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "mismatches"}, indent=2))
    if mismatches:
        print(json.dumps(mismatches[:10], indent=2, ensure_ascii=False))
        return 1
    print("RDKit differential comparison passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

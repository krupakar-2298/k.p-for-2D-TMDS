#!/usr/bin/env python3
"""
Extract the final atomic coordinates from a Quantum ESPRESSO relax output.

Usage:
    python extract_final_coords.py relax.out
    python extract_final_coords.py relax.out -o final_positions.txt --xyz final.xyz

What it does:
  * Finds the LAST "ATOMIC_POSITIONS" block in the output (= most recent
    ionic step, or the final structure if the run finished).
  * Writes it in a format you can paste directly into a new QE input file.
  * Optionally writes an .xyz file (angstrom only) for VESTA / OVITO / etc.
  * If the output contains CELL_PARAMETERS (vc-relax), the last one is saved too.
  * Tells you whether the run actually finished ("Begin final coordinates"
    / "JOB DONE") so you know if the structure is truly relaxed.
"""
import argparse
import re
import sys


def read_last_block(lines, keyword):
    """Return (header_line, [data_lines]) for the last block starting with keyword."""
    idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(keyword):
            idx = i
    if idx is None:
        return None, []

    data = []
    for line in lines[idx + 1:]:
        if not line.strip():          # blank line ends the block
            break
        data.append(line.rstrip("\n"))
    return lines[idx].strip(), data


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outfile", help="QE output file (e.g. relax.out)")
    ap.add_argument("-o", "--output", default="final_positions.txt",
                    help="where to write the ATOMIC_POSITIONS block")
    ap.add_argument("--xyz", default=None,
                    help="also write an .xyz file (only valid if units are angstrom)")
    args = ap.parse_args()

    with open(args.outfile, "r", errors="replace") as fh:
        lines = fh.readlines()
    text = "".join(lines)

    # --- atomic positions -------------------------------------------------
    header, atoms = read_last_block(lines, "ATOMIC_POSITIONS")
    if not atoms:
        sys.exit("No ATOMIC_POSITIONS block found in " + args.outfile)

    n_blocks = sum(1 for l in lines if l.lstrip().startswith("ATOMIC_POSITIONS"))
    m = re.search(r"number of atoms/cell\s*=\s*(\d+)", text)
    nat = int(m.group(1)) if m else None
    if nat is not None and nat != len(atoms):
        print(f"WARNING: expected {nat} atoms but last block has {len(atoms)} "
              f"(file may be truncated).", file=sys.stderr)

    out = [header] + atoms

    # --- cell (vc-relax only) ---------------------------------------------
    cell_header, cell = read_last_block(lines, "CELL_PARAMETERS")
    if cell:
        out = [cell_header] + cell + [""] + out

    with open(args.output, "w") as fh:
        fh.write("\n".join(out) + "\n")

    # --- optional xyz -----------------------------------------------------
    if args.xyz:
        if "angstrom" not in header.lower():
            print("Skipping xyz: positions are not in angstrom "
                  f"({header}).", file=sys.stderr)
        else:
            with open(args.xyz, "w") as fh:
                fh.write(f"{len(atoms)}\nfinal structure from {args.outfile}\n")
                for a in atoms:
                    p = a.split()
                    fh.write(f"{p[0]:2s} {float(p[1]):14.8f} "
                             f"{float(p[2]):14.8f} {float(p[3]):14.8f}\n")

    # --- status -----------------------------------------------------------
    finished = ("Begin final coordinates" in text) or ("JOB DONE" in text)
    converged = "bfgs converged" in text
    print(f"{header}")
    print(f"Atoms in last block : {len(atoms)}")
    print(f"Ionic steps found   : {n_blocks}")
    print(f"Cell block found    : {'yes' if cell else 'no (fixed-cell relax)'}")
    print(f"BFGS converged      : {'yes' if converged else 'NO'}")
    print(f"Job finished        : {'yes' if finished else 'NO - these are the last completed step, not a final relaxed structure'}")
    print(f"Written to          : {args.output}" + (f", {args.xyz}" if args.xyz else ""))


if __name__ == "__main__":
    main()

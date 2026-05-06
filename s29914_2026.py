# ============================================================
# Album number : s29914
# Date         : 2026-05-06
# Description  : Bioinformatics toolkit for DNA sequence generation and analysis.
#                Produces pseudorandom nucleotide sequences, exports them in
#                FASTA format, and runs motif search, ORF detection,
#                sliding-window GC profiling, and strand operations.
# ============================================================

import random
import csv
from collections import Counter, namedtuple
from typing import Iterator


ORFRecord = namedtuple('ORFRecord', ['start', 'end', 'length', 'frame'])


_COMPLEMENT_MAP: dict[str, str] = {
    'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C',
    'a': 't', 't': 'a', 'c': 'g', 'g': 'c',
}


CODON_TABLE: dict[str, str] = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

STOP_CODONS: frozenset[str] = frozenset({'TAA', 'TAG', 'TGA'})
NUCLEOTIDES: tuple[str, ...] = ('A', 'C', 'G', 'T')



def generate_sequence(length: int) -> str:
    """Returns a random DNA sequence of the specified length.

    Uses random.choices for efficiency – it picks all characters in one call
    instead of looping with random.choice.
    """
    return ''.join(random.choices(NUCLEOTIDES, k=length))


def calculate_stats(sequence: str) -> dict:
    """Returns a dictionary of sequence statistics.

    Keys: 'A', 'C', 'G', 'T' (float, %), 'GC' (float, %).
    Only uppercase nucleotide characters are counted (ignores inserted name).
    """
    # Counter tallies all characters; we then pick only the four nucleotides
    counts = Counter(c for c in sequence if c.isupper())
    total = sum(counts[n] for n in NUCLEOTIDES)

    if total == 0:
        return {n: 0.0 for n in NUCLEOTIDES} | {'GC': 0.0}

    stats: dict[str, float] = {
        nuc: round(counts[nuc] / total * 100, 2) for nuc in NUCLEOTIDES
    }
    stats['GC'] = round((counts['G'] + counts['C']) / total * 100, 2)
    return stats


def insert_name(sequence: str, name: str) -> str:
    """Inserts a name at a random position in the sequence.

    Name is written in lowercase so it is visually distinct from the
    uppercase nucleotides and is not counted in biological statistics.
    """
    pos = random.randint(0, len(sequence))
    # Slice-and-join is equivalent to the original but expressed more explicitly
    before, after = sequence[:pos], sequence[pos:]
    return f"{before}{name.lower()}{after}"


def _chunk_sequence(sequence: str, width: int) -> Iterator[str]:
    """Generator that yields successive fixed-width chunks of *sequence*."""
    for start in range(0, len(sequence), width):
        yield sequence[start:start + width]


def format_fasta(seq_id: str, description: str,
                 sequence: str, line_width: int = 80) -> str:
    """Returns a formatted FASTA record as a string.

    Header: '>{seq_id} {description}' (description omitted when empty).
    Sequence is wrapped to *line_width* characters per line.
    """
    header = f">{seq_id} {description}".rstrip() if description else f">{seq_id}"
    body = '\n'.join(_chunk_sequence(sequence, line_width))
    return f"{header}\n{body}\n"



def validate_positive_int(prompt: str,
                           min_val: int = 1,
                           max_val: int = 100_000) -> int:
    """Gets an integer from the user within [min_val, max_val].

    Keeps asking until valid input is received instead of raising an exception.
    """
    error_msg = f"Error: value must be an integer in the range [{min_val}, {max_val}]."
    while True:
        raw = input(prompt)
        try:
            value = int(raw)
        except ValueError:
            print(error_msg)
            continue
        if min_val <= value <= max_val:
            return value
        print(error_msg)


def validate_id(prompt: str) -> str:
    """Gets a non-empty, whitespace-free sequence ID from the user."""
    while True:
        seq_id = input(prompt).strip()
        if not seq_id:
            print("Error: ID cannot be empty.")
        elif any(ch.isspace() for ch in seq_id):
            print("Error: ID cannot contain whitespace.")
        else:
            return seq_id



def find_motif(sequence: str, motif: str) -> list[int]:
    """Returns all 1-based start positions of *motif* in the biological part of *sequence*.

    Only uppercase characters are considered (the inserted name is ignored).
    """
    # Extract only uppercase nucleotides for a clean search target
    clean = ''.join(c for c in sequence if c.isupper())
    motif_up = motif.upper()
    positions: list[int] = []
    start = 0
    while (idx := clean.find(motif_up, start)) != -1:
        positions.append(idx + 1)   # convert to 1-based index
        start = idx + 1
    return positions


def run_motif_search(sequence: str) -> None:
    """Interactive wrapper: asks for a motif and prints all occurrences."""
    motif = input("Enter the motif to search for (e.g. ATG): ").strip().upper()
    if not motif:
        print("Motif cannot be empty, search skipped.")
        return

    positions = find_motif(sequence, motif)
    if positions:
        hit_word = "time" if len(positions) == 1 else "times"
        print(f"Motif '{motif}' was found {len(positions)} {hit_word}. "
              f"Positions (1-based):")
        print(', '.join(map(str, positions)))
    else:
        print(f"Motif '{motif}' was not found in the sequence.")



def complement(sequence: str) -> str:
    """Returns the complement of *sequence* using the _COMPLEMENT_MAP dict."""
    # Using dict.get with a fallback preserves non-nucleotide characters
    return ''.join(_COMPLEMENT_MAP.get(c, c) for c in sequence)


def reverse_complement(sequence: str) -> str:
    """Returns the reverse complement of *sequence*."""
    return complement(sequence)[::-1]


def add_complement_records(seq_id: str, description: str, sequence: str) -> str:
    """Builds and returns FASTA records for complement and reverse complement strands."""
    clean = ''.join(c for c in sequence if c.isupper())

    suffix_desc = f" of {description}" if description else f" of {seq_id}"

    comp_record = format_fasta(
        f"{seq_id}_complement",
        f"Complement{suffix_desc}",
        complement(clean),
    )
    rev_comp_record = format_fasta(
        f"{seq_id}_revcomp",
        f"Reverse complement{suffix_desc}",
        reverse_complement(clean),
    )
    return comp_record + rev_comp_record


def transcribe_to_mrna(sequence: str) -> str:
    """Transcribes a DNA sequence to mRNA by replacing T with U."""
    clean = ''.join(c for c in sequence if c.isupper())
    return clean.replace('T', 'U')


def add_mrna_record(seq_id: str, description: str, sequence: str) -> str:
    """Appends an mRNA FASTA record derived from *sequence*."""
    mrna = transcribe_to_mrna(sequence)
    label = f"mRNA transcript of {description}" if description else f"mRNA transcript of {seq_id}"
    return format_fasta(f"{seq_id}_mRNA", label, mrna)


def _gc_windows(sequence: str, window_size: int,
                step: int = 1) -> Iterator[tuple[int, float]]:
    """Generator: yields (1-based start position, GC%) for each window."""
    clean = ''.join(c for c in sequence if c.isupper())
    for start in range(0, len(clean) - window_size + 1, step):
        window = clean[start:start + window_size]
        gc_pct = round((window.count('G') + window.count('C')) / window_size * 100, 2)
        yield (start + 1, gc_pct)


def sliding_window_gc(sequence: str, window_size: int,
                      step: int = 1) -> list[tuple[int, float]]:
    """Returns a list of (1-based start, GC%) tuples for a sliding window analysis."""
    return list(_gc_windows(sequence, window_size, step))


def save_sliding_window_csv(seq_id: str,
                             results: list[tuple[int, float]]) -> str:
    """Saves sliding-window results to a CSV file and returns the filename."""
    filename = f"{seq_id}_gc_window.csv"
    with open(filename, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['start_position', 'gc_content'])
        writer.writerows(results)
    return filename


def run_sliding_window(seq_id: str, sequence: str) -> None:
    """Interactive wrapper for sliding-window GC analysis."""
    clean_len = sum(1 for c in sequence if c.isupper())
    if clean_len < 2:
        print("The sequence is too short for sliding window analysis.")
        return

    window_size = validate_positive_int(
        f"Enter sliding window width [1, {clean_len}]: ",
        min_val=1,
        max_val=clean_len,
    )
    results = sliding_window_gc(sequence, window_size)
    csv_file = save_sliding_window_csv(seq_id, results)
    print(f"Sliding window GC analysis completed. Results saved to: {csv_file}")

    preview = results[:5]
    print(f"  First {len(preview)} window(s):")
    for pos, gc in preview:
        print(f"    Position {pos}: {gc:.2f}% GC")


def _scan_frame(sequence: str, frame: int,
                min_length: int) -> list[ORFRecord]:
    """Scans a single reading frame for ORFs meeting the minimum length."""
    found: list[ORFRecord] = []
    i = frame
    while i < len(sequence) - 2:
        if sequence[i:i + 3] != 'ATG':
            i += 3
            continue
        # Potential ORF start found
        start = i
        j = start + 3
        while j <= len(sequence) - 3:
            codon = sequence[j:j + 3]
            if codon in STOP_CODONS:
                orf_len = (j + 3) - start
                if orf_len >= min_length:
                    found.append(ORFRecord(
                        start=start + 1,   # 1-based
                        end=j + 3,
                        length=orf_len,
                        frame=frame + 1,
                    ))
                i = j + 3   # resume scanning after the stop codon
                break
            j += 3
        else:
            # No stop codon found in this frame from this start
            i += 3
    return found


def find_orfs(sequence: str, min_length: int = 100) -> list[ORFRecord]:
    """Finds all ORFs across the three forward reading frames.

    Returns a list of ORFRecord namedtuples sorted by start position.
    """
    clean = ''.join(c for c in sequence if c.isupper())
    all_orfs: list[ORFRecord] = []
    for frame in range(3):
        all_orfs.extend(_scan_frame(clean, frame, min_length))
    all_orfs.sort(key=lambda r: r.start)
    return all_orfs


def run_orf_finder(sequence: str) -> None:
    """Interactive wrapper: asks for a minimum ORF length and prints results."""
    clean_len = sum(1 for c in sequence if c.isupper())
    min_len = validate_positive_int(
        "Enter minimum ORF length in nucleotides [1, 10000]: ",
        min_val=1,
        max_val=min(10_000, clean_len),
    )
    orfs = find_orfs(sequence, min_length=min_len)
    if orfs:
        print(f"\n{len(orfs)} ORF(s) found (minimum length: {min_len} nt):")
        for orf in orfs:
            print(f"  Frame +{orf.frame}: position {orf.start}–{orf.end}, "
                  f"length {orf.length} nt")
    else:
        print(f"No ORFs with minimum length {min_len} nt were found.")



def print_stats(stats: dict, length: int) -> None:
    """Prints nucleotide percentages and GC content to stdout."""
    print(f"\nSequence statistics (n={length}):")
    for nuc in NUCLEOTIDES:
        print(f"  {nuc}: {stats[nuc]:.2f}%")
    print(f"  GC-content: {stats['GC']:.2f}%")


def _preview_fasta(content: str, n_lines: int = 4) -> None:
    """Prints the first *n_lines* lines of a FASTA string followed by '...'."""
    lines = content.splitlines()
    for line in lines[:n_lines]:
        print(f"  {line}")
    if len(lines) > n_lines:
        print("  ...")



def main() -> None:
    """Orchestrates the full program flow."""
    print("=" * 50)
    print("  FASTA Sequence Generator")
    print("=" * 50)


    length = validate_positive_int("Enter sequence length: ")
    seq_id = validate_id("Enter sequence ID: ")
    description = input("Enter sequence description (can be empty): ").strip()
    name = input("Enter your name: ").strip()


    raw_sequence = generate_sequence(length)
    sequence = insert_name(raw_sequence, name)

    stats = calculate_stats(sequence)
    print_stats(stats, length)


    fasta_parts = [
        format_fasta(seq_id, description, sequence),
        add_complement_records(seq_id, description, sequence),
        add_mrna_record(seq_id, description, sequence),
    ]
    fasta_content = ''.join(fasta_parts)


    output_file = f"{seq_id}.fasta"
    with open(output_file, 'w', encoding='utf-8') as fh:
        fh.write(fasta_content)

    print(f"\nSequence saved to file: {output_file}")
    print(f"\nFirst lines of the '{output_file}' file:")
    _preview_fasta(fasta_content)


    print("\n--- Motif Search ---")
    run_motif_search(sequence)

    print("\n--- Sliding Window GC Analysis ---")
    run_sliding_window(seq_id, sequence)

    print("\n--- ORF Detection ---")
    run_orf_finder(sequence)

    print("\nProgram completed.")


if __name__ == "__main__":
    main()
# crispr_sim.py
from Bio.Seq import Seq
from Bio import SeqIO
import random
import pandas as pd
import numpy as np

# ---------- Utilities ----------
def revcomp(seq):
    return str(Seq(seq).reverse_complement())

def find_ngg_sites(dna_seq):
    """Find all SpCas9 NGG PAM sites and return guide info.
    Returns list of dicts: {guide, pam, strand, pam_pos (0-based index of PAM first base), cut_pos (0-based) }"""
    seq = dna_seq.upper()
    n = len(seq)
    guides = []
    # + strand: look for NGG, guide is 20nt immediately 5' of PAM
    for i in range(n-2):
        pam = seq[i:i+3]
        if pam[1:] == "GG":
            guide_start = i-20
            guide_end = i
            if guide_start >= 0:
                guide = seq[guide_start:guide_end]
                # SpCas9 cuts 3 bp upstream of PAM on target strand -> cut between positions guide_end-3 and guide_end-3+1
                cut_pos = guide_end - 3  # 0-based index where cut occurs between cut_pos-1 and cut_pos
                guides.append({
                    "guide": guide,
                    "pam": pam,
                    "strand": "+",
                    "pam_pos": i,
                    "cut_pos": cut_pos
                })
    # - strand: search revcomp for NGG, but map coordinates to original sequence
    rc = revcomp(seq)
    for i in range(len(rc)-2):
        pam = rc[i:i+3]
        if pam[1:] == "GG":
            guide_start = i-20
            guide_end = i
            if guide_start >= 0:
                guide_rc = rc[guide_start:guide_end]
                guide = revcomp(guide_rc)  # map back to original strand sequence (5'->3')
                # compute pam_pos on original seq:
                # pam in rc at i corresponds to original positions (n - (i+3)) .. (n - i -1)
                pam_pos_orig = n - (i + 3)
                # cut_pos on original: cut occurs 3 bp upstream of PAM on target (which is - strand), so map accordingly:
                cut_pos_rc = guide_end - 3
                # map cut_pos_rc to original:
                cut_pos_orig = n - cut_pos_rc
                guides.append({
                    "guide": guide,
                    "pam": pam,
                    "strand": "-",
                    "pam_pos": pam_pos_orig,
                    "cut_pos": cut_pos_orig
                })
    return guides

# ---------- scoring (simple) ----------
def simple_guide_score(guide):
    # basic heuristics: GC 40-60 preferred, penalize homopolymers
    g = guide.upper()
    gc = (g.count("G") + g.count("C")) / len(g)
    score = 100
    # GC content penalty
    if gc < 0.4:
        score -= int((0.4 - gc) * 200)  # up to -80
    if gc > 0.6:
        score -= int((gc - 0.6) * 200)  # up to -80
    # homopolymer penalty
    max_run = max(len(run) for run in ''.join(ch if ch==g[i] else ' ' for i,ch in enumerate(g)).split())
    # simpler: penalize runs of >=4 same base
    if any(g[i:i+4] in ["AAAA","TTTT","CCCC","GGGG"] for i in range(len(g)-3)):
        score -= 20
    # ensure within 0-100
    score = max(0, min(100, score))
    return score

# ---------- repair simulation ----------
def simulate_nhej(seq, cut_pos, trials=1000, del_prob=0.7, ins_prob=0.3, max_del=10, max_ins=4):
    """Simulate NHEJ outcomes around cut_pos (0-based). Returns dict of outcome->count."""
    outcomes = {}
    n = len(seq)
    for _ in range(trials):
        r = random.random()
        if r < del_prob:
            d = random.randint(1, max_del)
            # delete d bases centered at cut_pos; remove starting at cut_pos-d//2 for variance
            start = max(0, cut_pos - random.randint(0, d-1))
            end = min(n, start + d)
            edited = seq[:start] + seq[end:]
            key = f"del_{start}_{end-1}"  # inclusive coords
        else:
            i = random.randint(1, max_ins)
            # random inserted sequence
            ins_seq = ''.join(random.choices("ACGT", k=i))
            # insert at cut_pos
            edited = seq[:cut_pos] + ins_seq + seq[cut_pos:]
            key = f"ins_{cut_pos}_{ins_seq}"
        outcomes[key] = outcomes.get(key, 0) + 1
    return outcomes

# ---------- coding effect ----------
def assess_coding_effect(orig_seq, edited_seq, cds_start=0, cds_end=None):
    """Translate and compare, cds_start is 0-based. cds_end exclusive or None=end."""
    if cds_end is None: cds_end = len(orig_seq)
    orig_cds = orig_seq[cds_start:cds_end]
    edited_cds = edited_seq[cds_start:cds_end] if len(edited_seq) >= cds_end else edited_seq[cds_start:]
    # trim to multiple of 3 for translation (note: frameshifts will lead to premature stops)
    def translate_safe(s):
        # cut at first stop codon for clarity
        prot = str(Seq(s).translate(to_stop=False))
        return prot
    prot_orig = translate_safe(orig_cds)
    prot_edited = translate_safe(edited_cds)
    # determine frameshift if length changes mod 3
    frameshift = (len(edited_cds) - len(orig_cds)) % 3 != 0
    # check premature stop or truncation
    stop_pos = prot_edited.find("*")
    premature = stop_pos != -1
    return {
        "prot_orig": prot_orig,
        "prot_edited": prot_edited,
        "frameshift": frameshift,
        "premature_stop": premature,
        "edited_cds_len": len(edited_cds),
        "orig_cds_len": len(orig_cds)
    }

# ---------- Example usage ----------
if __name__ == "__main__":
    # example short DNA (coding) sequence
    dna = ("ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"  # example (from NCBI sample)
           "ATG" * 20 + "TGA")  # extended so we have longer CDS
    guides = find_ngg_sites(dna)
    rows = []
    for g in guides:
        score = simple_guide_score(g["guide"])
        rows.append({**g, "score": score})
    df = pd.DataFrame(rows)
    print("Found guides:", len(df))
    if not df.empty:
        print(df.head())

    # pick top guide
    if not df.empty:
        best = df.sort_values("score", ascending=False).iloc[0].to_dict()
        print("Best guide:", best)
        outcomes = simulate_nhej(dna, int(best["cut_pos"]), trials=500)
        # summarize frameshift fraction by sampling few outcomes and assessing coding effect
        sample_outcomes = random.sample(list(outcomes.items()), min(30, len(outcomes)))
        fs_count = 0
        for k,cnt in sample_outcomes:
            if k.startswith("del"):
                parts = k.split("_")
                s = int(parts[1]); e = int(parts[2])
                edited = dna[:s] + dna[e+1:]
            else:
                # ins
                parts = k.split("_")
                pos = int(parts[1]); seqins = parts[2]
                edited = dna[:pos] + seqins + dna[pos:]
            res = assess_coding_effect(dna, edited, cds_start=0)
            if res["frameshift"]:
                fs_count += 1
        print(f"Estimated frameshift proportion (sample): {fs_count/len(sample_outcomes):.2f}")

# You-said-CRISPR-Based-Gene-Editing-Simulation
Building a computational model to simulate CRISPR-Cas9 gene editing. Tools: Python/BioPython, Geneious, Benchling.

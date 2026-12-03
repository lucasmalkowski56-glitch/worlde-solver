"""Build the French word lists and the word-frequency priors (English + French).

Run once, the generated files in data/ are committed so nobody else has to:
    pip install pylexique wordfreq
    python scripts/build_data.py [path/to/lexique-dicollecte-fr-v6.4.1.txt]

French words come from Lexique383 (shipped inside the pylexique package).
The optional Dicollecte file (github.com/chrplr/openlexicon, datasets-info/Dicollecte)
is only used to spot proper nouns, which Lexique does not tag.
Frequencies come from wordfreq.
"""

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from wordfreq import word_frequency, zipf_frequency

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_ZIPF = 3.0   # rare-word cutoff for French answers (about 1 in 10,000 words)

# leftovers that the filters above miss: elisions, prefixes, and personal names that
# also exist as lowercase words (louis, marie ...). Chosen by hand after reading the list.
BLOCKLIST = {"jusqu", "judeo", "sacro", "socio", "hydro", "astro", "intra",
             "sammy", "lynch", "perou", "ferte", "greco", "reich", "salam",
             "louis", "marie", "jesus", "maria", "oscar", "camus", "damas", "curie",
             "jules", "henry", "peter", "donna", "diane", "elise", "fanny", "jenny",
             "penny", "robin", "serge", "tommy", "ramon", "renee", "rosie", "aimee",
             "allie", "amine", "blair", "bloom", "bayer", "berne", "cesar", "fritz",
             "grace", "judas", "macon", "milan", "mises", "moise", "muret", "paolo",
             "parme", "pekin", "pepin", "piper", "tesla", "venus", "massa", "alain",
             "jacob", "karen", "lloyd", "bobby", "verne"}


def norm(word: str) -> str:
    """Lowercase and remove accents; oe/ae ligatures are spelled out (cœur -> coeur)."""
    word = word.lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def read_lexique():
    import pylexique
    path = Path(pylexique.__file__).parent / "Lexique383" / "Lexique383.txt"
    with open(path, encoding="cp1252") as f:          # the file is not UTF-8
        return list(csv.DictReader(f, delimiter="\t"))


def proper_nouns(dicollecte_path, candidates):
    """Words that Dicollecte only knows as a capitalised name (npr/prn tag)."""
    names, common = set(), set()
    with open(dicollecte_path, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            form, tags = parts[2], parts[4].split()
            n = norm(form)
            if n not in candidates:
                continue
            if form[:1].isupper() and ("npr" in tags or "prn" in tags):
                names.add(n)
            elif form[:1].islower():
                common.add(n)
    return names - common


def build_french(dicollecte_path):
    forms = defaultdict(list)            # normalised word -> Lexique rows
    for row in read_lexique():
        n = norm(row["1_ortho"])
        if re.fullmatch("[a-z]{5}", n):
            forms[n].append(row)

    def plural_only(rows):
        """True if every noun/adjective reading of the word is a plural (cases, dames)."""
        nouns = [r for r in rows if r["4_cgram"].startswith(("NOM", "ADJ"))]
        return bool(nouns) and all(r["6_nombre"] == "p" for r in nouns)

    # answers: not plural, not rare, not a proper noun
    answers = {w for w, rows in forms.items()
               if not plural_only(rows) and max(zipf_frequency(r["1_ortho"], "fr") for r in rows) >= MIN_ZIPF}
    if dicollecte_path:
        answers -= proper_nouns(dicollecte_path, answers)
    else:
        print("warning: no Dicollecte file given, proper nouns were not filtered")
    answers -= BLOCKLIST
    answers = sorted(answers)

    allowed_extra = sorted(set(forms) - set(answers))   # every other valid form
    prior = {}
    for w in answers:   # frequency of the accented spelling(s), summed per plain word
        prior[w] = sum(word_frequency(r["1_ortho"], "fr") for r in {r["1_ortho"]: r for r in forms[w]}.values())
    return answers, allowed_extra, prior


def write_words(path, words):
    path.write_text("\n".join(words) + "\n", encoding="utf-8")


def write_prior(path, answers, prior):
    path.write_text("".join(f"{w} {prior[w]:.6g}\n" for w in answers), encoding="utf-8")


def main():
    dicollecte = sys.argv[1] if len(sys.argv) > 1 else None

    answers, extra, prior = build_french(dicollecte)
    (DATA / "fr").mkdir(exist_ok=True)
    write_words(DATA / "fr" / "answers.txt", answers)
    write_words(DATA / "fr" / "allowed.txt", extra)
    write_prior(DATA / "fr" / "prior.txt", answers, prior)
    print(f"French: {len(answers)} answers, {len(answers) + len(extra)} allowed guesses")

    en = [w.strip() for w in open(DATA / "en" / "answers.txt", encoding="utf-8") if w.strip()]
    write_prior(DATA / "en" / "prior.txt", en, {w: word_frequency(w, "en") for w in en})
    print(f"English prior: {len(en)} words")


if __name__ == "__main__":
    main()

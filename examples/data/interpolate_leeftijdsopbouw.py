"""
Interpoleert de leeftijdsopbouw van Amsterdam (per enkel jaar) op basis van:
 - de leeftijdsopbouw van Nederland per enkel jaar (fijnmazige "vorm"), en
 - de leeftijdsopbouw van Amsterdam per 10-jaarsklasse (percentages, de enige
   Amsterdam-data die we hebben).

Idee: binnen elke 10-jaarsklasse gebruiken we de relatieve verdeling over de
losse leeftijdsjaren zoals die in Nederland voorkomt (bv. hoe de personen van
30-40 jaar landelijk verdeeld zijn over 30, 31, ..., 39 jaar) en passen die
vorm toe op het Amsterdamse totaal-percentage voor diezelfde klasse. Zo blijft
het Amsterdamse totaal per klasse exact behouden, maar krijgen we een
plausibele schatting per enkel leeftijdsjaar.

Aanname: de vorm van de leeftijdsopbouw *binnen* een 10-jaarsklasse ligt in
Amsterdam dicht bij die van Nederland als geheel. Dat is de gebruikelijke
aanname bij dit soort disaggregatie/interpolatie wanneer er geen fijnmazige
data voor de kleinere regio beschikbaar is.
"""

import csv
import re
from pathlib import Path

BASE_PATH  = Path(__file__).parent  

NL_PATH = BASE_PATH / "Leeftijdsopbouw Nederland 2023.csv"
AMS_PATH = BASE_PATH / "Leeftijdsopbouw Amsterdam 2023.csv"
OUT_PATH = BASE_PATH / "populatie_amsterdam_2023.csv"


# Amsterdam-bestand bevat alleen percentages, geen aantallen. Om tot absolute
# waarden te komen is het totaal aantal inwoners (naar geslacht) nodig.
# Bron: CBS / AlleCijfers.nl -> Amsterdam had 918.117 inwoners op 1 januari 2023.
# Een exacte man/vrouw-splitsing voor 2023 was niet direct te vinden; onderstaande
# schatting is gebaseerd op de verhouding van 2022 (7.661 meer vrouwen op
# 903.174 inwoners, CBS/Onderzoek en Statistiek Amsterdam). Vervang deze twee
# waarden gerust door de exacte CBS-cijfers als je die hebt (StatLine, tabel
# 03759NED, gemeente Amsterdam, 1 januari 2023).
AMS_TOTAL_MANNEN = 455_165
AMS_TOTAL_VROUWEN = 462_952


def parse_number(s: str) -> float:
    """'105 000' -> 105000.0 ; '12,6' -> 12.6"""
    s = s.strip().replace("\u00a0", " ").replace("\u202f", " ")
    if "," in s and "." not in s:
        # decimal comma, no thousands separator in this file
        return float(s.replace(" ", "").replace(",", "."))
    return float(s.replace(" ", ""))


def read_nl_single_year(path: Path):
    """Returns dict: age (int) -> (mannen, vrouwen) counts, plus the 105+ bucket."""
    with open(path, encoding="utf-8-sig") as f:
        raw_lines = [ln.rstrip("\n") for ln in f]

    # Fix the CBS export quirk where "105 jaar of ouder" is split across two
    # lines (label on its own line, values on the next line starting with ';').
    fixed = []
    i = 1  # skip header
    header = raw_lines[0]
    while i < len(raw_lines):
        line = raw_lines[i]
        if ";" not in line and line.strip():
            # label-only line -> merge with next line's values
            nxt = raw_lines[i + 1]
            fixed.append(line + nxt)
            i += 2
        else:
            fixed.append(line)
            i += 1

    data = {}
    for line in fixed:
        if not line.strip():
            continue
        label, m, v = line.split(";")
        label = label.strip()
        m, v = parse_number(m), parse_number(v)
        if "of ouder" in label:
            age = int(re.search(r"\d+", label).group())
            data[age] = (m, v, True)  # True = open-ended top bucket
        else:
            age = int(re.search(r"\d+", label).group())
            data[age] = (m, v, False)
    return data


def read_amsterdam_groups(path: Path):
    """Returns list of (low, high_exclusive, ams_m_pct, ams_v_pct, nl_m_pct, nl_v_pct)."""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        for row in reader:
            label, am, av, nm, nv = row
            label = label.strip()
            am, av, nm, nv = (parse_number(x) for x in (am, av, nm, nv))
            if "of ouder" in label:
                low = int(re.search(r"\d+", label).group())
                high = None  # open-ended
            else:
                nums = [int(x) for x in re.findall(r"\d+", label)]
                low, high = nums[0], nums[1]
            rows.append((low, high, am, av, nm, nv))
    return rows


def main():
    nl = read_nl_single_year(NL_PATH)
    groups = read_amsterdam_groups(AMS_PATH)

    results = []  # (age_label, ams_m_pct, ams_v_pct)

    for low, high, am_pct, av_pct, nm_pct, nv_pct in groups:
        if high is None:
            # open-ended top group (90 jaar of ouder): take all NL ages >= low
            ages = sorted(a for a in nl if a >= low)
        else:
            ages = list(range(low, high))

        nl_m_total = sum(nl[a][0] for a in ages)
        nl_v_total = sum(nl[a][1] for a in ages)

        for a in ages:
            m_count, v_count, is_open = nl[a]
            m_shape = m_count / nl_m_total if nl_m_total else 0
            v_shape = v_count / nl_v_total if nl_v_total else 0

            ams_m = am_pct * m_shape
            ams_v = av_pct * v_shape

            if is_open:
                label = f"{a} jaar of ouder"
            else:
                label = f"{a} jaar"
            results.append((a, label, ams_m, ams_v))

    # sort oldest -> youngest, matching the original NL file's order
    results.sort(key=lambda r: -r[0])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --- Lang/"tidy" format: 1 rij per leeftijd x geslacht, kolom n = aantal ---
    pop_rows = []
    for _, label, m, v in results:
        age = int(re.search(r"\d+", label).group())
        m_count = round(m / 100 * AMS_TOTAL_MANNEN)
        v_count = round(v / 100 * AMS_TOTAL_VROUWEN)
        pop_rows.append(("Man", age, m_count))
        pop_rows.append(("Vrouw", age, v_count))

    # sorteer: geslacht, dan leeftijd oplopend
    pop_rows.sort(key=lambda r: (r[0], r[1]))

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["geslacht", "lft", "n"])
        for geslacht, age, n in pop_rows:
            writer.writerow([geslacht, age, n])

    # sanity check: totals per band should match the input Amsterdam percentages
    print("Controle: som per klasse (Amsterdam) na interpolatie vs. origineel")
    idx = 0
    for low, high, am_pct, av_pct, *_ in groups:
        ages = range(low, high) if high is not None else [a for a in nl if a >= low]
        n = len(list(ages)) if high is not None else len([a for a in nl if a >= low])
        chunk = [r for r in results if (r[0] >= low and (high is None or r[0] < high))]
        m_sum = sum(r[2] for r in chunk)
        v_sum = sum(r[3] for r in chunk)
        label = f"{low} jaar of ouder" if high is None else f"{low} tot {high} jaar"
        print(f"  {label:20s}  M: {m_sum:6.2f} (orig {am_pct:6.2f})   V: {v_sum:6.2f} (orig {av_pct:6.2f})")

    print(f"\nTotaal gebruikt: {AMS_TOTAL_MANNEN:,} mannen, {AMS_TOTAL_VROUWEN:,} vrouwen"
          .replace(",", "."))
    print(f"Weggeschreven naar: {OUT_PATH}")


if __name__ == "__main__":
    main()
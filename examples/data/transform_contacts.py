"""
Bouwt een contactmatrix op uit de PienterCorona/POLYMOD participanten- en
contactendata, gegroepeerd naar geslacht en volle (losse) leeftijd.

Filtert eerst op survey-jaar (of -ronde) via PienterCorona_NL_sday.csv, zodat
de matrix een samenhangende periode weerspiegelt in plaats van 2016-2023
door elkaar te middelen.

Output-kolommen: geslacht_src, lft_band_src, geslacht_dst, lft_band_dst, n, fn, N
"""

import pandas as pd
from pathlib import Path

# --- Bestandslocaties -------------------------------------------------
# Pas dit pad aan als je bestanden ergens anders staan. Zet ze bijvoorbeeld
# in /mnt/user-data/uploads/ en upload ze in de chat.
# Dit script staat direct onder examples/, met de brondata in examples/data/.
BASE_PATH = Path(__file__).parent

PARTICIPANTS_FILE = BASE_PATH / "PienterCorona_NL_participant_common.csv"
CONTACTS_FILE = BASE_PATH / "PienterCorona_NL_contact_common.csv"
SDAY_FILE = BASE_PATH / "PienterCorona_NL_sday.csv"
POPULATION_FILE = BASE_PATH / "populatie_amsterdam_2023.csv"
POPULATION_BANDS_FILE = BASE_PATH / "populatie_amsterdam_2023_bands.csv"

# --- Periode-selectie ---------------------------------------------------
# Filtert op kalenderjaar van de survey_date in PienterCorona_NL_sday.csv.
# Let op: dit is ruimer dan "de post-pandemische ronden 9 en 10" uit het
# Eurosurveillance-artikel. Ronde 7 (maart 2022) en ronde 8 (juni 2022)
# vallen ook in 2022, maar het contactgedrag was toen nog niet volledig
# hersteld na het opheffen van de maatregelen op 25 februari 2022 (13.6
# contacten/dag in ronde 7 t.o.v. 15.2 in ronde 9+10 samen). Zet
# FILTER_MODE op "round" voor de striktere ronde 9+10 definitie die het
# artikel zelf gebruikt voor "hersteld" contactgedrag.
FILTER_MODE = "year"          # "year" of "round"
TARGET_YEARS = {2022, 2023}
TARGET_ROUNDS = {9, 10}

# --- Leeftijdsbanden ------------------------------------------------------
# Dezelfde 10 banden als in Backer et al. (Eurosurveillance 2024). Nodig om
# de weekdag/weekend-split (die de effectieve steekproef per cel al
# ongeveer halveert) niet te combineren met leeftijd-op-het-jaar-nauwkeurig,
# wat de meeste cellen tot losse (n=1 of n=0) waarnemingen zou reduceren.
AGE_BIN_EDGES = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 150]
AGE_BIN_LABELS = ['0-4', '5-9', '10-19', '20-29', '30-39',
                  '40-49', '50-59', '60-69', '70-79', '80+']


def bin_age(age_series: pd.Series) -> pd.Series:
    """Bin een leeftijd-kolom in de 10 standaard PiCo/Pienter3-banden."""
    return pd.cut(age_series, bins=AGE_BIN_EDGES, labels=AGE_BIN_LABELS,
                  right=False)


def standardize_gender(gender):
    """Zet M/F om naar Man/Vrouw."""
    if gender == "M":
        return "Man"
    elif gender == "F":
        return "Vrouw"
    return gender


def load_survey_days(path: Path) -> pd.DataFrame:
    """Laadt de survey-dag/ronde-tabel als (part_id -> round, year, dayofweek) lookup.

    Elke rij is één vragenlijst-afname (part_id is ronde-specifiek: dezelfde
    persoon die aan meerdere ronden meedeed heeft per ronde een eigen
    part_id), dus dit koppelt 1-op-1 aan de contacten- en participantenfiles
    zonder deduplicatie nodig te hebben.
    """
    sday = pd.read_csv(path)
    missing = [c for c in ("part_id", "round", "year", "dayofweek") if c not in sday.columns]
    if missing:
        raise SystemExit(f"[sday] Ontbrekende kolommen: {missing}\nGevonden: {list(sday.columns)}")
    return sday[["part_id", "round", "year", "dayofweek"]]


def load_and_prepare_data(participants_path: Path, contacts_path: Path,
                          sday_path: Path) -> pd.DataFrame:
    df_participants = pd.read_csv(participants_path)
    df_contacts = pd.read_csv(contacts_path)
    df_sday = load_survey_days(sday_path)

    print(df_contacts)

    # --- Filter op survey-periode, vóór de huishouden-split ---
    n_before = len(df_contacts)
    df_contacts = df_contacts.merge(df_sday, on="part_id", how="left")

    unmatched = df_contacts["round"].isna().sum()
    if unmatched:
        print(f"Let op: {unmatched} contactrijen zonder match in sday (onbekende ronde), worden verwijderd.")

    if FILTER_MODE == "year":
        df_contacts = df_contacts[df_contacts["year"].isin(TARGET_YEARS)]
        period_desc = f"jaar in {sorted(TARGET_YEARS)}"
    elif FILTER_MODE == "round":
        df_contacts = df_contacts[df_contacts["round"].isin(TARGET_ROUNDS)]
        period_desc = f"ronde in {sorted(TARGET_ROUNDS)}"
    else:
        raise SystemExit(f"Onbekende FILTER_MODE: {FILTER_MODE!r} (verwacht 'year' of 'round')")

    n_after = len(df_contacts)
    print(f"Periodefilter ({period_desc}): {n_before} -> {n_after} contactrijen")
    if n_after == 0:
        raise SystemExit(
            "Periodefilter heeft alle rijen verwijderd. Controleer FILTER_MODE, "
            "TARGET_YEARS/TARGET_ROUNDS en of sday.csv bij de juiste contacten hoort."
        )

    print(df_contacts)
    print("Participanten:", df_participants.shape)
    print("Contacten (huishouden + community):", df_contacts.shape)

    # Contacten koppelen aan participant-gegevens (left join vanuit contacten)
    df_merged = df_contacts.merge(df_participants, on="part_id", how="left")

    missing = df_merged[df_merged["part_age"].isna()]["part_id"].unique()
    if len(missing):
        print(f"Let op: {len(missing)} participant_id's zonder participant-gegevens, deze worden verwijderd.")
    df_merged = df_merged.dropna(subset=["part_age", "part_gender"])

    # --- Bron (participant) ---
    df_merged["geslacht_src"] = df_merged["part_gender"].apply(standardize_gender)
    df_merged["lft_band_src"] = bin_age(df_merged["part_age"])

    # --- Bestemming (contact) ---
    # Exacte leeftijd als beschikbaar, anders het midden van de geschatte range
    df_merged["cnt_age"] = df_merged["cnt_age_exact"]
    est_mask = df_merged["cnt_age"].isna()
    df_merged.loc[est_mask, "cnt_age"] = (
        df_merged.loc[est_mask, "cnt_age_est_min"] + df_merged.loc[est_mask, "cnt_age_est_max"]
    ) / 2

    df_merged["geslacht_dst"] = df_merged["cnt_gender"].apply(standardize_gender)
    df_merged["lft_band_dst"] = bin_age(df_merged["cnt_age"])

    df_merged = df_merged.dropna(subset=["lft_band_src", "lft_band_dst",
                                         "geslacht_src", "geslacht_dst"])

    print(f"Contacten met volledige leeftijd/geslacht-gegevens: {len(df_merged)}")

    # --- Laag-indeling: household is elke dag actief, community wisselt
    #     tussen een doordeweekse en een weekend-toestand. Zie de discussie
    #     in de PR/chat: dit zijn geen drie lagen die je optelt, maar één
    #     altijd-actieve laag (household) plus twee elkaar uitsluitende
    #     community-toestanden. ---
    is_weekend = df_merged["dayofweek"].isin([6, 7])
    is_household = df_merged["hh_member"] == True

    unknown_daytype = df_merged["dayofweek"].isna() & ~is_household
    if unknown_daytype.any():
        print(f"Let op: {unknown_daytype.sum()} community-contacten zonder dayofweek, worden verwijderd.")

    df_merged["layer"] = "weekday"
    df_merged.loc[is_weekend, "layer"] = "weekend"
    df_merged.loc[is_household, "layer"] = "household"
    df_merged.loc[unknown_daytype, "layer"] = None
    df_merged = df_merged.dropna(subset=["layer"])

    return df_merged


def load_population(path: Path) -> pd.DataFrame:
    """Laadt de Amsterdam-populatietabel en bint naar dezelfde 10 leeftijdsbanden.

    Schrijft ook de gebinde tabel weg naar POPULATION_BANDS_FILE -- dit is
    de tabel die als `pops_path` bij asnu.generate()/create_communities()
    hoort, met dezelfde karakteristiek-namen (geslacht, lft_band) als de
    src/dst-kolommen in de drie contactmatrices.
    """
    pop = pd.read_csv(path)
    missing = [c for c in ("geslacht", "lft", "n") if c not in pop.columns]
    if missing:
        raise SystemExit(f"[populatie] Ontbrekende kolommen: {missing}\nGevonden: {list(pop.columns)}")

    unbinnable = pop[bin_age(pop["lft"]).isna()]
    if len(unbinnable):
        print(f"Let op: {len(unbinnable)} populatierijen buiten de leeftijdsbanden "
              f"(lft < 0 of >= {AGE_BIN_EDGES[-1]}), worden verwijderd.")

    pop["lft_band"] = bin_age(pop["lft"])
    pop_bands = pop.groupby(["geslacht", "lft_band"], observed=True)["n"].sum().reset_index()

    original_total = pop["n"].sum()
    binned_total = pop_bands["n"].sum()
    print(f"Populatie: {original_total} (ongebind) -> {binned_total} (na binnen), "
          f"{len(pop_bands)} (geslacht, band)-cellen")
    if binned_total != original_total:
        print(f"Let op: {original_total - binned_total} personen verdwenen bij het binnen "
              "(zie de 'buiten de leeftijdsbanden'-melding hierboven).")

    POPULATION_BANDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pop_bands.to_csv(POPULATION_BANDS_FILE, index=False)
    print(f"Gebinde populatie weggeschreven naar: {POPULATION_BANDS_FILE}")

    return pop_bands


def create_contact_matrix(df_merged: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    grouping_cols = ["geslacht_src", "lft_band_src", "geslacht_dst", "lft_band_dst"]

    contact_matrix = df_merged.groupby(grouping_cols).size().reset_index(name="n")
    print(contact_matrix.head(30))

    # fn = aandeel van het totaal aantal contacten (ruwe steekproef-fractie)
    total_contacts = contact_matrix["n"].sum()
    contact_matrix["fn"] = contact_matrix["n"] / total_contacts

    # N = totaal aantal contacten per bron-groep (geslacht_src, lft_band_src)
    source_totals = (
        df_merged.groupby(["geslacht_src", "lft_band_src"]).size().reset_index(name="N")
    )
    contact_matrix = contact_matrix.merge(
        source_totals, on=["geslacht_src", "lft_band_src"], how="left"
    )

    # --- Aantal unieke participanten per bron-groep (nodig voor een eerlijk
    #     gemiddelde: één participant met 10 contacten mag niet even zwaar
    #     wegen als 10 participanten met elk 1 contact) ---
    participants_per_group = (
        df_merged.groupby(["geslacht_src", "lft_band_src"])["part_id"]
        .nunique()
        .reset_index(name="participants_src")
    )

    print(participants_per_group)

    contact_matrix = contact_matrix.merge(
        participants_per_group, on=["geslacht_src", "lft_band_src"], how="left"
    )

    # Gemiddeld aantal gerapporteerde contacten per participant in de bron-groep
    contact_matrix["contacts_per_participant"] = (
        contact_matrix["n"] / contact_matrix["participants_src"]
    )

    # --- Koppel de Amsterdamse populatie-aantallen ---
    pop_src = pop.rename(columns={"geslacht": "geslacht_src", "lft_band": "lft_band_src", "n": "pop_src"})
    pop_dst = pop.rename(columns={"geslacht": "geslacht_dst", "lft_band": "lft_band_dst", "n": "pop_dst"})
    contact_matrix = contact_matrix.merge(pop_src, on=["geslacht_src", "lft_band_src"], how="left")
    contact_matrix = contact_matrix.merge(pop_dst, on=["geslacht_dst", "lft_band_dst"], how="left")

    missing_pop = contact_matrix[contact_matrix["pop_src"].isna() | contact_matrix["pop_dst"].isna()]
    if len(missing_pop):
        print(f"Let op: {len(missing_pop)} rijen zonder match in de populatietabel (leeftijd buiten bereik?).")

    # --- Genormaliseerd: contactrate per capita ---
    # = gemiddeld aantal contacten per bron-participant, gedeeld door de
    #   grootte van de bestemmingsgroep. Dit is de klassieke "beta"-achtige
    #   contactrate die je in een compartimentenmodel (bv. SEIR) gebruikt:
    #   kans dat 1 persoon uit groep i op een dag contact heeft met
    #   specifiek 1 persoon uit groep j.
    contact_matrix["rate_percapita"] = (
        contact_matrix["contacts_per_participant"] / contact_matrix["pop_dst"]
    )

    # --- Vermenigvuldigd: geschat totaal aantal contacten als je het
    #     steekproef-gemiddelde per participant projecteert op de volledige
    #     Amsterdamse populatie van de bron-groep ---
    contact_matrix["n_scaled_population"] = (
        contact_matrix["contacts_per_participant"] * contact_matrix["pop_src"]
    )

    contact_matrix = contact_matrix.sort_values(
        ["geslacht_src", "lft_band_src", "geslacht_dst", "lft_band_dst"]
    ).reset_index(drop=True)

    print(f"\nContactmatrix: {len(contact_matrix)} unieke src/dst-combinaties, {total_contacts} contacten totaal")
    return contact_matrix


def apply_reciprocity_correction(contact_matrix: pd.DataFrame) -> pd.DataFrame:
    """Symmetriseert de matrix zodat totaal-contactgebeurtenissen kloppen:

        T_ij = T_ji,  met  T_ij = contacts_per_participant(i->j) * pop(i)

    Dit is dezelfde aanname als Backer et al. 2024 ("assuming all contacts
    are reciprocal, we corrected the contact matrix ... using the age
    distribution of the Dutch population"): elk fysiek contact tussen een
    persoon uit groep i en een persoon uit groep j is precies één
    gebeurtenis, dus het totaal aantal i->j-gebeurtenissen in de volledige
    populatie moet gelijk zijn aan het totaal aantal j->i-gebeurtenissen.

    Werkt op n_scaled_population (de populatie-geprojecteerde schatting),
    niet op de ruwe steekproef-n -- die laatste is alleen een steekproef-
    telling en heeft geen enkele reden om symmetrisch te zijn.

    De output-kolom "n" is de gecorrigeerde, populatie-geschaalde schatting
    en is wat ASNU als link-budget gebruikt (link_column='n', de default).
    De ruwe steekproeftelling blijft bewaard als "n_sample" ter referentie.
    """
    key_cols = ['geslacht_src', 'lft_band_src', 'geslacht_dst', 'lft_band_dst']
    T_lookup = contact_matrix.set_index(key_cols)['n_scaled_population']
    pop_src_lookup = contact_matrix.set_index(['geslacht_src', 'lft_band_src'])['pop_src']
    pop_src_lookup = pop_src_lookup[~pop_src_lookup.index.duplicated()]

    # Alle groep-paren die in minstens één richting voorkomen (i->j of j->i).
    forward_pairs = set(zip(contact_matrix['geslacht_src'], contact_matrix['lft_band_src'],
                            contact_matrix['geslacht_dst'], contact_matrix['lft_band_dst']))
    all_pairs = set()
    for gs, bs, gd, bd in forward_pairs:
        all_pairs.add((gs, bs, gd, bd))
        all_pairs.add((gd, bd, gs, bs))  # ook de omgekeerde richting toevoegen

    rows = []
    seen_unordered = set()
    for gs, bs, gd, bd in all_pairs:
        unordered_key = frozenset([(gs, bs), (gd, bd)]) if (gs, bs) != (gd, bd) else (gs, bs)
        if (frozenset([(gs, bs), (gd, bd)]), True) in seen_unordered:
            continue

        T_fwd = float(T_lookup.get((gs, bs, gd, bd), 0.0))
        T_rev = float(T_lookup.get((gd, bd, gs, bs), 0.0))
        T_sym = (T_fwd + T_rev) / 2

        seen_unordered.add((frozenset([(gs, bs), (gd, bd)]), True))
        if T_sym <= 0:
            continue

        pop_src = float(pop_src_lookup.get((gs, bs), float('nan')))
        pop_dst = float(pop_src_lookup.get((gd, bd), float('nan')))

        rows.append({
            'geslacht_src': gs, 'lft_band_src': bs,
            'geslacht_dst': gd, 'lft_band_dst': bd,
            'n': int(round(T_sym)),
            'T_forward_raw': T_fwd, 'T_reverse_raw': T_rev,
            'pop_src': pop_src, 'pop_dst': pop_dst,
        })
        if (gs, bs) != (gd, bd):
            rows.append({
                'geslacht_src': gd, 'lft_band_src': bd,
                'geslacht_dst': gs, 'lft_band_dst': bs,
                'n': int(round(T_sym)),
                'T_forward_raw': T_rev, 'T_reverse_raw': T_fwd,
                'pop_src': pop_dst, 'pop_dst': pop_src,
            })

    corrected = pd.DataFrame(rows)
    corrected = corrected[corrected['n'] > 0].reset_index(drop=True)

    # Ruwe steekproeftelling erbij zetten als diagnostiek (0 waar die richting
    # niet in de oorspronkelijke steekproef voorkwam).
    sample_n = contact_matrix.set_index(key_cols)['n']
    corrected['n_sample'] = corrected.set_index(key_cols).index.map(
        lambda k: int(sample_n.get(k, 0))) if len(corrected) else []

    corrected = corrected.sort_values(
        ['geslacht_src', 'lft_band_src', 'geslacht_dst', 'lft_band_dst']
    ).reset_index(drop=True)
    return corrected


def print_summary(contact_matrix: pd.DataFrame, label: str):
    n_cells = len(contact_matrix)
    n_singleton = (contact_matrix["n"] == 1).sum()
    print("\n" + "=" * 60)
    print(f"SAMENVATTING: {label}")
    print("=" * 60)
    print(f"Cellen: {n_cells}  |  waarvan n=1 (singleton): "
          f"{n_singleton} ({n_singleton / n_cells:.0%})" if n_cells else "Geen cellen.")
    if n_cells:
        print("\nTop 10 meest voorkomende contactpatronen (ruwe steekproef):")
        top = contact_matrix.nlargest(10, "n")[
            ["geslacht_src", "lft_band_src", "geslacht_dst", "lft_band_dst", "n",
             "pop_src", "pop_dst", "rate_percapita", "n_scaled_population"]
        ]
        print(top.to_string(index=False))


LAYER_OUTPUT_FILES = {
    "household": BASE_PATH / "household_matrix.csv",
    "weekday": BASE_PATH / "weekday_community_matrix.csv",
    "weekend": BASE_PATH / "weekend_community_matrix.csv",
}


if __name__ == "__main__":
    print("Contactmatrix genereren (household / weekday / weekend)")
    print("=" * 60)

    if not PARTICIPANTS_FILE.exists() or not CONTACTS_FILE.exists():
        raise SystemExit(
            "Kan de invoerbestanden niet vinden. Upload:\n"
            f"  {PARTICIPANTS_FILE.name}\n"
            f"  {CONTACTS_FILE.name}\n"
            f"naar {BASE_PATH}, of pas PARTICIPANTS_FILE / CONTACTS_FILE hierboven aan."
        )
    if not SDAY_FILE.exists():
        raise SystemExit(
            f"Kan {SDAY_FILE.name} niet vinden op {SDAY_FILE}.\n"
            "Nodig voor de periodefilter (survey-jaar/-ronde) en de weekdag/weekend-split."
        )
    if not POPULATION_FILE.exists():
        raise SystemExit(
            f"Kan de populatietabel niet vinden op {POPULATION_FILE}.\n"
            "Genereer eerst populatie_amsterdam_2023.csv (geslacht,lft,n), of pas POPULATION_FILE aan."
        )

    df_merged = load_and_prepare_data(PARTICIPANTS_FILE, CONTACTS_FILE, SDAY_FILE)
    pop = load_population(POPULATION_FILE)

    print("\nRij-verdeling over de drie lagen:")
    print(df_merged["layer"].value_counts().to_string())
    print("\nUnieke participanten per laag (kleiner dan de rijentelling => "
          "meerdere contacten per persoon, dat is normaal):")
    print(df_merged.groupby("layer")["part_id"].nunique().to_string())

    for layer, out_path in LAYER_OUTPUT_FILES.items():
        df_layer = df_merged[df_merged["layer"] == layer]
        if df_layer.empty:
            print(f"\nLaag '{layer}': geen rijen, wordt overgeslagen.")
            continue
        contact_matrix = create_contact_matrix(df_layer, pop)
        print_summary(contact_matrix, layer)

        corrected = apply_reciprocity_correction(contact_matrix)
        raw_total = contact_matrix['n_scaled_population'].sum()
        corrected_total = corrected['n'].sum() if len(corrected) else 0
        print(f"\nReciprocity-correctie ({layer}): {len(contact_matrix)} -> {len(corrected)} paren, "
              f"totaal populatie-geprojecteerd {raw_total:,.0f} -> {corrected_total:,} "
              f"gecorrigeerde contactgebeurtenissen")

        # Let op: alleen deze 5 kolommen naar het ASNU-bestand -- generate()
        # herkent ELKE kolom die op "_src"/"_dst" eindigt als karakteristiek
        # (dat is hoe het pops_path en links_path aan elkaar koppelt), dus
        # bijv. "pop_src" zou daar ook in meegenomen worden en een niet-
        # bestaande "pop"-karakteristiek doen zoeken. Diagnostiek-kolommen
        # (pop_src/pop_dst/T_forward_raw/T_reverse_raw/n_sample) gaan naar
        # een apart bestand.
        asnu_cols = ['geslacht_src', 'lft_band_src', 'geslacht_dst', 'lft_band_dst', 'n']
        out_path.parent.mkdir(parents=True, exist_ok=True)
        corrected[asnu_cols].to_csv(out_path, index=False)
        print(f"Weggeschreven naar: {out_path}")

        diag_path = out_path.with_name(out_path.stem + '_diagnostics.csv')
        corrected.to_csv(diag_path, index=False)
        print(f"Diagnostiek weggeschreven naar: {diag_path}")
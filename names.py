"""Team-name matching between football-data.co.uk and ESPN."""
import difflib, re, unicodedata

ALIAS = {"qpr": "queens park rangers", "man city": "manchester city", "man united": "manchester united",
         "nott'm forest": "nottingham forest", "sheffield weds": "sheffield wednesday", "wolves": "wolverhampton",
         "ath madrid": "atletico madrid", "ath bilbao": "athletic club", "sp lisbon": "sporting cp",
         "paris sg": "paris saint germain", "m'gladbach": "monchengladbach", "ein frankfurt": "eintracht frankfurt",
         "for sittard": "fortuna sittard", "inverness c": "inverness caledonian", "queen of sth": "queen of the south"}

ESPN_DIV = {"bel.1": "B1", "ger.1": "D1", "ger.2": "D2", "eng.1": "E0", "eng.2": "E1", "eng.3": "E2",
            "eng.4": "E3", "fra.1": "F1", "fra.2": "F2", "gre.1": "G1", "ita.1": "I1", "ita.2": "I2",
            "ned.1": "N1", "por.1": "P1", "sco.1": "SC0", "sco.2": "SC1", "sco.3": "SC2", "sco.4": "SC3",
            "esp.1": "SP1", "esp.2": "SP2", "tur.1": "T1"}


def norm(s):
    s = ALIAS.get(s.lower(), s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|sk|fk|club|de|the|calcio|sv|vfb|vfl|tsg|1\.)\b", " ", s)
    return re.sub(r"[^a-z ]", " ", s).split()


def sim(a, b):
    a, b = " ".join(norm(a)), " ".join(norm(b))
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if a and b and (a.split()[0] == b.split()[0] or a in b or b in a):
        r = max(r, 0.85)
    return r

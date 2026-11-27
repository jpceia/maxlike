"""
Tidy football match table from the four local sources, and a cross-check of
the soccerbot scores against football-data.

The data are read from the folder named by the environment variable
SPORTS_DATA (default: the shared copy of the sports-data repository on the
research workstation). They are never copied into this repository.

One row per match, the same columns for every source:

    source, league, season, date, home, away,
    hg, ag              full-time goals
    hg_ht, ag_ht        half-time goals (NaN when the source has none)
    minutes_ok          soccerbot only: goal minutes consistent with the score

and, for soccerbot, a long table of goals

    match, side (1 home, 0 away), minute, stoppage

with stoppage = 0 for an exact minute, 1 for the lumped minute 45
(first-half stoppage, or the 45th minute itself) and 2 for the lumped
minute 90 and later (second-half stoppage).  The lumped minutes are never
treated as exact times (see score_models.py).

    python docs/studies/football/data.py     # data checks
"""
import difflib
import os
import re
import unicodedata
import numpy as np
import pandas as pd

DEFAULT_ROOT = "E:/polymarket/data/shared/sports_data/football"
MAX_MINUTE = 130          # a goal after this minute makes the game invalid

COLUMNS = ["source", "league", "season", "date", "home", "away",
           "hg", "ag", "hg_ht", "ag_ht"]


def root():
    return os.environ.get("SPORTS_DATA", DEFAULT_ROOT)


# ---------------------------------------------------------------- helpers

def season_start(code):
    """
    Start year of a season code: '0910' -> 2009, '2012' -> 2012 (a single
    four-digit year, football-data and oddsportal), '1995' -> 1995.
    soccerbot uses 'yyyy' for the pairs of two-digit years ('0910').
    """
    code = str(code)
    if len(code) == 4 and int(code[2:]) == (int(code[:2]) + 1) % 100:
        return 2000 + int(code[:2]) if int(code[:2]) < 50 else 1900 + int(code[:2])
    return int(code)


def parse_dates(s):
    """dd/mm/yyyy, dd/mm/yy, yyyy-mm-dd (with or without a time)"""
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s.str.slice(0, 10), format="%Y-%m-%d",
                         errors="coerce")
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        miss = out.isna()
        if not miss.any():
            break
        out[miss] = pd.to_datetime(s[miss].str.slice(0, 10), format=fmt,
                                   errors="coerce")
    return out


def normalise_name(name):
    """lower case, no accents, no punctuation, no club-form tokens"""
    s = unicodedata.normalize("NFKD", str(name)).encode(
        "ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace(".", ""))
    drop = {"fc", "cf", "afc", "sc", "ac", "as", "fk", "sk", "cd", "ud",
            "club", "de", "the", "ca", "sv", "vv", "bk", "if", "ik"}
    return " ".join(t for t in s.split() if t not in drop)


def _frame(source, league, season, date, home, away, hg, ag, hg_ht=np.nan,
           ag_ht=np.nan):
    n = len(home)
    return pd.DataFrame({
        "source": source, "league": league, "season": season,
        "date": date.values if hasattr(date, "values") else date,
        "home": np.asarray(home, dtype=object),
        "away": np.asarray(away, dtype=object),
        "hg": np.asarray(hg, dtype=float), "ag": np.asarray(ag, dtype=float),
        "hg_ht": np.asarray(hg_ht, dtype=float) if np.ndim(hg_ht) else
        np.full(n, hg_ht, dtype=float),
        "ag_ht": np.asarray(ag_ht, dtype=float) if np.ndim(ag_ht) else
        np.full(n, ag_ht, dtype=float)})


def _files(folder):
    for f in sorted(os.listdir(folder)):
        if f.endswith(".csv"):
            league, code = f[:-4].rsplit("_", 1)
            yield os.path.join(folder, f), league, code


# -------------------------------------------------------------- soccerbot

def parse_minutes(s):
    """'21,26,37,84' -> [21, 26, 37, 84]; NaN -> []"""
    if not isinstance(s, str) or not s.strip():
        return []
    return [int(float(t)) for t in s.split(",") if t.strip() != ""]


def stoppage_flag(minute):
    """0 exact minute, 1 lumped 45, 2 lumped 90 (and later)"""
    return np.where(minute == 45, 1, np.where(minute >= 90, 2, 0))


def load_soccerbot(base=None):
    """
    Returns (matches, goals). Matches with a goal minute outside 1..130 are
    dropped (listed in matches.attrs['dropped']); matches whose number of
    minutes differs from the score are kept with minutes_ok = False.
    """
    folder = os.path.join(base or root(), "soccerbot")
    rows, goal_rows, dropped = [], [], []
    for path, league, code in _files(folder):
        d = pd.read_csv(path, encoding="latin-1")
        d["date"] = parse_dates(d["date"])
        for r in d.itertuples(index=False):
            h = parse_minutes(r.goals1)
            a = parse_minutes(r.goals2)
            if any(m < 0 or m > MAX_MINUTE for m in h + a):
                dropped.append((league, code, r.team1, r.team2, max(h + a)))
                continue
            h = [max(m, 1) for m in h]
            a = [max(m, 1) for m in a]
            ok = len(h) == r.goals1tot and len(a) == r.goals2tot
            rows.append((league, season_start(code), r.date, r.team1,
                         r.team2, r.goals1tot, r.goals2tot, ok))
            m_id = len(rows) - 1
            goal_rows += [(m_id, 1, m) for m in h] + \
                [(m_id, 0, m) for m in a]
    m = pd.DataFrame(rows, columns=["league", "season", "date", "home",
                                    "away", "hg", "ag", "minutes_ok"])
    m.insert(0, "source", "soccerbot")
    g = pd.DataFrame(goal_rows, columns=["match", "side", "minute"])
    g["stoppage"] = stoppage_flag(g["minute"].values)
    # half-time goals from the minutes (45 and the lumped 45 are first half)
    first = g[g["minute"] <= 45].groupby(["match", "side"]).size()
    for col, side in (("hg_ht", 1), ("ag_ht", 0)):
        m[col] = first.xs(side, level="side").reindex(m.index).fillna(0.)
        m.loc[~m["minutes_ok"], col] = np.nan
    m = m[COLUMNS[:8] + ["hg_ht", "ag_ht", "minutes_ok"]]
    m.attrs["dropped"] = dropped
    return m, g


# ------------------------------------------------------------ football-data

FD_RENAME = {"HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg",
             "FTAG": "ag", "HTHG": "hg_ht", "HTAG": "ag_ht", "Home": "home",
             "Away": "away", "HG": "hg", "AG": "ag", "HT": "home",
             "AT": "away", "Date": "date"}


def load_football_data(base=None):
    """Returns (matches, unreadable files with the reason)."""
    folder = os.path.join(base or root(), "football-data")
    parts, bad = [], []
    for path, league, code in _files(folder):
        try:
            d = pd.read_csv(path, encoding="latin-1",
                            usecols=lambda c: c in FD_RENAME)
        except Exception as e:                      # noqa: BLE001
            bad.append((os.path.basename(path), str(e)[:80]))
            continue
        d = d.rename(columns=FD_RENAME)
        d = d.loc[:, ~d.columns.duplicated()]
        if not {"home", "away", "hg", "ag", "date"} <= set(d.columns):
            bad.append((os.path.basename(path), "missing columns"))
            continue
        if "hg_ht" not in d:
            d["hg_ht"] = np.nan
            d["ag_ht"] = np.nan
        d["date"] = parse_dates(d["date"])
        for c in ("hg", "ag", "hg_ht", "ag_ht"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["date", "home", "away", "hg", "ag"])
        d.insert(0, "source", "football-data")
        d.insert(1, "league", league)
        d.insert(2, "season", int(code))
        parts.append(d[COLUMNS])
    return pd.concat(parts, ignore_index=True), bad


# --------------------------------------------------- oddsportal, bookiebacker

def load_oddsportal(base=None):
    """goals1h / goals2h are first-half goals of team1 / team2"""
    folder = os.path.join(base or root(), "oddsportal")
    parts = []
    for path, league, code in _files(folder):
        d = pd.read_csv(path, encoding="latin-1", usecols=lambda c: c in {
            "Date", "team1", "team2", "goals1h", "goals2h", "goals1",
            "goals2", "comment"})
        if "comment" in d:             # pen., ET, award., canc., postp., abn.
            d = d[d["comment"].isna()]
        if "goals1" not in d:          # one cup file has no scores at all
            continue
        if "goals1h" not in d:
            d["goals1h"] = d["goals2h"] = np.nan
        d = d.dropna(subset=["goals1", "goals2"])
        parts.append(_frame("oddsportal", league, int(code),
                            parse_dates(d["Date"]), d["team1"], d["team2"],
                            d["goals1"], d["goals2"], d["goals1h"].values,
                            d["goals2h"].values))
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["date"])


def load_bookiebacker(base=None):
    """HTHG / ATHG are the half-time goals of the home / away team"""
    folder = os.path.join(base or root(), "bookiebacker")
    parts = []
    for path, league, code in _files(folder):
        d = pd.read_csv(path, encoding="latin-1", usecols=lambda c: c in {
            "HomeTeam", "AwayTeam", "Date", "FTHG", "FTAG", "HTHG", "ATHG"})
        if "HTHG" not in d:
            d["HTHG"] = d["ATHG"] = np.nan
        d = d.dropna(subset=["FTHG", "FTAG"])
        parts.append(_frame("bookiebacker", league, int(code),
                            parse_dates(d["Date"]), d["HomeTeam"],
                            d["AwayTeam"], d["FTHG"], d["FTAG"],
                            d["HTHG"].values, d["ATHG"].values))
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["date"])


# ------------------------------------------------------------- cross-check

def team_map(names_a, names_b, cutoff=0.6):
    """
    Map each name of names_a to a name of names_b: equal after
    normalisation, else the closest by difflib (ratio >= cutoff).
    """
    norm_b = {}
    for n in names_b:
        norm_b.setdefault(normalise_name(n), n)
    out = {}
    for n in names_a:
        k = normalise_name(n)
        if k in norm_b:
            out[n] = norm_b[k]
            continue
        close = difflib.get_close_matches(k, list(norm_b), 1, cutoff)
        if close:
            out[n] = norm_b[close[0]]
    return out


def crosscheck(sb, fd, tolerance_days=1):
    """
    Compare soccerbot full-time scores with football-data for the same
    league, season and date (+- tolerance_days) and mapped team names.
    Returns (summary, details); details has one row per league-season.
    """
    keys = ["league", "season"]
    common = sb[keys].drop_duplicates().merge(fd[keys].drop_duplicates())
    res = []
    for lg, se in common.itertuples(index=False):
        a = sb[(sb.league == lg) & (sb.season == se)]
        b = fd[(fd.league == lg) & (fd.season == se)]
        mp = team_map(set(a.home) | set(a.away), set(b.home) | set(b.away))
        left = pd.DataFrame({"id": a.index, "date": a.date,
                             "home": a.home.map(mp), "away": a.away.map(mp),
                             "hg": a.hg, "ag": a.ag}).dropna(
            subset=["home", "away"])
        right = b[["date", "home", "away", "hg", "ag"]].rename(
            columns={"hg": "hg_fd", "ag": "ag_fd"})
        found = []
        for off in range(-tolerance_days, tolerance_days + 1):
            t = left.assign(date=left.date + pd.Timedelta(days=off))
            found.append(t.merge(right, on=["date", "home", "away"]))
        found = pd.concat(found).drop_duplicates("id")
        res.append(dict(
            league=lg, season=se, soccerbot=len(a), football_data=len(b),
            teams=len(set(a.home) | set(a.away)), teams_mapped=len(mp),
            matched=len(found),
            disagree=int(((found.hg != found.hg_fd) |
                          (found.ag != found.ag_fd)).sum())))
    details = pd.DataFrame(res)
    total = details[["soccerbot", "matched", "disagree"]].sum()
    summary = dict(
        league_seasons_in_both=len(details),
        soccerbot_matches=int(total.soccerbot),
        matched=int(total.matched),
        match_rate=float(total.matched / total.soccerbot),
        disagree=int(total.disagree),
        disagree_rate=float(total.disagree / max(total.matched, 1)))
    return summary, details


def load_all(base=None):
    """Returns a dict with the tidy tables and the list of problems."""
    sb, goals = load_soccerbot(base)
    fd, bad = load_football_data(base)
    return dict(soccerbot=sb, goals=goals, football_data=fd,
                oddsportal=load_oddsportal(base),
                bookiebacker=load_bookiebacker(base), unreadable=bad)


def main():
    t = load_all()
    sb, g = t["soccerbot"], t["goals"]
    print("soccerbot: %d games, %d leagues, %d dropped (absurd minutes)" % (
        len(sb), sb.league.nunique(), len(sb.attrs["dropped"])))
    print("  minutes inconsistent with the score: %d (%.2f%%)" % (
        (~sb.minutes_ok).sum(), 100 * (~sb.minutes_ok).mean()))
    print("  goals: %d, lumped 45: %.1f%%, lumped 90+: %.1f%%" % (
        len(g), 100 * (g.stoppage == 1).mean(), 100 * (g.stoppage == 2).mean()))
    for k in ("football_data", "oddsportal", "bookiebacker"):
        x = t[k]
        print("%s: %d games, %d leagues, HT in %.0f%%" % (
            k, len(x), x.league.nunique(), 100 * x.hg_ht.notna().mean()))
    print("unreadable football-data files:", t["unreadable"])
    summary, details = crosscheck(sb, t["football_data"])
    print("soccerbot vs football-data:", summary)
    return t, summary, details


if __name__ == "__main__":
    main()

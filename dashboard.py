# -*- coding: utf-8 -*-
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Set

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import streamlit as st


# -----------------------------
# Config
# -----------------------------
APP_TITLE = "Anni's Cijfer Service"
BACKGROUND_IMAGE = "falling_euros.png"  # zet dit bestand in dezelfde map als dashboard.py

# Zoeterwoude branches die rood moeten blijven (indien aanwezig in selectie)
ZWT_NAMES: Set[str] = {
    "pronto zoeterwoude",
    "in house zoeterwoude",
    "inhouse zoeterwoude",
    "profijt zoeterwoude",
    "ih leski living",
    "leski",
}

RED = "#D0021B"
GREY = "#B1B1B1"
BLUE = "#1F77B4"  # 2025 kleur (was grijs)

# Export bestandsnamen + kolommen uit de mailtabel
METRICS = {
    "COW": ("Omzet Incl", "Cumulatieve omzet"),
    "OPB": ("Omzet per bezoeker", "Omzet per bezoeker"),
    "OW": ("Gem. orderwaarde", "Gemiddelde orderwaarde"),
    "OC": ("Orderconversie", "Orderconversie"),
}

# Doelmap voor "maak yodeck" (plaats de 4 grafieken)
DEFAULT_YODECK_TARGET_DIR = Path(r"C:\Users\Marco\OneDrive\Bijlagen")
YODECK_TARGET_DIR = DEFAULT_YODECK_TARGET_DIR if DEFAULT_YODECK_TARGET_DIR.exists() else Path("yodeck_output")

# Stoplicht drempels op basis van cumulatieve omzet t.o.v. vorig jaar (in procent verschil)
# Groen: >= +5% / Oranje: tussen -5% en +5% / Rood: < -5%
STOPLIGHT_GREEN_PCT = 5.0
STOPLIGHT_ORANGE_PCT = -5.0


# -----------------------------
# Text + parsing helpers (BI mail)
# -----------------------------
def _clean_text(s: str) -> str:
    s = s.replace("â‚¬", "€")
    s = s.replace("\u00a0", " ")
    return s


def _parse_number(val: str) -> Optional[float]:
    if val is None:
        return None
    v = str(val).strip()
    if v == "":
        return None

    v = v.replace("€", "").replace("%", "").strip()

    if "." in v and "," in v:
        v = v.replace(".", "").replace(",", ".")
    else:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", v):
            v = v.replace(",", "")
        else:
            v = v.replace(",", ".")

    v = v.replace(" ", "")

    try:
        return float(v)
    except ValueError:
        return None


def parse_week_blocks(email_text: str) -> Dict[str, pd.DataFrame]:
    text = _clean_text(email_text)

    week_header_re = re.compile(r"(?im)^\s*(?:week\s*:?\s*)?(20\d{4})(?:\b.*)?\s*$")
    week_headers = list(week_header_re.finditer(text))
    blocks: Dict[str, str] = {}

    if week_headers:
        for i, m in enumerate(week_headers):
            week = m.group(1)
            start = m.end()
            end = week_headers[i + 1].start() if i + 1 < len(week_headers) else len(text)
            blocks[week] = text[start:end]
    else:
        m_any = re.search(r"\b(20\d{4})\b", text)
        week = m_any.group(1) if m_any else "000000"
        blocks[week] = text

    row_re = re.compile(
        r"""(?mx) ^
        \s*(\d{2})\s+                 # filiaalnr
        (.+?)\s+                      # filiaal
        ([\d\.,\s]+)\s+               # aantal transacties
        €?\s*([\d\.,\s]+)\s+          # omzet incl
        ([\d\.,\s]+)\s+               # bezoekers
        ([\d\.,]+%?)\s+               # orderconversie
        ([\d\.,]+%?)\s+               # kassaconversie
        €?\s*([\d\.,\s]+)\s+          # gem orderwaarde
        (?:€?\s*([\d\.,\s]+)\s+)?     # gem kassawaarde (optioneel)
        €?\s*([\d\.,\s]+)\s* $        # omzet per bezoeker
        """
    )

    week_tables: Dict[str, pd.DataFrame] = {}

    for week, block in blocks.items():
        rows = []
        for rm in row_re.finditer(block):
            filiaalnr = rm.group(1).strip()
            filiaal = rm.group(2).strip()

            aant_trans_f = _parse_number(rm.group(3))
            omzet = _parse_number(rm.group(4))
            bezoekers_f = _parse_number(rm.group(5))
            orderconv = _parse_number(rm.group(6))
            kassaconv = _parse_number(rm.group(7))
            gem_ow = _parse_number(rm.group(8))
            gem_kw = _parse_number(rm.group(9)) if rm.group(9) is not None else None
            opb = _parse_number(rm.group(10))

            if aant_trans_f is None or bezoekers_f is None:
                continue

            rows.append(
                {
                    "Week": week,
                    "Filiaalnr": filiaalnr,
                    "Filiaal": filiaal,
                    "Aantal transacties": int(aant_trans_f),
                    "Omzet Incl": omzet,
                    "Bezoekers": int(bezoekers_f),
                    "Orderconversie": orderconv,
                    "Kassaconversie": kassaconv,
                    "Gem. orderwaarde": gem_ow,
                    "Gem. kassawaarde": gem_kw,
                    "Omzet per bezoeker": opb,
                }
            )

        if rows:
            week_tables[week] = pd.DataFrame(rows)

    return week_tables


# -----------------------------
# Bonus parsing (verkopers)
# -----------------------------
def parse_bonus_text(bonus_text: str) -> Tuple[Optional[str], pd.DataFrame]:
    text = _clean_text(bonus_text)

    month = None
    m = re.search(r"(?i)\bmaand\b\s*[:\-]?\s*([a-zA-Zà-ÿ]+)", text)
    if m:
        month = m.group(1).strip()

    rows = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue

        if re.search(r"(?i)\bmaand\b", raw):
            continue

        raw = re.sub(r"\t+", " ", raw)
        raw = re.sub(r"\s{2,}", "  ", raw)

        m2 = re.match(r"^\s*([^\d€#]+?)\s{2,}(.+?)\s*$", raw)
        if not m2:
            parts = raw.split()
            if len(parts) >= 2:
                name = " ".join(parts[:-1]).strip()
                val = parts[-1].strip()
            else:
                continue
        else:
            name = m2.group(1).strip()
            val = m2.group(2).strip()

        if not name:
            continue

        if "#n/b" in val.lower() or "n/b" in val.lower():
            continue

        num = _parse_number(val)
        if num is None:
            continue

        rows.append({"Verkoper": name, "Bonus": float(num)})

    df = pd.DataFrame(rows)
    return month, df


# -----------------------------
# Branch + week helpers
# -----------------------------
def normalize_branch_name(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace("&", " en ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\bhenders\s+en\s+hazel\b", "hendershazel", s)
    s = re.sub(r"\bhenders\s+hazel\b", "hendershazel", s)
    s = re.sub(r"\bin\s+house\b", "inhouse", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def weeknum_from_weekcode(week_code: str) -> int:
    return int(str(week_code)[-2:])


def weeks_desc(week_tables: Dict[str, pd.DataFrame]) -> List[str]:
    return sorted(week_tables.keys(), key=lambda w: int(w), reverse=True)


def weeks_asc(week_tables: Dict[str, pd.DataFrame]) -> List[str]:
    return sorted(week_tables.keys(), key=lambda w: int(w))


def all_branches_in_week_tables(week_tables: Dict[str, pd.DataFrame]) -> List[str]:
    branches: Set[str] = set()
    for df in week_tables.values():
        if "Filiaal" not in df.columns:
            continue
        for b in df["Filiaal"].astype(str).tolist():
            if normalize_branch_name(b) in {"grand total", "totaal", "total"}:
                continue
            branches.add(b.strip())
    return sorted(branches, key=lambda x: x.lower())


def filter_df_by_branches(df: pd.DataFrame, selected_branches: List[str]) -> pd.DataFrame:
    if not selected_branches:
        return df.iloc[0:0].copy()
    work = df.copy()
    work = work[
        ~work["Filiaal"]
        .astype(str)
        .map(lambda x: normalize_branch_name(x) in {"grand total", "totaal", "total"})
    ].copy()
    work = work[work["Filiaal"].astype(str).isin(selected_branches)].copy()
    return work


def add_bi_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Filiaal_key"] = out["Filiaal"].map(normalize_branch_name)
    return out


# -----------------------------
# 2025 Excel (LY) helpers
# -----------------------------
def load_ly_2025_excel(uploaded_file) -> pd.DataFrame:
    ly = pd.read_excel(uploaded_file, sheet_name="2025", header=5)

    if "Bedrijf" not in ly.columns or "Plaats" not in ly.columns:
        raise ValueError("Sheet '2025' mist kolommen 'Bedrijf' en/of 'Plaats'.")

    ly["Filiaal"] = (ly["Bedrijf"].astype(str).str.strip() + " " + ly["Plaats"].astype(str).str.strip())
    ly["Filiaal_key"] = ly["Filiaal"].map(normalize_branch_name)
    return ly


def add_ly_week_to_bi(df_bi: pd.DataFrame, ly_df: pd.DataFrame, week_num: int) -> pd.DataFrame:
    out = df_bi.copy()

    if week_num not in ly_df.columns:
        out["Omzet 2025"] = pd.NA
        return out

    ly_part = ly_df[["Filiaal_key", week_num]].copy()
    ly_part.rename(columns={week_num: "Omzet 2025"}, inplace=True)
    ly_part["Omzet 2025"] = pd.to_numeric(ly_part["Omzet 2025"], errors="coerce")

    out = out.merge(ly_part, on="Filiaal_key", how="left")
    return out


# -----------------------------
# PW Omzetstaat helpers (cumulatief omzet focus)
# -----------------------------
def _detect_pw_pm_prefix_from_winkels(winkels: pd.Series) -> str:
    vals = winkels.astype(str).str.strip()
    pw = vals.str.startswith("PW-").sum()
    pm = vals.str.startswith("PM-").sum()
    if pw == 0 and pm == 0:
        return "PW"
    return "PW" if pw >= pm else "PM"


def _stoplight_from_pctdiff(pct_diff: Optional[float]) -> str:
    if pct_diff is None or pd.isna(pct_diff):
        return "⚪"
    v = float(pct_diff)
    if v >= STOPLIGHT_GREEN_PCT:
        return "🟢"
    if v >= STOPLIGHT_ORANGE_PCT:
        return "🟠"
    return "🔴"


def load_pw_omzetstaat(uploaded_file) -> dict:
    """
    Leest PW Omzetstaat. Benchmark is nu op basis van cumulatieve omzet:
    - Cumulatief dit jaar uit kolom F (Excel)
    - Cumulatief vorig jaar bij voorkeur uit kolom G (Excel)

    Output columns:
    - Winkel
    - Cumulatief dit jaar
    - Cumulatief vorig jaar
    - Verschil (€)
    - Verschil (%)
    - Stoplicht (op basis van Verschil (%) met drempels)
    """
    xl = pd.ExcelFile(uploaded_file)
    sheet = None
    for s in xl.sheet_names:
        if normalize_branch_name(s) in {"pronto wonen", "prontowonen"}:
            sheet = s
            break
    if sheet is None:
        sheet = xl.sheet_names[0]

    raw = pd.read_excel(uploaded_file, sheet_name=sheet, header=None)

    # weekcode zoeken (eerste 20x20)
    weekcode = None
    rmax = min(20, len(raw))
    cmax = min(20, raw.shape[1])
    for r in range(rmax):
        for c in range(cmax):
            v = raw.iat[r, c]
            try:
                iv = int(v)
            except Exception:
                continue
            if 200000 <= iv <= 209999:
                weekcode = str(iv)
                break
        if weekcode:
            break

    # header row detecteren
    header_row = None
    for r in range(rmax):
        v = str(raw.iat[r, 0]).strip().lower()
        if v == "winkel":
            header_row = r
            break
    if header_row is None:
        header_row = 3

    main = pd.read_excel(uploaded_file, sheet_name=sheet, header=header_row)

    # winkelkolom bepalen
    col_winkel = None
    for c in main.columns:
        if normalize_branch_name(c) == "winkel":
            col_winkel = c
            break
    if col_winkel is None:
        col_winkel = main.columns[0]

    # cumulatief kolom F (Excel) = index 5 (0-based)
    if main.shape[1] <= 5:
        raise ValueError(
            f"Omzetstaat mist kolom F (cumulatief dit jaar). Aantal kolommen gevonden: {main.shape[1]}"
        )

    col_cum_this = main.columns[5]  # Excel F
    col_cum_last = main.columns[6] if main.shape[1] > 6 else None  # Excel G

    base_cols = [col_winkel, col_cum_this] + ([col_cum_last] if col_cum_last is not None else [])
    df = main[base_cols].copy()

    df.rename(
        columns={
            col_winkel: "Winkel",
            col_cum_this: "Cumulatief dit jaar",
            (col_cum_last if col_cum_last is not None else col_cum_this): "Cumulatief vorig jaar",
        },
        inplace=True,
    )

    df["Winkel"] = df["Winkel"].astype(str).str.strip()

    # Als kolom G ontbreekt, probeer alternatief "vorig jaar" kolomnaam
    if col_cum_last is None:
        alt_vorig = None
        for c in main.columns:
            if normalize_branch_name(c) in {"vorig jaar", "vorigjaar", "ly", "last year"}:
                alt_vorig = c
                break
        if alt_vorig is not None:
            df["Cumulatief vorig jaar"] = pd.to_numeric(main[alt_vorig], errors="coerce")
        else:
            df["Cumulatief vorig jaar"] = pd.NA

    df["Cumulatief dit jaar"] = pd.to_numeric(df["Cumulatief dit jaar"], errors="coerce")
    df["Cumulatief vorig jaar"] = pd.to_numeric(df["Cumulatief vorig jaar"], errors="coerce")

    df = df.dropna(subset=["Cumulatief dit jaar"])

    # PW/PM filter automatisch
    prefix = _detect_pw_pm_prefix_from_winkels(df["Winkel"])
    df = df[df["Winkel"].str.startswith(f"{prefix}-")].copy()

    # Verschillen op basis van cumulatieve omzet
    df["Verschil (€)"] = df["Cumulatief dit jaar"] - df["Cumulatief vorig jaar"]
    df["Verschil (%)"] = np.where(
        (df["Cumulatief vorig jaar"].notna()) & (df["Cumulatief vorig jaar"] != 0),
        ((df["Cumulatief dit jaar"] - df["Cumulatief vorig jaar"]) / df["Cumulatief vorig jaar"]) * 100.0,
        pd.NA,
    )
    df["Stoplicht"] = df["Verschil (%)"].map(_stoplight_from_pctdiff)

    df = df.reset_index(drop=True)

    return {
        "sheet": sheet,
        "weekcode": weekcode,
        "df_shops": df,
        "prefix": prefix,
    }


def build_pw_cum_benchmark(df_shops: pd.DataFrame) -> pd.DataFrame:
    out = df_shops[
        ["Winkel", "Cumulatief dit jaar", "Cumulatief vorig jaar", "Verschil (€)", "Verschil (%)", "Stoplicht"]
    ].copy()

    out["Cumulatief dit jaar"] = pd.to_numeric(out["Cumulatief dit jaar"], errors="coerce")
    out = out.sort_values("Cumulatief dit jaar", ascending=False, na_position="last")
    return out



def render_pw_cum_benchmark_figure(bdf: pd.DataFrame, title: str) -> plt.Figure:
    """
    Grafiek toont cumulatieve omzet (dit jaar) als balk.
    Stoplicht en % verschil zitten in tabel; sorting is op % verschil.
    """
    work = bdf.copy()
    work["Cumulatief dit jaar"] = pd.to_numeric(work["Cumulatief dit jaar"], errors="coerce").fillna(0)

    labels = work["Winkel"].astype(str).tolist()
    values = work["Cumulatief dit jaar"].astype(float).tolist()

    fig, ax = plt.subplots(figsize=(16, 9))
    x = list(range(len(labels)))

    colors = [
        RED
        if normalize_branch_name(lbl) in {"pw zoeterwoude", "pm zoeterwoude", "pronto zoeterwoude", "profijt zoeterwoude"}
        else GREY
        for lbl in labels
    ]

    bg = _load_background_image()
    if bg is not None and len(values) > 0:
        img, _ = bg
        ymax = max(values) * 1.15 if max(values) > 0 else 1
        ax.imshow(img, extent=[-0.5, len(labels) - 0.5, 0, ymax], aspect="auto", alpha=0.25, zorder=0)

    ax.bar(x, values, color=colors, zorder=2)

    ax.set_title(title)
    ax.set_xlabel("Winkel")
    ax.set_ylabel("Cumulatieve omzet dit jaar")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    fig.tight_layout()
    return fig


# -----------------------------
# Background image
# -----------------------------
def _load_background_image() -> Optional[Tuple[object, str]]:
    here = Path(__file__).resolve().parent
    p = here / BACKGROUND_IMAGE
    if not p.exists():
        return None
    try:
        img = mpimg.imread(str(p))
        return img, str(p)
    except Exception:
        return None


# -----------------------------
# Rendering
# -----------------------------
def render_metric_figure(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    selected_branches: List[str],
    compare_2025: bool = False,
) -> plt.Figure:
    work = filter_df_by_branches(df, selected_branches).copy()

    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0)
    work = work.sort_values(metric_col, ascending=False)

    labels = work["Filiaal"].astype(str).tolist()
    values_2026 = work[metric_col].tolist()
    colors_2026 = [RED if normalize_branch_name(lbl) in ZWT_NAMES else GREY for lbl in labels]

    fig, ax = plt.subplots(figsize=(16, 9))

    bg = _load_background_image()
    if bg is not None and len(values_2026) > 0:
        img, _ = bg
        ymax = max(values_2026) * 1.12 if max(values_2026) > 0 else 1
        ax.imshow(
            img,
            extent=[-0.5, len(labels) - 0.5, 0, ymax],
            aspect="auto",
            alpha=0.25,
            zorder=0,
        )

    x = list(range(len(labels)))
    has_2025 = compare_2025 and ("Omzet 2025" in work.columns) and (metric_col == "Omzet Incl")

    if has_2025:
        values_2025 = pd.to_numeric(work["Omzet 2025"], errors="coerce").fillna(0).tolist()
        width = 0.38
        ax.bar([i - width / 2 for i in x], values_2026, width=width, color=colors_2026, zorder=2, label="2026")
        ax.bar([i + width / 2 for i in x], values_2025, width=width, color=BLUE, zorder=2, label="2025")
        ax.legend()
    else:
        ax.bar(x, values_2026, color=colors_2026, zorder=2)

    ax.set_title(title)
    ax.set_xlabel("Filiaal")
    ax.set_ylabel("Waarde")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    fig.tight_layout()
    return fig


def render_bonus_figure(bonus_df: pd.DataFrame, title: str) -> plt.Figure:
    work = bonus_df.copy()
    work["Bonus"] = pd.to_numeric(work["Bonus"], errors="coerce").fillna(0)
    work = work.sort_values("Bonus", ascending=False)

    labels = work["Verkoper"].astype(str).tolist()
    values = work["Bonus"].tolist()

    fig, ax = plt.subplots(figsize=(16, 9))

    bg = _load_background_image()
    if bg is not None and len(values) > 0:
        img, _ = bg
        ymax = max(values) * 1.12 if max(values) > 0 else 1
        ax.imshow(
            img,
            extent=[-0.5, len(labels) - 0.5, 0, ymax],
            aspect="auto",
            alpha=0.25,
            zorder=0,
        )

    x = list(range(len(labels)))
    ax.bar(x, values, color=GREY, zorder=2)

    ax.set_title(title)
    ax.set_xlabel("Verkoper")
    ax.set_ylabel("Bonus")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    fig.tight_layout()
    return fig


# -----------------------------
# Forecast helpers (per filiaal)
# -----------------------------
def _next_weekcode(latest_weekcode: str) -> str:
    s = str(latest_weekcode)
    if not re.fullmatch(r"20\d{4}", s):
        return "000000"
    year = int(s[:4])
    ww = int(s[-2:])
    ww_next = ww + 1
    year_next = year
    if ww_next >= 54:
        ww_next = 1
        year_next += 1
    return f"{year_next}{ww_next:02d}"


def forecast_next_week_from_values(values: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not values:
        return None, None, None

    y = [float(v) for v in values if v is not None]
    if len(y) == 0:
        return None, None, None
    if len(y) == 1:
        fc = y[0]
        return fc, fc * 0.9, fc * 1.1

    k = min(8, len(y))
    yk = y[-k:]

    weights = list(range(1, k + 1))
    wsum = float(sum(weights))
    wavg = sum(v * w for v, w in zip(yk, weights)) / wsum

    trend = (yk[-1] - yk[0]) / max(1, (k - 1))
    fc = wavg + 0.5 * trend

    pct_changes = []
    for i in range(1, len(yk)):
        prev = yk[i - 1]
        cur = yk[i]
        if prev > 0:
            pct_changes.append((cur - prev) / prev)

    if len(pct_changes) >= 2:
        vol = float(pd.Series(pct_changes).std())
    else:
        vol = 0.12

    vol = max(0.05, min(vol, 0.35))
    low = max(0.0, fc * (1 - 1.3 * vol))
    high = fc * (1 + 1.3 * vol)
    return fc, low, high


def build_branch_weekly_omzet_matrix(
    week_tables: Dict[str, pd.DataFrame],
    selected_branches: List[str],
) -> pd.DataFrame:
    weeks = weeks_asc(week_tables)
    branches = selected_branches[:]

    data = []
    for wk in weeks:
        df = week_tables[wk].copy()
        df = filter_df_by_branches(df, branches)
        df["Omzet Incl"] = pd.to_numeric(df["Omzet Incl"], errors="coerce")

        row = {"Week": wk}
        for b in branches:
            v = df.loc[df["Filiaal"] == b, "Omzet Incl"]
            row[b] = float(v.iloc[0]) if len(v) > 0 and pd.notna(v.iloc[0]) else None
        data.append(row)

    out = pd.DataFrame(data)
    return out


def build_branch_forecast_df(
    week_tables: Dict[str, pd.DataFrame],
    selected_branches: List[str],
) -> Tuple[str, pd.DataFrame]:
    matrix = build_branch_weekly_omzet_matrix(week_tables, selected_branches)
    if matrix.empty:
        return "000000", pd.DataFrame()

    latest_week = str(matrix["Week"].iloc[-1])
    next_week = _next_weekcode(latest_week)

    rows = []
    for b in selected_branches:
        vals = matrix[b].dropna().astype(float).tolist() if b in matrix.columns else []
        fc, low, high = forecast_next_week_from_values(vals)
        if fc is None:
            continue
        rows.append(
            {
                "Filiaal": b,
                "Forecast": float(fc),
                "Low": float(low) if low is not None else None,
                "High": float(high) if high is not None else None,
                "Weken gebruikt": len(vals),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Forecast", ascending=False)
    return next_week, df


def render_forecast_figure(
    forecast_df: pd.DataFrame,
    title: str,
) -> plt.Figure:
    work = forecast_df.copy()
    work["Forecast"] = pd.to_numeric(work["Forecast"], errors="coerce").fillna(0)
    work["Low"] = pd.to_numeric(work["Low"], errors="coerce")
    work["High"] = pd.to_numeric(work["High"], errors="coerce")
    work = work.sort_values("Forecast", ascending=False)

    labels = work["Filiaal"].astype(str).tolist()
    values = work["Forecast"].astype(float).tolist()
    lows = work["Low"].astype(float).tolist()
    highs = work["High"].astype(float).tolist()

    yerr_lower = []
    yerr_upper = []
    for v, lo, hi in zip(values, lows, highs):
        if pd.isna(lo) or pd.isna(hi):
            yerr_lower.append(0.0)
            yerr_upper.append(0.0)
        else:
            yerr_lower.append(max(0.0, v - lo))
            yerr_upper.append(max(0.0, hi - v))

    colors = [RED if normalize_branch_name(lbl) in ZWT_NAMES else GREY for lbl in labels]

    fig, ax = plt.subplots(figsize=(16, 9))

    bg = _load_background_image()
    if bg is not None and len(values) > 0:
        img, _ = bg
        ymax = max(values) * 1.15 if max(values) > 0 else 1
        ax.imshow(
            img,
            extent=[-0.5, len(labels) - 0.5, 0, ymax],
            aspect="auto",
            alpha=0.25,
            zorder=0,
        )

    x = list(range(len(labels)))
    ax.bar(x, values, color=colors, zorder=2)

    ax.errorbar(
        x,
        values,
        yerr=[yerr_lower, yerr_upper],
        fmt="none",
        ecolor="black",
        elinewidth=1,
        capsize=4,
        zorder=3,
    )

    ax.set_title(title)
    ax.set_xlabel("Filiaal")
    ax.set_ylabel("Voorspelde omzet")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    fig.tight_layout()
    return fig


# -----------------------------
# Trend helpers
# -----------------------------
def pick_last_n_weeks_window(selected_week: str, available_weeks_desc: List[str], n: int = 4) -> List[str]:
    if selected_week not in available_weeks_desc:
        return []
    idx = available_weeks_desc.index(selected_week)
    return available_weeks_desc[idx: idx + n]


def build_trend_df(
    week_tables: Dict[str, pd.DataFrame],
    metric_col: str,
    selected_week: str,
    available_weeks_desc: List[str],
    selected_branches: List[str],
    n: int = 4,
) -> pd.DataFrame:
    weeks_window = pick_last_n_weeks_window(selected_week, available_weeks_desc, n=n)
    records = []

    for week in weeks_window:
        df = week_tables[week].copy()
        df = filter_df_by_branches(df, selected_branches)
        df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")

        for _, r in df.iterrows():
            records.append(
                {
                    "Week": week,
                    "Filiaal": str(r["Filiaal"]),
                    "Value": float(r[metric_col]) if pd.notna(r[metric_col]) else None,
                }
            )

    out = pd.DataFrame(records)
    if out.empty:
        return out

    out["Week"] = pd.Categorical(out["Week"], categories=weeks_window, ordered=True)
    out = out.sort_values(["Week", "Filiaal"])
    return out


def render_trend_figure(trend_df: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 6))

    if trend_df.empty or "Week" not in trend_df.columns:
        ax.set_title(title)
        ax.text(
            0.5,
            0.5,
            "Geen trenddata (selecteer filialen en zorg dat er meerdere weken in de mail staan).",
            ha="center",
            va="center",
        )
        ax.axis("off")
        fig.tight_layout()
        return fig

    week_labels = list(trend_df["Week"].cat.categories)
    x_pos = list(range(len(week_labels)))

    for filiaal, part in trend_df.groupby("Filiaal"):
        xs = [week_labels.index(str(w)) for w in part["Week"].astype(str).tolist()]
        ys = part["Value"].tolist()
        ax.plot(xs, ys, marker="o", label=filiaal)

    ax.set_title(title)
    ax.set_xlabel("Week (nieuw → oud)")
    ax.set_ylabel("Waarde")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(week_labels)
    ax.grid(True, linestyle="--", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    return fig


# -----------------------------
# Export
# -----------------------------
def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_yodeck_zip(
    df: pd.DataFrame,
    week: str,
    selected_branches: List[str],
    compare_2025: bool = False,
) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for code, (col, title) in METRICS.items():
            fig = render_metric_figure(
                df,
                metric_col=col,
                title=f"{title} (week {week})",
                selected_branches=selected_branches,
                compare_2025=compare_2025,
            )
            z.writestr(f"{code}.png", fig_to_png_bytes(fig))
    out.seek(0)
    return out.read()


def place_yodeck_files(
    df: pd.DataFrame,
    week: str,
    selected_branches: List[str],
    compare_2025: bool = False,
) -> Tuple[bool, str]:
    try:
        YODECK_TARGET_DIR.mkdir(parents=True, exist_ok=True)

        for code, (col, title) in METRICS.items():
            fig = render_metric_figure(
                df,
                metric_col=col,
                title=f"{title} (week {week})",
                selected_branches=selected_branches,
                compare_2025=compare_2025,
            )
            png = fig_to_png_bytes(fig)
            out_path = YODECK_TARGET_DIR / f"{code}.png"
            with open(out_path, "wb") as f:
                f.write(png)

        return True, f"Gelukt. 4 grafieken geplaatst in: {YODECK_TARGET_DIR}"
    except Exception as e:
        return False, f"Mislukt om te plaatsen. Fout: {e}"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

in_col1, in_col2 = st.columns([1, 1], vertical_alignment="top")

with in_col1:
    email_text = st.text_area(
        "BI-mailtekst (plakken)",
        height=60,
        placeholder="Plak hier de BI-mailtekst met weekblokken (bijv. 202601) en tabelregels…",
    )
    read_btn = st.button("Lees mail")

with in_col2:
    bonus_text = st.text_area(
        "Bonus (verkopers) plakken",
        height=60,
        placeholder="Plak hier de bonuslijst (naam + bedrag, en evt. 'maand januari')…",
    )
    read_bonus_btn = st.button("Lees bonus")

if read_bonus_btn:
    if not bonus_text.strip():
        st.error("Plak eerst de bonuslijst.")
    else:
        month, bdf = parse_bonus_text(bonus_text)
        if bdf.empty:
            st.error("Geen bonusregels gevonden. Gebruik regels als: Naam <tab/spaties> € 45,00")
        else:
            st.session_state["bonus_month"] = month
            st.session_state["bonus_df"] = bdf
            st.success("Bonusregels ingelezen.")

if read_btn:
    if not email_text.strip():
        st.error("Plak eerst de mailtekst.")
    else:
        wt = parse_week_blocks(email_text)
        if not wt:
            st.error("Geen weektabellen gevonden. Plak de weekblokken (bijv. 202601) en tabelregels mee.")
        else:
            st.session_state["week_tables"] = wt
            st.success(f"Gevonden weken: {', '.join(sorted(wt.keys(), reverse=True))}")

week_tables: Dict[str, pd.DataFrame] = st.session_state.get("week_tables", {})

if week_tables:
    available_desc = weeks_desc(week_tables)
    branch_options = all_branches_in_week_tables(week_tables)

    zwt_present = [b for b in branch_options if normalize_branch_name(b) in ZWT_NAMES]
    default_selection = zwt_present if zwt_present else branch_options

    with st.sidebar:
        st.subheader("Filters")
        selected_branches = st.multiselect(
            "Filialen opnemen",
            options=branch_options,
            default=default_selection,
        )
        show_raw = st.checkbox("Toon ruwe data", value=False)

        st.divider()
        st.subheader("Vergelijking met 2025")
        ly_file = st.file_uploader("Excel omzetten 2025", type=["xlsx"])
        compare_2025 = st.checkbox("Toon 2025 naast 2026 (alleen omzet)", value=False)

        if ly_file is not None:
            try:
                st.session_state["ly_df"] = load_ly_2025_excel(ly_file)
                st.caption("2025-excel geladen")
            except Exception as e:
                st.session_state.pop("ly_df", None)
                st.error(f"Kon 2025-excel niet lezen: {e}")

        st.divider()
        st.subheader("Pronto cumulatief omzet t.o.v. vorig jaar")
        pw_file = st.file_uploader("PW Omzetstaat (xlsx)", type=["xlsx"])
        show_pw_benchmark = st.checkbox("Toon cumulatieve omzet + stoplicht", value=False)

        if pw_file is not None:
            try:
                st.session_state["pw_state"] = load_pw_omzetstaat(pw_file)
                st.caption("PW Omzetstaat geladen")
            except Exception as e:
                st.session_state.pop("pw_state", None)
                st.error(f"Kon PW Omzetstaat niet lezen: {e}")

    col1, col2 = st.columns([1, 1], vertical_alignment="center")

    with col1:
        week = st.selectbox(
            "Week",
            available_desc,
            label_visibility="collapsed",
            help="Kies week",
        )
        st.caption("week")

    with col2:
        metric_key = st.selectbox(
            "Metric",
            list(METRICS.keys()),
            index=0,
            label_visibility="collapsed",
            help="Kies metric",
        )
        st.caption("metric")

    metric_col, metric_title = METRICS[metric_key]
    df_week = week_tables[week]
    df_bi = add_bi_keys(df_week)

    ly_df = st.session_state.get("ly_df")
    if compare_2025 and (ly_df is not None):
        wn = weeknum_from_weekcode(week)
        df_bi = add_ly_week_to_bi(df_bi, ly_df, wn)
    else:
        df_bi["Omzet 2025"] = pd.NA

    if show_raw:
        st.dataframe(df_bi, use_container_width=True)

    if not selected_branches:
        st.warning("Selecteer minimaal 1 filiaal om grafieken te tonen.")
    else:
        bar_fig = render_metric_figure(
            df_bi,
            metric_col=metric_col,
            title=f"{metric_title} (week {week})",
            selected_branches=selected_branches,
            compare_2025=compare_2025,
        )
        st.pyplot(bar_fig, clear_figure=True)

        st.divider()
        tcol1, tcol2 = st.columns([1, 1], vertical_alignment="center")
        with tcol1:
            show_trend = st.checkbox("Toon trend (4 weken)", value=False)
        with tcol2:
            make_forecast = st.button("maak voorspelling")

        if show_trend:
            window_weeks = pick_last_n_weeks_window(week, available_desc, n=4)
            st.caption(f"Weeken in trend: {', '.join(window_weeks) if window_weeks else 'geen'}")

            trend_df = build_trend_df(
                week_tables=week_tables,
                metric_col=metric_col,
                selected_week=week,
                available_weeks_desc=available_desc,
                selected_branches=selected_branches,
                n=4,
            )
            trend_fig = render_trend_figure(trend_df, title=f"Trend (4 weken) – {metric_title}")
            st.pyplot(trend_fig, clear_figure=True)

        if make_forecast:
            next_week, fdf = build_branch_forecast_df(week_tables, selected_branches)
            if fdf.empty:
                st.warning("Te weinig data om voorspellingen per filiaal te maken. Plak meerdere weken.")
            else:
                st.divider()
                st.caption("Voorspelling weekomzet per filiaal (Omzet Incl)")
                fig = render_forecast_figure(fdf, title=f"Voorspelling omzet (week {next_week})")
                st.pyplot(fig, clear_figure=True)

                st.dataframe(
                    fdf[["Filiaal", "Forecast", "Low", "High", "Weken gebruikt"]],
                    use_container_width=True,
                )

        st.divider()
        if st.button("1-klik Yodeck export (zip)"):
            st.session_state["yodeck_zip_bytes"] = build_yodeck_zip(
                df=df_bi,
                week=week,
                selected_branches=selected_branches,
                compare_2025=compare_2025,
            )
            st.session_state["yodeck_last_week"] = week
            st.session_state["yodeck_last_selected_branches"] = selected_branches
            st.session_state["yodeck_last_compare_2025"] = compare_2025

        if "yodeck_zip_bytes" in st.session_state:
            btn1, btn2 = st.columns(2)

            with btn1:
                st.download_button(
                    label="Download yodeck.zip",
                    data=st.session_state["yodeck_zip_bytes"],
                    file_name="yodeck.zip",
                    mime="application/zip",
                )

            with btn2:
                if st.button("maak yodeck"):
                    ok, msg = place_yodeck_files(
                        df=df_bi,
                        week=st.session_state.get("yodeck_last_week", week),
                        selected_branches=st.session_state.get("yodeck_last_selected_branches", selected_branches),
                        compare_2025=st.session_state.get("yodeck_last_compare_2025", compare_2025),
                    )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    # PW cumulatief omzet benchmark blok onderaan (alleen als aangezet)
    pw_state = st.session_state.get("pw_state")
    if pw_state and show_pw_benchmark:
        df_shops = pw_state.get("df_shops")
        prefix = pw_state.get("prefix", "PW")
        if isinstance(df_shops, pd.DataFrame) and not df_shops.empty:
            bdf = build_pw_cum_benchmark(df_shops)
            wcode = pw_state.get("weekcode") or "onbekend"

            st.divider()
            st.caption(f"Pronto cumulatieve omzet (kolom F) t.o.v. vorig jaar + stoplicht (week {wcode})")

            fig = render_pw_cum_benchmark_figure(
                bdf,
                title=f"Cumulatieve omzet dit jaar (week {wcode})",
            )
            st.pyplot(fig, clear_figure=True)

            focus = bdf[bdf["Winkel"].isin([f"{prefix}-Zoeterwoude", f"{prefix}-Gouda"])].copy()
            if not focus.empty:
                st.caption("Focus: Zoeterwoude en Gouda")
                st.dataframe(
                    focus[
                        ["Stoplicht", "Winkel", "Cumulatief dit jaar", "Cumulatief vorig jaar", "Verschil (€)", "Verschil (%)"]
                    ],
                    use_container_width=True,
                )

            st.caption(
                f"Stoplichtregels (op Verschil %): 🟢 ≥ +{STOPLIGHT_GREEN_PCT:.0f}% | 🟠 {STOPLIGHT_ORANGE_PCT:.0f}%..+{STOPLIGHT_GREEN_PCT:.0f}% | 🔴 < {STOPLIGHT_ORANGE_PCT:.0f}%"
            )

            if st.checkbox("Toon volledige cumulatieve omzet tabel", value=False):
                st.dataframe(
                    bdf[
                        ["Stoplicht", "Winkel", "Cumulatief dit jaar", "Cumulatief vorig jaar", "Verschil (€)", "Verschil (%)"]
                    ],
                    use_container_width=True,
                )
        else:
            st.warning("PW Omzetstaat geladen, maar winkeltabel ontbreekt.")

else:
    st.info("Plak je BI-mailtekst en klik op ‘Lees mail’.")

bonus_df = st.session_state.get("bonus_df")
if isinstance(bonus_df, pd.DataFrame) and not bonus_df.empty:
    st.divider()
    month = st.session_state.get("bonus_month")
    title = f"Bonus {month}" if month else "Bonus"
    bonus_fig = render_bonus_figure(bonus_df, title=title)
    st.pyplot(bonus_fig, clear_figure=True)

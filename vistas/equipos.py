from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from escudos_helper import (
    agregar_columna_escudo,
    config_columna_escudo,
    img_escudo_html,
)

RED = "#ED1A3B"
PALETTE = ["#ED1A3B", "#3b82f6", "#10b981", "#f59e0b", "#a855f7", "#ec4899"]
GRAY = "#4a4a52"
GRID = "rgba(255,255,255,0.06)"
AXIS_TXT = "#8b8b95"
AXIS_LINE = "#26262d"

PLOT_LAYOUT = dict(
    font=dict(family="Manrope, sans-serif", size=12, color="#a0a0a8"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=20, t=25, b=10),
    hoverlabel=dict(bgcolor="#17171c", bordercolor=RED, font=dict(family="Manrope", size=12, color="#ffffff")),
)

TRADUCCION_SITUACION = {
    "assisted": "Jugada elaborada",
    "open-play": "Jugada abierta",
    "regular": "Jugada abierta",
    "set-piece": "Pelota parada (otra)",
    "corner": "Córner",
    "free-kick": "Tiro libre",
    "penalty": "Penal",
    "fast-break": "Contraataque",
    "throw-in-set-piece": "Saque lateral",
}

SITUACIONES_ABP = {"corner", "free-kick", "set-piece", "throw-in-set-piece", "penalty"}
SITUACIONES_ABP_SIN_PENAL = {"corner", "free-kick", "set-piece", "throw-in-set-piece"}

TRADUCCION_CUERPO = {
    "right-foot": "Pie derecho",
    "left-foot": "Pie izquierdo",
    "head": "Cabeza",
    "other": "Otro",
}

POS_ABR = {
    "Arquero": "ARQ",
    "Defensor": "DEF",
    "Mediocampista": "MED",
    "Delantero": "DEL",
}


def _estilizar_ejes(fig, grid_x=False, grid_y=True):
    base = dict(zeroline=False, showline=True, linecolor=AXIS_LINE, tickfont=dict(size=11, color=AXIS_TXT))
    fig.update_xaxes(showgrid=grid_x, gridcolor=GRID, **base)
    fig.update_yaxes(showgrid=grid_y, gridcolor=GRID, **base)
    return fig


def _ir_a_ficha_club(club_nombre: str):
    st.session_state["eq_ficha_club_sel"] = club_nombre
    st.session_state["eq_subvista_nav"] = "🔎 Ficha de Club"
    st.session_state["_scroll_top"] = True


def _ir_a_buscador_partido(label_partido: str):
    st.session_state["busc_eq"] = "Todos los equipos"
    st.session_state["busc_partido"] = label_partido
    st.session_state["eq_subvista_nav"] = "🔍 Buscador de Partidos"
    st.session_state["_scroll_top"] = True


def _ir_a_ficha_jugador_desde_club(nombre_jugador: str):
    st.session_state["ficha_jug_eq"] = "Todos"
    st.session_state["ficha_jug_nombre"] = nombre_jugador
    st.session_state["jug_subvista_nav"] = "🔎 Ficha de Jugador"
    st.session_state["nav_principal_enciclo"] = "🏃 Jugadores y Scouting"
    st.session_state["_scroll_top"] = True


@st.cache_data(show_spinner=False)
def _cargar_tiros_fallback() -> pd.DataFrame:
    ruta = Path(__file__).resolve().parents[1] / "datos" / "tiros.parquet"
    if not ruta.exists():
        return pd.DataFrame()
    return pd.read_parquet(ruta)


def _preparar_equipos(df_eq: pd.DataFrame) -> pd.DataFrame:
    """Cruza cada partido con los datos del rival para tener métricas en contra."""
    cols_rival = [
        "expected_goals", "ball_possession", "total_shots_on_goal",
        "shots_on_goal", "big_chance_created", "touches_in_opp_box",
        "pct_pases", "duel_won_percent", "corner_kicks", "fouls",
        "goalkeeper_saves", "ball_recovery",
    ]
    disp = [c for c in cols_rival if c in df_eq.columns]
    rival = df_eq[["match_id", "equipo"] + disp].rename(
        columns={"equipo": "rival", **{c: f"{c}_contra" for c in disp}}
    )
    return df_eq.merge(rival, on=["match_id", "rival"], how="left")


def _enriquecer_tiros_con_rival(df_tiros: pd.DataFrame, df_eq: pd.DataFrame, df_jug: pd.DataFrame | None = None) -> pd.DataFrame:
    """Asigna rival y jugador_id a cada tiro, excluye tandas de penales (shootout) y filtra al período activo."""
    if df_tiros is None or df_tiros.empty or df_eq.empty:
        return pd.DataFrame()
    t = df_tiros.copy()
    if "match_id" in t.columns and "match_id" in df_eq.columns:
        t = t[t["match_id"].isin(df_eq["match_id"].unique())].copy()
    if t.empty:
        return pd.DataFrame()

    t["_sit_low"] = t["situacion"].astype(str).str.lower().str.strip() if "situacion" in t.columns else ""
    t = t[t["_sit_low"] != "shootout"].copy()
    if t.empty:
        return pd.DataFrame()

    if "rival" not in t.columns and {"match_id", "equipo", "rival"}.issubset(df_eq.columns):
        mapa_riv = df_eq[["match_id", "equipo", "rival"]].drop_duplicates(["match_id", "equipo"])
        t = t.merge(mapa_riv, on=["match_id", "equipo"], how="left")

    # Mapear jugador_id desde df_jug para unificar jugadores que cambiaron de club sin mezclar homónimos
    if df_jug is not None and not df_jug.empty and {"match_id", "equipo", "jugador", "jugador_id"}.issubset(df_jug.columns):
        mapa_jid = df_jug[["match_id", "equipo", "jugador", "jugador_id"]].drop_duplicates(["match_id", "equipo", "jugador"])
        t = t.merge(mapa_jid, on=["match_id", "equipo", "jugador"], how="left")
        t["_pid"] = t["jugador_id"].fillna(t["jugador"]).astype(str)
    else:
        t["_pid"] = t["jugador"].astype(str) if "jugador" in t.columns else ""

    t["_xg"] = pd.to_numeric(t["xg"], errors="coerce").fillna(0.0) if "xg" in t.columns else 0.0
    t["_xgot"] = pd.to_numeric(t["xgot"], errors="coerce").fillna(0.0) if "xgot" in t.columns else 0.0
    t["_gol"] = (
        (pd.to_numeric(t["es_gol"], errors="coerce").fillna(0).astype(int) == 1)
        if "es_gol" in t.columns
        else (t["resultado"].astype(str).str.lower() == "goal" if "resultado" in t.columns else False)
    )
    return t


def _formatear_clubs_serie(s: pd.Series) -> str:
    """Devuelve 'Club A' si jugó en uno solo, o 'Club A / Club B' en orden de aparición si cambió de equipo."""
    unicos = list(dict.fromkeys([str(x) for x in s if pd.notna(x) and str(x).strip() != ""]))
    return " / ".join(unicos) if unicos else "-"


def _calcular_lanzadores_abp(t_abp: pd.DataFrame, df_jug: pd.DataFrame, club_foco: str = "Toda la Liga") -> pd.DataFrame:
    """Identifica asistidores de goles de pelota parada y lanzadores/centradores.
    - Si club_foco == 'Toda la Liga': consolida toda la temporada del jugador (uniendo sus clubes).
    - Si club_foco es un club puntual: filtra solo lo producido con esa camiseta.
    """
    if t_abp.empty or df_jug.empty:
        return pd.DataFrame()

    mids_activos = t_abp["match_id"].unique()
    j_sub = df_jug[df_jug["match_id"].isin(mids_activos)].copy()
    if j_sub.empty:
        return pd.DataFrame()

    if "fecha_dt" in j_sub.columns:
        j_sub = j_sub.sort_values(["fecha_dt", "match_id"])

    for c in ["goalAssist", "keyPass", "accurateCross", "totalCross", "minutesPlayed"]:
        j_sub[c] = pd.to_numeric(j_sub[c], errors="coerce").fillna(0) if c in j_sub.columns else 0

    j_sub["_pid"] = j_sub["jugador_id"].astype(str) if "jugador_id" in j_sub.columns else j_sub["jugador"].astype(str)

    # 1. Asignar cada gol de pelota parada al asistidor del mismo equipo en ese partido
    goles_abp = t_abp[t_abp["_gol"]].copy()
    asist_abp_map: dict[tuple[str, str], int] = {}

    if not goles_abp.empty and "goalAssist" in j_sub.columns:
        asist_partido = j_sub[j_sub["goalAssist"] > 0].copy()
        for (mid, eq), grp_g in goles_abp.groupby(["match_id", "equipo"]):
            cand = asist_partido[(asist_partido["match_id"] == mid) & (asist_partido["equipo"] == eq)].copy()
            if cand.empty:
                continue
            pool = []
            for _, r_c in cand.iterrows():
                for _ in range(int(round(r_c["goalAssist"]))):
                    pool.append((str(r_c["_pid"]), str(r_c["jugador"]), float(r_c["accurateCross"]), float(r_c["keyPass"])))
            pool.sort(key=lambda x: (x[2], x[3]), reverse=True)

            usados_idx = set()
            for _, r_g in grp_g.iterrows():
                autor_pid = str(r_g.get("_pid", ""))
                autor_nom = str(r_g.get("jugador", ""))
                elegido_pid = None
                for idx_p, (pid_a, nom_a, _, _) in enumerate(pool):
                    if idx_p in usados_idx:
                        continue
                    if pid_a != autor_pid and nom_a != autor_nom:
                        elegido_pid = pid_a
                        usados_idx.add(idx_p)
                        break
                if elegido_pid:
                    asist_abp_map[(elegido_pid, str(eq))] = asist_abp_map.get((elegido_pid, str(eq)), 0) + 1

    # 2. Métricas de envío/pegada en partidos jugados
    j_jugados = j_sub[j_sub["minutesPlayed"] > 0].copy()
    if club_foco != "Toda la Liga":
        j_jugados = j_jugados[j_jugados["equipo"] == club_foco].copy()

    if j_jugados.empty:
        return pd.DataFrame()

    # Asignar asistencias ABP una vez por combinación (pid, equipo)
    j_jugados["_asist_abp_fila"] = 0
    vistos_pe = set()
    for idx_r, r in j_jugados.iterrows():
        clave = (str(r["_pid"]), str(r["equipo"]))
        if clave not in vistos_pe:
            vistos_pe.add(clave)
            j_jugados.loc[idx_r, "_asist_abp_fila"] = asist_abp_map.get(clave, 0)

    agg_peg = (
        j_jugados.groupby("_pid", as_index=False)
        .agg(
            Jugador=("jugador", "last"),
            Club=("equipo", _formatear_clubs_serie),
            Club_Escudo=("equipo", "last"),
            PJ=("match_id", "count"),
            Asist_ABP=("_asist_abp_fila", "sum"),
            Asist_Tot=("goalAssist", "sum"),
            Pases_Clave=("keyPass", "sum"),
            Centros_OK=("accurateCross", "sum"),
            Centros_Tot=("totalCross", "sum"),
        )
    )
    agg_peg["Pct_Centros"] = np.where(
        agg_peg["Centros_Tot"] > 0, agg_peg["Centros_OK"] / agg_peg["Centros_Tot"] * 100.0, 0.0
    )

    agg_peg = agg_peg[(agg_peg["Asist_ABP"] > 0) | (agg_peg["Centros_OK"] >= 5)].copy()
    for c_i in ["PJ", "Asist_ABP", "Asist_Tot", "Pases_Clave", "Centros_OK", "Centros_Tot"]:
        agg_peg[c_i] = agg_peg[c_i].round(0).astype(int)

    return agg_peg.sort_values(
        ["Asist_ABP", "Centros_OK", "Pases_Clave"], ascending=[False, False, False]
    ).reset_index(drop=True)


def _render_grafico_arco_zonas(df_t: pd.DataFrame, titulo: str = "Distribución de Remates en el Arco"):
    """Visualiza sobre un arco esquemático hacia dónde van los remates y goles (mostrando goles y efectividad sin hover)."""
    if df_t.empty or "zona_arco" not in df_t.columns:
        return

    coords_adentro = {
        "top-left": (-2.45, 1.92, "Ángulo Izq."),
        "high-left": (-2.45, 1.92, "Ángulo Izq."),
        "top-centre": (0.0, 1.92, "Arriba Centro"),
        "high-centre": (0.0, 1.92, "Arriba Centro"),
        "high": (0.0, 1.92, "Arriba Centro"),
        "top-right": (2.45, 1.92, "Ángulo Der."),
        "high-right": (2.45, 1.92, "Ángulo Der."),
        "low-left": (-2.45, 0.62, "Abajo Izq."),
        "bottom-left": (-2.45, 0.62, "Abajo Izq."),
        "left": (-2.95, 1.25, "Junto al Palo Izq."),
        "low-centre": (0.0, 0.62, "Abajo Centro"),
        "bottom-centre": (0.0, 0.62, "Abajo Centro"),
        "low-right": (2.45, 0.62, "Abajo Der."),
        "bottom-right": (2.45, 0.62, "Abajo Der."),
        "right": (2.95, 1.25, "Junto al Palo Der."),
    }

    coords_afuera = {
        "post-left": (-3.66, 1.22, "Palo Izq."),
        "post-right": (3.66, 1.22, "Palo Der."),
        "bar": (0.0, 2.44, "Travesaño"),
        "close-left": (-4.35, 1.25, "Cerca Palo Izq."),
        "close-right": (4.35, 1.25, "Cerca Palo Der."),
        "close-high": (0.0, 2.82, "Cerca por Arriba"),
        "high": (0.0, 3.28, "Por Arriba"),
        "high-centre": (0.0, 3.28, "Por Arriba"),
        "high-left": (-3.25, 3.16, "Afuera Arriba Izq."),
        "high-right": (3.25, 3.16, "Afuera Arriba Der."),
        "left": (-4.85, 0.72, "Desviado Izq."),
        "wide-left": (-4.85, 0.72, "Desviado Izq."),
        "right": (4.85, 0.72, "Desviado Der."),
        "wide-right": (4.85, 0.72, "Desviado Der."),
    }

    z_series = df_t["zona_arco"].astype(str).str.lower().str.strip()
    registros = []
    for idx, z_val in z_series.items():
        if z_val == "blocked":
            continue
        es_g = bool(df_t.loc[idx, "_gol"])
        if es_g:
            mapa = coords_adentro
            adentro = True
        else:
            if z_val in coords_afuera:
                mapa = coords_afuera
                adentro = False
            else:
                mapa = coords_adentro
                adentro = True

        if z_val in mapa:
            cx, cy, etq = mapa[z_val]
            registros.append({
                "Zona": etq,
                "cx": cx,
                "cy": cy,
                "adentro": adentro,
                "xg": float(df_t.loc[idx, "_xg"]),
                "gol": int(es_g),
            })

    if not registros:
        return

    df_z = pd.DataFrame(registros)
    grp = df_z.groupby(["Zona", "cx", "cy", "adentro"], as_index=False).agg(
        Remates=("xg", "count"),
        Goles=("gol", "sum"),
        xG=("xg", "sum"),
    )
    tot_rem = max(1, len(df_t))
    grp["Pct"] = grp["Remates"] / tot_rem * 100.0
    grp["Conv"] = np.where(grp["Remates"] > 0, grp["Goles"] / grp["Remates"] * 100.0, 0.0)

    # Etiqueta directa en la burbuja: Remates arriba + Goles (% efectividad) abajo si hubo goles
    etiquetas_burbuja = []
    for _, r in grp.iterrows():
        rem_i = int(r["Remates"])
        gol_i = int(r["Goles"])
        if gol_i > 0:
            etiquetas_burbuja.append(
                f"<b>{rem_i}</b><br><span style='font-size:9.5px; color:#6ee7b7;'>{gol_i}G ({r['Conv']:.0f}%)</span>"
            )
        else:
            etiquetas_burbuja.append(f"<b>{rem_i}</b>")
    grp["Label_Burbuja"] = etiquetas_burbuja

    fig = go.Figure()

    # Fondo y red del arco
    fig.add_shape(type="rect", x0=-3.66, y0=0, x1=3.66, y1=2.44, fillcolor="rgba(255,255,255,0.03)", line=dict(width=0))
    for gx in np.linspace(-3.0, 3.0, 7):
        fig.add_shape(type="line", x0=gx, y0=0, x1=gx, y1=2.44, line=dict(color="rgba(255,255,255,0.05)", width=1))
    for gy in [0.6, 1.2, 1.8]:
        fig.add_shape(type="line", x0=-3.66, y0=gy, x1=3.66, y1=gy, line=dict(color="rgba(255,255,255,0.05)", width=1))

    # Línea de fondo y postes blancos
    fig.add_shape(type="line", x0=-5.5, y0=0, x1=5.5, y1=0, line=dict(color="#4a4a52", width=2))
    fig.add_shape(type="line", x0=-3.66, y0=0, x1=-3.66, y1=2.44, line=dict(color="#ffffff", width=4))
    fig.add_shape(type="line", x0=3.66, y0=0, x1=3.66, y1=2.44, line=dict(color="#ffffff", width=4))
    fig.add_shape(type="line", x0=-3.72, y0=2.44, x1=3.72, y1=2.44, line=dict(color="#ffffff", width=4))

    max_rem = max(1, int(grp["Remates"].max()))
    base_size = np.where(grp["Goles"] > 0, 34, 22)
    sizes = base_size + (grp["Remates"] / max_rem) * 32

    fig.add_trace(go.Scatter(
        x=grp["cx"],
        y=grp["cy"],
        mode="markers+text",
        text=grp["Label_Burbuja"],
        textposition="middle center",
        textfont=dict(color="#ffffff", size=11, family="Oswald, sans-serif"),
        marker=dict(
            size=sizes,
            color=grp["Conv"],
            colorscale=[[0.0, "#23232a"], [0.01, "#7f1d1d"], [0.22, "#b91c1c"], [0.45, RED]],
            cmin=0,
            cmax=45,
            line=dict(color=np.where(grp["Goles"] > 0, "#ffffff", "#6b7280"), width=1.5),
            showscale=False,
        ),
        customdata=np.stack([grp["Zona"], grp["Remates"], grp["Pct"], grp["Goles"], grp["Conv"], grp["xG"]], axis=-1),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Remates: %{customdata[1]} (%{customdata[2]:.1f}% del total)<br>"
            "Goles: %{customdata[3]} (Efectividad: %{customdata[4]:.1f}%)<br>"
            "xG acumulado: %{customdata[5]:.2f}<extra></extra>"
        ),
    ))

    tot_goles_arco = int(grp["Goles"].sum())
    tot_al_arco = int(grp[grp["adentro"]]["Remates"].sum())
    n_bloq = int((z_series == "blocked").sum())
    sub_resumen = f" · {tot_goles_arco} goles en {tot_al_arco} tiros al arco"
    if n_bloq > 0:
        sub_resumen += f" (+{n_bloq} bloqueados)"

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(
            text=f"{titulo}<span style='font-size:11px; color:#8b8b95; font-weight:400;'>{sub_resumen}</span>",
            font=dict(size=13, color="#ececf0"),
            x=0.01,
        ),
        height=350,
        xaxis=dict(range=[-5.6, 5.6], visible=False, fixedrange=True),
        yaxis=dict(range=[-0.25, 3.85], visible=False, fixedrange=True),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def _render_pelota_parada_liga(df: pd.DataFrame, df_tiros: pd.DataFrame, df_jug: pd.DataFrame):
    tiros_ref = df_tiros if (df_tiros is not None and not df_tiros.empty) else _cargar_tiros_fallback()
    t_enr = _enriquecer_tiros_con_rival(tiros_ref, df, df_jug=df_jug)

    if t_enr.empty or "situacion" not in t_enr.columns:
        st.info("No hay datos de pelota parada disponibles para el período seleccionado.")
        return

    c_opt1, c_opt2 = st.columns([1.6, 2.4])
    with c_opt1:
        incluir_penales = st.checkbox(
            "Incluir penales en Pelota Parada",
            value=False,
            key="abp_incluir_penales",
            help="Desactivalo para medir únicamente laboratorio y juego aéreo (córners, tiros libres y laterales al área).",
        )
    with c_opt2:
        club_foco = st.selectbox(
            "Analizar especialistas y arco de un club (o toda la Liga)",
            ["Toda la Liga"] + sorted(df["equipo"].dropna().unique().tolist()),
            key="abp_club_foco",
        )

    set_abp = SITUACIONES_ABP if incluir_penales else SITUACIONES_ABP_SIN_PENAL
    t_enr["es_abp"] = t_enr["_sit_low"].isin(set_abp)

    # ── KPIs Globales de Pelota Parada en el Torneo ──
    t_abp = t_enr[t_enr["es_abp"]].copy()
    if "fecha_dt" in t_abp.columns:
        t_abp = t_abp.sort_values(["fecha_dt", "match_id"])

    tot_goles_torneo = int(t_enr["_gol"].sum())
    goles_abp_torneo = int(t_abp["_gol"].sum())
    pct_goles_abp = (goles_abp_torneo / tot_goles_torneo * 100.0) if tot_goles_torneo > 0 else 0.0
    xg_abp_torneo = float(t_abp["_xg"].sum())
    tot_xg_torneo = float(t_enr["_xg"].sum())
    pct_xg_abp = (xg_abp_torneo / tot_xg_torneo * 100.0) if tot_xg_torneo > 0 else 0.0

    via_top = "-"
    if not t_abp.empty:
        t_abp["Via"] = t_abp["_sit_low"].map(TRADUCCION_SITUACION).fillna("Pelota parada")
        g_via = t_abp.groupby("Via", as_index=False).agg(Goles=("_gol", "sum"), Remates=("_xg", "count")).sort_values(["Goles", "Remates"], ascending=False)
        if not g_via.empty:
            via_top = f"{g_via.iloc[0]['Via']} ({int(g_via.iloc[0]['Goles'])} goles)"

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Goles de Pelota Parada</div><div class="kpi-value" style="color:{RED}">{goles_abp_torneo}</div><div class="kpi-sub">{pct_goles_abp:.1f}% de los {tot_goles_torneo} goles del torneo</div></div>
        <div class="kpi-card"><div class="kpi-label">xG Generado en ABP</div><div class="kpi-value">{xg_abp_torneo:.1f}</div><div class="kpi-sub">{pct_xg_abp:.1f}% del xG total generado</div></div>
        <div class="kpi-card"><div class="kpi-label">Remates de Pelota Parada</div><div class="kpi-value">{len(t_abp):,}</div><div class="kpi-sub">Conversión: {(goles_abp_torneo / max(1, len(t_abp)) * 100):.1f}% de efectividad</div></div>
        <div class="kpi-card"><div class="kpi-label">Vía Más Letal</div><div class="kpi-value" style="font-size:1.55rem; color:#cfb45e">{via_top}</div><div class="kpi-sub">Córners, tiros libres y laterales</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Ranking de los 30 Clubes: Balance ABP a Favor vs ABP en Contra ──
    st.markdown('<div class="section-header">🏆 Balance de Pelota Parada por Club (A Favor vs En Contra)</div>', unsafe_allow_html=True)

    pj_club = df.groupby("equipo", as_index=False)["match_id"].count().rename(columns={"equipo": "Equipo", "match_id": "PJ"})

    tot_eq = t_enr.groupby("equipo", as_index=False).agg(
        Goles_Tot=("_gol", "sum"),
        xG_Tot=("_xg", "sum"),
    ).rename(columns={"equipo": "Equipo"})

    fav_eq = t_abp.groupby("equipo", as_index=False).agg(
        Rem_Fav=("_xg", "count"),
        Goles_Fav=("_gol", "sum"),
        xG_Fav=("_xg", "sum"),
    ).rename(columns={"equipo": "Equipo"})

    con_eq = t_abp.dropna(subset=["rival"]).groupby("rival", as_index=False).agg(
        Rem_Con=("_xg", "count"),
        Goles_Con=("_gol", "sum"),
        xG_Con=("_xg", "sum"),
    ).rename(columns={"rival": "Equipo"})

    bal = (
        pj_club.merge(tot_eq, on="Equipo", how="left")
        .merge(fav_eq, on="Equipo", how="left")
        .merge(con_eq, on="Equipo", how="left")
        .fillna(0)
    )
    bal["Dif_Goles_ABP"] = (bal["Goles_Fav"] - bal["Goles_Con"]).astype(int)
    bal["Dif_xG_ABP"] = bal["xG_Fav"] - bal["xG_Con"]
    bal["Pct_xG_ABP"] = np.where(bal["xG_Tot"] > 0, bal["xG_Fav"] / bal["xG_Tot"] * 100.0, 0.0)
    bal["xG_Fav_pj"] = np.where(bal["PJ"] > 0, bal["xG_Fav"] / bal["PJ"], 0.0)
    bal["xG_Con_pj"] = np.where(bal["PJ"] > 0, bal["xG_Con"] / bal["PJ"], 0.0)

    bal = bal.sort_values(["Dif_Goles_ABP", "Dif_xG_ABP", "Goles_Fav"], ascending=[False, False, False]).reset_index(drop=True)
    bal.insert(0, "#", bal.index + 1)

    for col_i in ["PJ", "Rem_Fav", "Goles_Fav", "Rem_Con", "Goles_Con", "Dif_Goles_ABP"]:
        bal[col_i] = bal[col_i].astype(int)

    tabla_abp = bal[[
        "#", "Equipo", "PJ",
        "Goles_Fav", "xG_Fav", "xG_Fav_pj", "Rem_Fav", "Pct_xG_ABP",
        "Goles_Con", "xG_Con", "xG_Con_pj",
        "Dif_Goles_ABP", "Dif_xG_ABP",
    ]].rename(columns={
        "Goles_Fav": "GF ABP",
        "xG_Fav": "xG Fav",
        "xG_Fav_pj": "xG Fav/pj",
        "Rem_Fav": "Rem. Fav",
        "Pct_xG_ABP": "% xG en ABP",
        "Goles_Con": "GC ABP",
        "xG_Con": "xG Con",
        "xG_Con_pj": "xG Con/pj",
        "Dif_Goles_ABP": "Dif. Gol ABP",
        "Dif_xG_ABP": "Dif. xG ABP",
    })
    tabla_abp = agregar_columna_escudo(tabla_abp, col_equipo="Equipo")

    st.dataframe(
        tabla_abp.style.format({
            "xG Fav": "{:.2f}",
            "xG Fav/pj": "{:.2f}",
            "% xG en ABP": "{:.1f}%",
            "xG Con": "{:.2f}",
            "xG Con/pj": "{:.2f}",
            "Dif. Gol ABP": "{:+d}",
            "Dif. xG ABP": "{:+.2f}",
        })
        .set_properties(subset=["#"], **{"color": RED, "font-weight": "bold"})
        .set_properties(subset=["Equipo"], **{"font-weight": "bold"})
        .set_properties(subset=["Dif. Gol ABP", "Dif. xG ABP"], **{"color": "#10b981", "font-weight": "bold"}),
        column_config={"Escudo": config_columna_escudo("")},
        hide_index=True,
        width="stretch",
        height=min(620, (len(tabla_abp) * 35) + 42),
    )

    # ── Mapa de Peligro ABP: xG a Favor vs xG en Contra en Pelota Parada ──
    st.markdown('<div class="section-header">📡 Mapa de Pelota Parada (xG Generado vs xG Sufrido por Partido)</div>', unsafe_allow_html=True)
    fig_abp = go.Figure(go.Scatter(
        x=bal["xG_Fav_pj"],
        y=bal["xG_Con_pj"],
        mode="markers+text",
        text=bal["Equipo"],
        textposition="top center",
        marker=dict(size=12, color=RED, line=dict(width=1.5, color="#0a0a0c")),
        textfont=dict(size=10.5, color="#d4d4da"),
        customdata=np.stack([bal["Goles_Fav"], bal["Goles_Con"], bal["Dif_xG_ABP"]], axis=-1),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "xG ABP a favor/pj: %{x:.2f}<br>"
            "xG ABP en contra/pj: %{y:.2f}<br>"
            "Goles ABP: %{customdata[0]} a favor · %{customdata[1]} en contra<extra></extra>"
        ),
    ))
    fig_abp.add_vline(x=bal["xG_Fav_pj"].mean(), line=dict(color=GRAY, dash="dash", width=1))
    fig_abp.add_hline(y=bal["xG_Con_pj"].mean(), line=dict(color=GRAY, dash="dash", width=1))
    fig_abp.update_layout(
        **PLOT_LAYOUT,
        height=440,
        xaxis_title="xG de Pelota Parada a Favor / PJ (más a la derecha = más peligroso)",
        yaxis_title="xG de Pelota Parada en Contra / PJ (más arriba = defiende mejor)",
    )
    _estilizar_ejes(fig_abp, grid_x=True, grid_y=True)
    fig_abp.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_abp, width="stretch")

    # ── Desglose exclusivo de Pelota Parada + Rematadores + Ejecutantes/Asistidores + Arco ──
    titulo_foco = "la Liga" if club_foco == "Toda la Liga" else club_foco
    st.markdown(f'<div class="section-header">🎯 Especialistas, Ejecutantes y Zonas del Arco ({titulo_foco})</div>', unsafe_allow_html=True)

    t_foco_abp = t_abp if club_foco == "Toda la Liga" else t_abp[t_abp["equipo"] == club_foco].copy()

    c_top1, c_top2 = st.columns([1.05, 1.2])
    with c_top1:
        st.caption(f"DESGLOSE POR VÍA DE PELOTA PARADA · {titulo_foco.upper()}")
        if not t_foco_abp.empty:
            t_foco_abp["Vía ABP"] = (
                t_foco_abp["_sit_low"].map(TRADUCCION_SITUACION)
                .fillna("Pelota parada")
            )
            df_via = (
                t_foco_abp.groupby("Vía ABP", as_index=False)
                .agg(
                    Remates=("_xg", "count"),
                    Goles=("_gol", "sum"),
                    xG=("_xg", "sum"),
                    xGOT=("_xgot", "sum"),
                )
                .sort_values("xG", ascending=False)
            )
            tot_xg_abp_f = max(0.001, float(df_via["xG"].sum()))
            df_via["% del xG ABP"] = df_via["xG"] / tot_xg_abp_f * 100.0
            df_via["Goles"] = df_via["Goles"].astype(int)
            st.dataframe(
                df_via.style.format({"xG": "{:.2f}", "xGOT": "{:.2f}", "% del xG ABP": "{:.1f}%"})
                .set_properties(subset=["Vía ABP"], **{"font-weight": "bold"})
                .set_properties(subset=["Goles"], **{"color": RED, "font-weight": "bold"}),
                hide_index=True,
                width="stretch",
            )

        if not t_foco_abp.empty and "parte_cuerpo" in t_foco_abp.columns:
            st.caption(f"CÓMO DEFINEN EN PELOTA PARADA · {titulo_foco.upper()}")
            t_foco_abp["Perfil"] = (
                t_foco_abp["parte_cuerpo"].astype(str).str.lower()
                .map(TRADUCCION_CUERPO)
                .fillna("Otro")
            )
            df_perf_abp = (
                t_foco_abp.groupby("Perfil", as_index=False)
                .agg(Remates=("_xg", "count"), Goles=("_gol", "sum"), xG=("_xg", "sum"))
                .sort_values("Remates", ascending=False)
            )
            df_perf_abp["Goles"] = df_perf_abp["Goles"].astype(int)
            st.dataframe(
                df_perf_abp.style.format({"xG": "{:.2f}"}),
                hide_index=True,
                width="stretch",
            )

    with c_top2:
        st.caption(f"DESTINO EN EL ARCO · PELOTA PARADA ({titulo_foco.upper()})")
        _render_grafico_arco_zonas(
            t_foco_abp,
            titulo=f"Remates de ABP · {titulo_foco}",
        )

    # Fila 2: Rematadores / Cabeceadores vs Ejecutantes / Asistidores
    c_esp1, c_esp2 = st.columns(2)

    with c_esp1:
        st.caption(f"⚽ REMATADORES Y CABECEADORES EN ABP · {titulo_foco.upper()}")
        if not t_foco_abp.empty and "jugador" in t_foco_abp.columns:
            esp = (
                t_foco_abp.groupby("_pid", as_index=False)
                .agg(
                    Jugador=("jugador", "last"),
                    Club=("equipo", _formatear_clubs_serie),
                    Club_Escudo=("equipo", "last"),
                    Remates=("_xg", "count"),
                    Goles=("_gol", "sum"),
                    xG=("_xg", "sum"),
                    Cabeza=("parte_cuerpo", lambda s: int((s.astype(str).str.lower() == "head").sum())),
                )
                .sort_values(["Goles", "xG", "Remates"], ascending=[False, False, False])
                .head(10)
            )
            esp["Goles"] = esp["Goles"].astype(int)
            esp_con_esc = agregar_columna_escudo(esp, col_equipo="Club_Escudo")
            cols_esp = ["Jugador", "Club", "Remates", "Goles", "xG", "Cabeza"]
            if "Escudo" in esp_con_esc.columns:
                cols_esp.insert(1, "Escudo")
            esp_show = esp_con_esc[cols_esp].copy()

            st.dataframe(
                esp_show.style.format({"xG": "{:.2f}"})
                .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
                .set_properties(subset=["Goles"], **{"color": RED, "font-weight": "bold"}),
                column_config={"Escudo": config_columna_escudo("")},
                hide_index=True,
                width="stretch",
            )

    with c_esp2:
        st.caption(f"🎯 LANZADORES Y ASISTIDORES EN ABP · {titulo_foco.upper()}")
        df_lanz = _calcular_lanzadores_abp(t_abp, df_jug, club_foco=club_foco)
        if not df_lanz.empty:
            df_lanz_top = df_lanz.head(10).copy()
            df_lanz_con_esc = agregar_columna_escudo(df_lanz_top, col_equipo="Club_Escudo")
            df_lanz_ren = df_lanz_con_esc.rename(columns={
                "Asist_ABP": "Asist. ABP",
                "Centros_OK": "Centros OK",
                "Pct_Centros": "% Centros",
                "Pases_Clave": "P. Clave",
            })
            cols_lanz = ["Jugador", "Club", "Asist. ABP", "Centros OK", "% Centros", "P. Clave"]
            if "Escudo" in df_lanz_ren.columns:
                cols_lanz.insert(1, "Escudo")
            df_lanz_show = df_lanz_ren[cols_lanz].copy()

            st.dataframe(
                df_lanz_show.style.format({"% Centros": "{:.1f}%"})
                .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
                .set_properties(subset=["Asist. ABP"], **{"color": "#cfb45e", "font-weight": "bold"}),
                column_config={"Escudo": config_columna_escudo("")},
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Sin registros destacados de lanzadores para este filtro.")


def _resumen_goles_asistencias(mid, equipo: str, df_jug: pd.DataFrame, df_tiros: pd.DataFrame) -> tuple[str, str]:
    """Devuelve dos strings formateados: (goleadores_txt, asistidores_txt) para un equipo en un partido."""
    jug_m = df_jug[(df_jug["match_id"] == mid) & (df_jug["equipo"] == equipo)].copy() if not df_jug.empty else pd.DataFrame()

    mins_por_jug: dict[str, list[str]] = {}
    if not df_tiros.empty and "match_id" in df_tiros.columns:
        t_m = df_tiros[df_tiros["match_id"] == mid].copy()
        if "equipo" in t_m.columns:
            t_m = t_m[t_m["equipo"] == equipo]
        col_j_t = next((c for c in ["jugador", "player", "player_name"] if c in t_m.columns), None)
        if col_j_t and not t_m.empty:
            es_gol = (
                (t_m["es_gol"].fillna(0).astype(int) == 1)
                if "es_gol" in t_m.columns
                else (t_m["resultado"].astype(str).str.lower() == "goal" if "resultado" in t_m.columns else pd.Series(False, index=t_m.index))
            )
            goles_t = t_m[es_gol].copy()
            if not goles_t.empty:
                if "minuto" in goles_t.columns:
                    goles_t["_min_num"] = pd.to_numeric(goles_t["minuto"], errors="coerce")
                    goles_t = goles_t.sort_values("_min_num")
                for _, r in goles_t.iterrows():
                    nom = str(r[col_j_t])
                    m_txt = f"{int(r['_min_num'])}'" if pd.notna(r.get("_min_num")) else ""
                    mins_por_jug.setdefault(nom, []).append(m_txt)

    goleadores_lista = []
    vistos = set()
    for nom, lista_m in mins_por_jug.items():
        vistos.add(nom)
        mins_limpios = [m for m in lista_m if m]
        if mins_limpios:
            goleadores_lista.append(f"{nom} ({', '.join(mins_limpios)})")
        elif len(lista_m) > 1:
            goleadores_lista.append(f"{nom} (x{len(lista_m)})")
        else:
            goleadores_lista.append(nom)

    if not jug_m.empty and "goals" in jug_m.columns:
        g_df = jug_m[jug_m["goals"].fillna(0) > 0].sort_values("goals", ascending=False)
        for _, r in g_df.iterrows():
            nom = str(r["jugador"])
            if nom in vistos:
                continue
            cant = int(round(r["goals"]))
            goleadores_lista.append(f"{nom} (x{cant})" if cant > 1 else nom)

    asist_lista = []
    if not jug_m.empty and "goalAssist" in jug_m.columns:
        a_df = jug_m[jug_m["goalAssist"].fillna(0) > 0].sort_values(["goalAssist", "rating"], ascending=[False, False])
        for _, r in a_df.iterrows():
            nom = str(r["jugador"])
            cant = int(round(r["goalAssist"]))
            asist_lista.append(f"{nom} (x{cant})" if cant > 1 else nom)

    goles_txt = " · ".join(goleadores_lista)
    asist_txt = " · ".join(asist_lista)
    return goles_txt, asist_txt


def _generar_texto_resumen_partido(
    fila_m: pd.Series,
    row_l: pd.Series,
    row_v: pd.Series,
    mid,
    df_jug: pd.DataFrame,
    goles_l_txt: str,
    goles_v_txt: str,
    asist_l_txt: str,
    asist_v_txt: str,
    tiene_xg: bool,
) -> str:
    nom_loc = fila_m["local"]
    nom_vis = fila_m["visitante"]
    gl = int(row_l["goles_favor"])
    gv = int(row_v["goles_favor"])

    lineas = [
        f"⚽ {nom_loc} {gl} - {gv} {nom_vis}",
        f"🏆 {fila_m['torneo']} · {fila_m['Instancia_Txt']} ({fila_m['fecha']})",
        "",
    ]

    if goles_l_txt:
        lineas.append(f"Goles {nom_loc}: {goles_l_txt}")
    if asist_l_txt:
        lineas.append(f"Asist. {nom_loc}: {asist_l_txt}")
    if goles_v_txt:
        lineas.append(f"Goles {nom_vis}: {goles_v_txt}")
    if asist_v_txt:
        lineas.append(f"Asist. {nom_vis}: {asist_v_txt}")
    if goles_l_txt or goles_v_txt:
        lineas.append("")

    if tiene_xg:
        lineas.append(f"📊 xG: {float(row_l['expected_goals']):.2f} - {float(row_v['expected_goals']):.2f}")
    lineas.append(f"🎯 Tiros (al arco): {int(row_l['total_shots_on_goal'])} ({int(row_l['shots_on_goal'])}) - {int(row_v['total_shots_on_goal'])} ({int(row_v['shots_on_goal'])})")
    lineas.append(f"🔄 Posesión: {float(row_l['ball_possession']):.1f}% - {float(row_v['ball_possession']):.1f}%")

    if not df_jug.empty:
        jm = df_jug[(df_jug["match_id"] == mid) & (df_jug["minutesPlayed"].fillna(0) > 0)].copy()
        jm["rating_num"] = pd.to_numeric(jm["rating"], errors="coerce")
        jm = jm.dropna(subset=["rating_num"]).sort_values(["rating_num", "minutesPlayed"], ascending=[False, False])
        if not jm.empty:
            top_fig = jm.iloc[0]
            lineas.append(f"⭐ Figura del partido: {top_fig['jugador']} ({top_fig['equipo']}) — Nota {top_fig['rating_num']:.2f}")

    lineas.append("")
    lineas.append("📲 Datos vía Enciclo LPF · enciclolpf.streamlit.app")
    return "\n".join(lineas)


def _render_plantel_partido(mid, equipo: str, df_jug: pd.DataFrame, tiene_xg: bool, expandir_todo: bool = False):
    sub = df_jug[(df_jug["match_id"] == mid) & (df_jug["equipo"] == equipo)].copy()
    sub = sub[sub["minutesPlayed"].fillna(0) > 0].copy()

    form_txt = ""
    if "formacion" in sub.columns and sub["formacion"].dropna().any():
        form_txt = f" · Esquema {sub['formacion'].dropna().iloc[0]}"

    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:10px; margin:14px 0 8px 0;">
        {img_escudo_html(equipo, 30)}
        <div style="font-family:'Oswald',sans-serif; font-size:1.25rem; color:#ffffff; letter-spacing:0.6px;">
            {equipo.upper()}<span style="font-family:'Manrope',sans-serif; font-size:0.82rem; color:#8b8b95; font-weight:600;">{form_txt}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if sub.empty:
        st.caption("Sin datos individuales de jugadores para este partido.")
        return

    sub["_es_sup"] = sub["suplente"].fillna(True).astype(bool)
    sub = sub.sort_values(["_es_sup", "minutesPlayed", "rating"], ascending=[True, False, False]).reset_index(drop=True)

    pos_raw = sub["posicion_desc"].fillna("-") if "posicion_desc" in sub.columns else pd.Series("-", index=sub.index)
    pos_corta = pos_raw.map(POS_ABR).fillna(pos_raw.astype(str).str[:3].str.upper())
    rol_txt = np.where(sub["_es_sup"], "SUP · " + pos_corta, "TIT · " + pos_corta)

    def _col_int(col):
        return sub[col].fillna(0).round(0).astype(int) if col in sub.columns else pd.Series(0, index=sub.index)

    def _col_flt(col):
        return pd.to_numeric(sub[col], errors="coerce").fillna(0.0) if col in sub.columns else pd.Series(0.0, index=sub.index)

    tiros_tot = (
        sub["totalShots"].fillna(0).round(0).astype(int)
        if ("totalShots" in sub.columns and sub["totalShots"].notna().any())
        else (_col_int("onTargetScoringAttempt") + _col_int("shotOffTarget") + _col_int("blockedScoringAttempt"))
    )

    pases_ok = _col_int("accuratePass")
    pases_tot = _col_int("totalPass")
    reg_ok = _col_int("wonContest")
    reg_tot = _col_int("totalContest")
    duel_ok = _col_int("duelWon")
    duel_tot = duel_ok + _col_int("duelLost")
    aer_ok = _col_int("aerialWon")
    aer_tot = aer_ok + _col_int("aerialLost")

    nota_num = pd.to_numeric(sub["rating"], errors="coerce")
    nota_str = nota_num.map(lambda x: f"{x:.2f}" if pd.notna(x) else "-")

    data = {
        "Rol": rol_txt,
        "Jugador": sub["jugador"],
        "Min'": _col_int("minutesPlayed"),
        "Nota": nota_str,
        "Goles": _col_int("goals"),
        "Asist.": _col_int("goalAssist"),
    }
    if tiene_xg:
        data["xG"] = _col_flt("expectedGoals")
        data["xGOT"] = _col_flt("expectedGoalsOnTarget")
        data["xA"] = _col_flt("expectedAssists")

    data["Tiros"] = tiros_tot
    data["Al Arco"] = _col_int("onTargetScoringAttempt")
    data["Oc. Fall."] = _col_int("bigChanceMissed")
    data["P. Clave"] = _col_int("keyPass")
    data["Oc. Cread."] = _col_int("bigChanceCreated")
    data["Pases"] = [f"{ok}/{tot}" for ok, tot in zip(pases_ok, pases_tot)]
    data["Regates"] = [f"{ok}/{tot}" for ok, tot in zip(reg_ok, reg_tot)]
    data["Quites"] = _col_int("wonTackle")
    data["Intercep."] = _col_int("interceptionWon")
    data["Recup."] = _col_int("ballRecovery")
    data["Despejes"] = _col_int("totalClearance")
    data["Duelos"] = [f"{ok}/{tot}" for ok, tot in zip(duel_ok, duel_tot)]
    data["Aéreos"] = [f"{ok}/{tot}" for ok, tot in zip(aer_ok, aer_tot)]
    data["Pérdidas"] = _col_int("possessionLostCtrl")
    data["Atajadas"] = _col_int("saves")

    df_pl = pd.DataFrame(data)
    fmt = {}
    for c_dec in ["xG", "xGOT", "xA"]:
        if c_dec in df_pl.columns:
            fmt[c_dec] = "{:.2f}"

    alto_tabla = (len(df_pl) * 35) + 42 if expandir_todo else min(460, (len(df_pl) * 35) + 42)

    st.dataframe(
        df_pl.style.format(fmt)
        .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
        .set_properties(subset=["Nota"], **{"color": "#cfb45e", "font-weight": "bold"})
        .set_properties(subset=["Rol"], **{"color": "#8b8b95", "font-size": "0.8rem"}),
        hide_index=True,
        width="stretch",
        height=alto_tabla,
    )

    jugs_plantel = list(dict.fromkeys(sub["jugador"].dropna().tolist()))
    if jugs_plantel:
        c_js, c_jb = st.columns([3.5, 1])
        with c_js:
            jug_ir = st.selectbox(
                f"Ver ficha de jugador de {equipo}",
                jugs_plantel,
                key=f"busc_jug_sel_{mid}_{equipo}",
                label_visibility="collapsed",
            )
        with c_jb:
            st.button(
                "🏃 Ficha Jugador",
                key=f"busc_jug_btn_{mid}_{equipo}",
                width="stretch",
                on_click=_ir_a_ficha_jugador_desde_club,
                args=(jug_ir,),
            )


def render_equipos(df_eq: pd.DataFrame, df_jug: pd.DataFrame, df_tiros: pd.DataFrame, periodo: str = "Temporada Completa"):
    if df_eq.empty:
        st.warning("No hay datos de equipos para el período seleccionado.")
        return

    df = _preparar_equipos(df_eq)
    equipos_lista = sorted(df["equipo"].dropna().unique())
    solo_clausura = df["expected_goals"].fillna(0).sum() > 0

    opciones_nav = [
        "📊 Tablas de Liga",
        "🔎 Ficha de Club",
        "⚔️ Comparador",
        "🔍 Buscador de Partidos",
    ]
    if solo_clausura:
        opciones_nav.insert(3, "⚽ Pelota Parada (ABP)")

    if st.session_state.get("eq_subvista_nav") not in opciones_nav:
        st.session_state["eq_subvista_nav"] = opciones_nav[0]

    sub_eq = st.radio(
        "Vista de clubes",
        options=opciones_nav,
        horizontal=True,
        label_visibility="collapsed",
        key="eq_subvista_nav",
    )

    # =========================================================================
    # VISTA 1: TABLAS DE LIGA
    # =========================================================================
    if sub_eq == "📊 Tablas de Liga":
        c1, c2 = st.columns([2, 2])
        with c1:
            cond_liga = st.radio("Condición", ["General", "Local", "Visitante"], horizontal=True, key="eq_cond_liga")
        with c2:
            modo_liga = st.radio("Valores", ["Promedio por Partido", "Totales Acumulados"], horizontal=True, key="eq_modo_liga")

        d_l = df if cond_liga == "General" else df[df["condicion"].str.capitalize() == cond_liga]
        es_prom = modo_liga == "Promedio por Partido"
        agg_fn = "mean" if es_prom else "sum"

        if solo_clausura:
            resumen = d_l.groupby("equipo", as_index=False).agg(
                PJ=("match_id", "count"),
                PTS=("puntos", "sum"),
                GF=("goles_favor", agg_fn),
                GC=("goles_contra", agg_fn),
                xG=("expected_goals", agg_fn),
                xGA=("expected_goals_contra", agg_fn),
                Pos=("ball_possession", "mean"),
                Tiros=("total_shots_on_goal", agg_fn),
                Al_Arco=("shots_on_goal", agg_fn),
                Oc_Claras=("big_chance_created", agg_fn),
                Toques_Area=("touches_in_opp_box", agg_fn),
                Pases_Pct=("pct_pases", "mean"),
                Duelos_Pct=("duel_won_percent", "mean"),
            )
            resumen = resumen.sort_values(["PTS", "GF"], ascending=[False, False]).reset_index(drop=True)
            resumen.insert(0, "#", resumen.index + 1)
            resumen = resumen.rename(columns={
                "equipo": "Equipo", "Pos": "Pos %", "Al_Arco": "Al Arco",
                "Oc_Claras": "Oc. Claras", "Toques_Area": "Toques Área",
                "Pases_Pct": "Pases %", "Duelos_Pct": "Duelos %",
            })

            fmt = {"xG": "{:.2f}", "xGA": "{:.2f}", "Pos %": "{:.1f}%", "Pases %": "{:.1f}%", "Duelos %": "{:.1f}%"}
            if es_prom:
                fmt.update({"GF": "{:.2f}", "GC": "{:.2f}", "Tiros": "{:.1f}", "Al Arco": "{:.1f}", "Oc. Claras": "{:.1f}", "Toques Área": "{:.1f}"})
            else:
                for col_int in ["GF", "GC", "Tiros", "Al Arco", "Oc. Claras", "Toques Área"]:
                    resumen[col_int] = resumen[col_int].fillna(0).round(0).astype(int)

            metricas_practicas = ["xG", "xGA", "GF", "GC", "Pos %", "Tiros", "Al Arco", "Oc. Claras", "Toques Área", "Pases %", "Duelos %"]
            def_x, def_y = "xG", "xGA"
        else:
            resumen = d_l.groupby("equipo", as_index=False).agg(
                PJ=("match_id", "count"),
                PTS=("puntos", "sum"),
                GF=("goles_favor", agg_fn),
                GC=("goles_contra", agg_fn),
                DG=("diferencia_gol", "sum"),
                Pos=("ball_possession", "mean"),
                Tiros=("total_shots_on_goal", agg_fn),
                Al_Arco=("shots_on_goal", agg_fn),
                Corners=("corner_kicks", agg_fn),
                Atajadas=("goalkeeper_saves", agg_fn),
            )
            resumen = resumen.sort_values(["PTS", "DG", "GF"], ascending=[False, False, False]).reset_index(drop=True)
            resumen.insert(0, "#", resumen.index + 1)
            resumen["Efec %"] = (resumen["PTS"] / (resumen["PJ"] * 3) * 100).round(1)
            resumen = resumen.rename(columns={
                "equipo": "Equipo", "Pos": "Pos %", "Al_Arco": "Al Arco", "Corners": "Córners",
            })
            cols_ord = ["#", "Equipo", "PJ", "PTS", "Efec %", "GF", "GC", "DG", "Pos %", "Tiros", "Al Arco", "Córners", "Atajadas"]
            resumen = resumen[cols_ord]

            fmt = {"Efec %": "{:.1f}%", "Pos %": "{:.1f}%"}
            if es_prom:
                fmt.update({"GF": "{:.2f}", "GC": "{:.2f}", "Tiros": "{:.1f}", "Al Arco": "{:.1f}", "Córners": "{:.1f}", "Atajadas": "{:.1f}"})
            else:
                for col_int in ["GF", "GC", "Tiros", "Al Arco", "Córners", "Atajadas"]:
                    resumen[col_int] = resumen[col_int].fillna(0).round(0).astype(int)

            metricas_practicas = ["GF", "GC", "Pos %", "Tiros", "Al Arco", "Córners", "Atajadas", "Efec %"]
            def_x, def_y = "GF", "GC"

        c_ir_club, c_btn_club = st.columns([3.5, 1])
        with c_ir_club:
            club_ir_sel = st.selectbox(
                "Ir a la ficha de un club",
                resumen["Equipo"].tolist(),
                key="liga_ir_club_sel",
                label_visibility="collapsed",
            )
        with c_btn_club:
            st.button(
                "🔎 Ficha del Club",
                key="liga_ir_club_btn",
                width="stretch",
                on_click=_ir_a_ficha_club,
                args=(club_ir_sel,),
            )

        resumen_tbl = agregar_columna_escudo(resumen, col_equipo="Equipo")
        st.dataframe(
            resumen_tbl.style.format(fmt)
            .set_properties(subset=["#"], **{"color": RED, "font-weight": "bold"})
            .set_properties(subset=["Equipo"], **{"font-weight": "bold"})
            .set_properties(subset=["PTS"], **{"background-color": "#261217", "color": "#ffffff", "font-weight": "bold"}),
            column_config={"Escudo": config_columna_escudo("")},
            hide_index=True,
            width="stretch",
            height=(len(resumen_tbl) * 35) + 42,
        )

        st.markdown('<div class="section-header">Explorador Visual (Eje X vs Eje Y)</div>', unsafe_allow_html=True)
        cx, cy = st.columns(2)
        with cx:
            eje_x = st.selectbox("Eje Horizontal (X)", metricas_practicas, index=metricas_practicas.index(def_x))
        with cy:
            eje_y = st.selectbox("Eje Vertical (Y)", metricas_practicas, index=metricas_practicas.index(def_y))

        fig_exp = go.Figure(go.Scatter(
            x=resumen[eje_x],
            y=resumen[eje_y],
            mode="markers+text",
            text=resumen["Equipo"],
            textposition="top center",
            marker=dict(size=12, color=RED, line=dict(width=1.5, color="#0a0a0c")),
            textfont=dict(size=10.5, color="#d4d4da"),
        ))
        fig_exp.add_vline(x=resumen[eje_x].mean(), line=dict(color=GRAY, dash="dash", width=1))
        fig_exp.add_hline(y=resumen[eje_y].mean(), line=dict(color=GRAY, dash="dash", width=1))
        fig_exp.update_layout(**PLOT_LAYOUT, height=470, xaxis_title=eje_x, yaxis_title=eje_y)
        _estilizar_ejes(fig_exp, grid_x=True, grid_y=True)
        if eje_y in ["xGA", "GC"]:
            fig_exp.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_exp, width="stretch")

    # =========================================================================
    # VISTA 2: FICHA DE CLUB
    # =========================================================================
    elif sub_eq == "🔎 Ficha de Club":
        default_club = "River Plate" if "River Plate" in equipos_lista else equipos_lista[0]
        if st.session_state.get("eq_ficha_club_sel") not in equipos_lista:
            st.session_state["eq_ficha_club_sel"] = default_club

        col_sel_c, col_esc_c = st.columns([2.2, 1.8])
        with col_sel_c:
            club = st.selectbox(
                "Seleccioná un Club",
                equipos_lista,
                key="eq_ficha_club_sel",
            )
        with col_esc_c:
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:14px; padding-top:14px;">
                {img_escudo_html(club, 52)}
                <div>
                    <div style="font-family:'Oswald',sans-serif; font-size:1.75rem; color:#ffffff; line-height:1.05; letter-spacing:1px;">
                        {club.upper()}
                    </div>
                    <div style="font-size:0.78rem; color:#8b8b95;">{periodo}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        d_club = df[df["equipo"] == club].sort_values("fecha_dt").reset_index(drop=True)

        pj = len(d_club)
        pts = int(d_club["puntos"].sum())
        efec = (pts / (pj * 3) * 100) if pj > 0 else 0.0
        pos_pj = d_club["ball_possession"].mean()
        vallas = int(d_club["valla_invicta"].sum())

        if solo_clausura:
            xg_pj = d_club["expected_goals"].mean()
            xga_pj = d_club["expected_goals_contra"].mean()
            st.markdown(f"""
            <div class="kpi-grid">
                <div class="kpi-card"><div class="kpi-label">Partidos / Puntos</div><div class="kpi-value">{pj} PJ · <span style="color:#ED1A3B">{pts} PTS</span></div><div class="kpi-sub">Efectividad: {efec:.1f}%</div></div>
                <div class="kpi-card"><div class="kpi-label">xG Favor / Partido</div><div class="kpi-value">{xg_pj:.2f}</div><div class="kpi-sub">Goles reales/pj: {d_club['goles_favor'].mean():.2f}</div></div>
                <div class="kpi-card"><div class="kpi-label">xG Contra / Partido</div><div class="kpi-value">{xga_pj:.2f}</div><div class="kpi-sub">Goles recibidos/pj: {d_club['goles_contra'].mean():.2f}</div></div>
                <div class="kpi-card"><div class="kpi-label">Posesión Media</div><div class="kpi-value">{pos_pj:.1f}%</div><div class="kpi-sub">Precisión pases: {d_club['pct_pases'].mean():.1f}%</div></div>
                <div class="kpi-card"><div class="kpi-label">Vallas Invictas</div><div class="kpi-value">{vallas}</div><div class="kpi-sub">{(vallas/pj*100 if pj else 0):.0f}% de sus partidos</div></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            dg_tot = int(d_club["diferencia_gol"].sum())
            st.markdown(f"""
            <div class="kpi-grid">
                <div class="kpi-card"><div class="kpi-label">Partidos / Puntos</div><div class="kpi-value">{pj} PJ · <span style="color:#ED1A3B">{pts} PTS</span></div><div class="kpi-sub">Efectividad: {efec:.1f}%</div></div>
                <div class="kpi-card"><div class="kpi-label">Goles Favor / Partido</div><div class="kpi-value">{d_club['goles_favor'].mean():.2f}</div><div class="kpi-sub">Total: {int(d_club['goles_favor'].sum())} goles</div></div>
                <div class="kpi-card"><div class="kpi-label">Goles Contra / Partido</div><div class="kpi-value">{d_club['goles_contra'].mean():.2f}</div><div class="kpi-sub">Dif. de Gol: {dg_tot:+d}</div></div>
                <div class="kpi-card"><div class="kpi-label">Posesión Media</div><div class="kpi-value">{pos_pj:.1f}%</div><div class="kpi-sub">Tiros al arco/pj: {d_club['shots_on_goal'].mean():.1f}</div></div>
                <div class="kpi-card"><div class="kpi-label">Vallas Invictas</div><div class="kpi-value">{vallas}</div><div class="kpi-sub">{(vallas/pj*100 if pj else 0):.0f}% de sus partidos</div></div>
            </div>
            """, unsafe_allow_html=True)

        # ── Evolución Partido a Partido ──
        st.markdown('<div class="section-header">Evolución Partido a Partido</div>', unsafe_allow_html=True)
        multi_torneo = d_club["torneo"].nunique() > 1 if "torneo" in d_club.columns else False

        def _etiqueta_partido(r):
            pref = ""
            if multi_torneo:
                t_str = str(r.get("torneo", "")).lower()
                pref = "AP · " if "apertura" in t_str else ("CL · " if "clausura" in t_str else f"{str(r.get('torneo', ''))[:3].upper()} · ")
            inst = f"F{int(r['ronda_num'])}" if not bool(r.get("es_playoff", False)) else str(r.get("ronda_nombre", "PO"))
            return f"{pref}{inst} vs {str(r['rival'])[:12]}"

        d_club["Etiqueta_Partido"] = d_club.apply(_etiqueta_partido, axis=1)
        opciones_evo = (
            ["xG a Favor vs xG en Contra", "Goles a Favor vs Goles en Contra", "Posesión (%)"]
            if solo_clausura
            else ["Goles a Favor vs Goles en Contra", "Posesión (%)", "Tiros a Favor"]
        )
        modo_evo = st.radio("Métrica a seguir", opciones_evo, horizontal=True, key="evo_club_radio")

        fig_evo = go.Figure()
        if modo_evo == "xG a Favor vs xG en Contra":
            fig_evo.add_trace(go.Scatter(
                x=d_club["Etiqueta_Partido"], y=d_club["expected_goals"].round(2),
                name="xG a Favor", mode="lines+markers", line=dict(color=RED, width=3), marker=dict(size=8),
            ))
            fig_evo.add_trace(go.Scatter(
                x=d_club["Etiqueta_Partido"], y=d_club["expected_goals_contra"].round(2),
                name="xG en Contra", mode="lines+markers", line=dict(color="#6b7280", width=2, dash="dot"), marker=dict(size=7),
            ))
        elif modo_evo == "Goles a Favor vs Goles en Contra":
            fig_evo.add_trace(go.Bar(x=d_club["Etiqueta_Partido"], y=d_club["goles_favor"], name="Goles a Favor", marker_color=RED))
            fig_evo.add_trace(go.Bar(x=d_club["Etiqueta_Partido"], y=d_club["goles_contra"], name="Goles en Contra", marker_color="#4b5563"))
            fig_evo.update_layout(barmode="group")
        elif modo_evo == "Tiros a Favor":
            fig_evo.add_trace(go.Bar(
                x=d_club["Etiqueta_Partido"], y=d_club["total_shots_on_goal"],
                name="Tiros Totales", marker_color="#3f3f46",
            ))
            fig_evo.add_trace(go.Bar(
                x=d_club["Etiqueta_Partido"], y=d_club["shots_on_goal"],
                name="Tiros al Arco", marker_color=RED,
            ))
            fig_evo.update_layout(barmode="overlay")
        else:
            fig_evo.add_trace(go.Scatter(
                x=d_club["Etiqueta_Partido"], y=d_club["ball_possession"].round(1),
                name="Posesión %", mode="lines+markers", line=dict(color=RED, width=3), marker=dict(size=8),
                fill="tozeroy", fillcolor="rgba(237,26,59,0.10)",
            ))
            fig_evo.add_hline(y=50, line=dict(color=GRAY, dash="dash", width=1))

        fig_evo.update_layout(**PLOT_LAYOUT, height=340, legend=dict(orientation="h", y=1.12, x=0))
        _estilizar_ejes(fig_evo, grid_x=False, grid_y=True)
        fig_evo.update_xaxes(
            tickangle=-35,
            type="category",
            categoryorder="array",
            categoryarray=d_club["Etiqueta_Partido"].tolist(),
        )
        st.plotly_chart(fig_evo, width="stretch")

        # ── Esquemas Tácticos (+ Origen de Remates y Zonas de Peligro) ──
        jug_club = df_jug[(df_jug["equipo"] == club) & (df_jug["formacion"].notna())]
        if solo_clausura:
            col_esq, col_tiros = st.columns(2)
            with col_esq:
                st.markdown('<div class="section-header">Esquemas Tácticos Utilizados</div>', unsafe_allow_html=True)
                if not jug_club.empty:
                    form_partido = jug_club[["match_id", "formacion"]].drop_duplicates()
                    d_form = d_club.merge(form_partido, on="match_id", how="inner")
                    res_form = (
                        d_form.groupby("formacion", as_index=False)
                        .agg(PJ=("match_id", "count"), PTS=("puntos", "sum"), GF_pj=("goles_favor", "mean"), GC_pj=("goles_contra", "mean"), xG_pj=("expected_goals", "mean"), xGA_pj=("expected_goals_contra", "mean"))
                        .sort_values("PJ", ascending=False)
                    )
                    res_form["Efec %"] = (res_form["PTS"] / (res_form["PJ"] * 3) * 100).round(1)
                    res_form = res_form.rename(columns={"formacion": "Esquema", "GF_pj": "GF/pj", "GC_pj": "GC/pj", "xG_pj": "xG/pj", "xGA_pj": "xGA/pj"})
                    st.dataframe(
                        res_form.style.format({"Efec %": "{:.1f}%", "GF/pj": "{:.2f}", "GC/pj": "{:.2f}", "xG/pj": "{:.2f}", "xGA/pj": "{:.2f}"}),
                        hide_index=True, width="stretch",
                    )
                else:
                    st.info("Sin datos de formación disponibles.")

            with col_tiros:
                st.markdown('<div class="section-header">Origen de Remates y Goles</div>', unsafe_allow_html=True)
                tiros_ref = df_tiros if (df_tiros is not None and not df_tiros.empty) else _cargar_tiros_fallback()
                t_enr_club = _enriquecer_tiros_con_rival(tiros_ref, df, df_jug=df_jug)
                tiros_club = t_enr_club[t_enr_club["equipo"] == club].copy() if not t_enr_club.empty else pd.DataFrame()
                if not tiros_club.empty and "situacion" in tiros_club.columns:
                    tiros_club["Situación"] = (
                        tiros_club["_sit_low"]
                        .map(TRADUCCION_SITUACION).fillna(tiros_club["situacion"].astype(str).str.capitalize())
                    )
                    res_sit = (
                        tiros_club.groupby("Situación", as_index=False)
                        .agg(Remates=("_xg", "count"), Goles=("_gol", "sum"), xG=("_xg", "sum"), xGOT=("_xgot", "sum"))
                        .sort_values("Remates", ascending=False)
                    )
                    res_sit["Goles"] = res_sit["Goles"].astype(int)
                    st.dataframe(res_sit.style.format({"xG": "{:.2f}", "xGOT": "{:.2f}"}), hide_index=True, width="stretch")
                else:
                    st.info("Sin datos de remates individuales.")

            # Bloque visual de Zonas de Peligro y Pelota Parada del Club
            if not tiros_club.empty:
                st.markdown('<div class="section-header">🎯 Zonas de Peligro y Pelota Parada del Club</div>', unsafe_allow_html=True)
                cz1, cz2 = st.columns([1.15, 1.0])
                with cz1:
                    _render_grafico_arco_zonas(tiros_club, titulo=f"Dónde remata {club} (Todos los tiros)")
                with cz2:
                    abp_club = tiros_club[tiros_club["_sit_low"].isin(SITUACIONES_ABP)].copy()
                    abp_contra_club = t_enr_club[
                        (t_enr_club["rival"] == club) & (t_enr_club["_sit_low"].isin(SITUACIONES_ABP))
                    ].copy()

                    g_abp_f = int(abp_club["_gol"].sum())
                    xg_abp_f = float(abp_club["_xg"].sum())
                    g_abp_c = int(abp_contra_club["_gol"].sum())
                    xg_abp_c = float(abp_contra_club["_xg"].sum())

                    df_abp_res = pd.DataFrame([
                        {"Concepto": "Pelota Parada a Favor", "Remates": len(abp_club), "Goles": g_abp_f, "xG": xg_abp_f},
                        {"Concepto": "Pelota Parada en Contra", "Remates": len(abp_contra_club), "Goles": g_abp_c, "xG": xg_abp_c},
                    ])
                    st.dataframe(
                        df_abp_res.style.format({"xG": "{:.2f}"})
                        .set_properties(subset=["Concepto"], **{"font-weight": "bold"}),
                        hide_index=True,
                        width="stretch",
                    )

                    if not abp_club.empty and "jugador" in abp_club.columns:
                        st.caption("PRINCIPALES REMATADORES DE PELOTA PARADA")
                        top_abp_j = (
                            abp_club.groupby("_pid", as_index=False)
                            .agg(Jugador=("jugador", "last"), Remates=("_xg", "count"), Goles=("_gol", "sum"), xG=("_xg", "sum"))
                            .sort_values(["Goles", "xG", "Remates"], ascending=[False, False, False])
                            .head(5)[["Jugador", "Remates", "Goles", "xG"]]
                        )
                        top_abp_j["Goles"] = top_abp_j["Goles"].astype(int)
                        st.dataframe(
                            top_abp_j.style.format({"xG": "{:.2f}"}),
                            hide_index=True,
                            width="stretch",
                        )
        else:
            st.markdown('<div class="section-header">Esquemas Tácticos Utilizados</div>', unsafe_allow_html=True)
            if not jug_club.empty:
                form_partido = jug_club[["match_id", "formacion"]].drop_duplicates()
                d_form = d_club.merge(form_partido, on="match_id", how="inner")
                res_form = (
                    d_form.groupby("formacion", as_index=False)
                    .agg(PJ=("match_id", "count"), PTS=("puntos", "sum"), GF_pj=("goles_favor", "mean"), GC_pj=("goles_contra", "mean"))
                    .sort_values("PJ", ascending=False)
                )
                res_form["Efec %"] = (res_form["PTS"] / (res_form["PJ"] * 3) * 100).round(1)
                res_form = res_form.rename(columns={"formacion": "Esquema", "GF_pj": "GF/pj", "GC_pj": "GC/pj"})
                st.dataframe(
                    res_form.style.format({"Efec %": "{:.1f}%", "GF/pj": "{:.2f}", "GC/pj": "{:.2f}"}),
                    hide_index=True, width="stretch",
                )
            else:
                st.info("Sin datos de formación disponibles.")

        # ── Historial de Partidos + Conector al Buscador de Partidos ──
        st.markdown('<div class="section-header">Historial de Partidos</div>', unsafe_allow_html=True)
        hist = d_club.copy()
        hist["Instancia"] = hist.apply(
            lambda r: f"Fecha {int(r['ronda_num'])}" if not bool(r.get("es_playoff", False)) else str(r["ronda_nombre"]),
            axis=1,
        )
        hist["Resultado"] = hist["goles_favor"].astype(int).astype(str) + " - " + hist["goles_contra"].astype(int).astype(str)
        hist["Condición"] = hist["condicion"].str.capitalize()

        hist["Label_Buscador"] = (
            hist["torneo"].astype(str)
            + " · "
            + hist["Instancia"]
            + " | "
            + hist["local"]
            + " "
            + hist["goles_local"].astype(int).astype(str)
            + " - "
            + hist["goles_visitante"].astype(int).astype(str)
            + " "
            + hist["visitante"]
        )

        hist_rev = hist.iloc[::-1].reset_index(drop=True)
        if not hist_rev.empty:
            c_hs, c_hb = st.columns([3.5, 1])
            with c_hs:
                partido_ir_label = st.selectbox(
                    "Abrir resumen estadístico de un partido del historial",
                    hist_rev["Label_Buscador"].tolist(),
                    key=f"ficha_club_ir_partido_{club}",
                    label_visibility="collapsed",
                )
            with c_hb:
                st.button(
                    "🔍 Ver Partido",
                    key=f"ficha_club_ir_partido_btn_{club}",
                    width="stretch",
                    on_click=_ir_a_buscador_partido,
                    args=(partido_ir_label,),
                )

        if solo_clausura:
            tabla_hist = hist_rev[["fecha", "torneo", "Instancia", "Condición", "rival", "Resultado", "expected_goals", "expected_goals_contra", "ball_possession"]].copy()
            tabla_hist.columns = ["Fecha", "Torneo", "Instancia", "Condición", "Rival", "Resultado", "xG Favor", "xG Contra", "Posesión %"]
            fmt_hist = {"xG Favor": "{:.2f}", "xG Contra": "{:.2f}", "Posesión %": "{:.1f}%"}
        else:
            tabla_hist = hist_rev[["fecha", "torneo", "Instancia", "Condición", "rival", "Resultado", "total_shots_on_goal", "shots_on_goal", "ball_possession"]].copy()
            tabla_hist.columns = ["Fecha", "Torneo", "Instancia", "Condición", "Rival", "Resultado", "Tiros", "Al Arco", "Posesión %"]
            tabla_hist["Tiros"] = tabla_hist["Tiros"].fillna(0).astype(int)
            tabla_hist["Al Arco"] = tabla_hist["Al Arco"].fillna(0).astype(int)
            fmt_hist = {"Posesión %": "{:.1f}%"}

        tabla_hist_show = agregar_columna_escudo(tabla_hist, col_equipo="Rival")
        st.dataframe(
            tabla_hist_show.style.format(fmt_hist),
            column_config={"Escudo": config_columna_escudo("")},
            hide_index=True,
            width="stretch",
        )

    # =========================================================================
    # VISTA 3: COMPARADOR (2 o más equipos)
    # =========================================================================
    elif sub_eq == "⚔️ Comparador":
        default_eqs = [e for e in ["River Plate", "Boca Juniors"] if e in equipos_lista]
        if len(default_eqs) < 2 and len(equipos_lista) >= 2:
            default_eqs = equipos_lista[:2]

        seleccionados = st.multiselect("Elegí 2 o más equipos para comparar", equipos_lista, default=default_eqs)

        if len(seleccionados) < 2:
            st.info("Seleccioná al menos 2 equipos para activar la comparativa.")
        else:
            badges = "".join(
                f'<div style="display:inline-flex; align-items:center; gap:8px; background:#17171c; border:1px solid #26262d; padding:6px 14px; border-radius:999px;">'
                f'{img_escudo_html(eq, 26)}<span style="font-weight:700; color:#ffffff; font-size:0.88rem;">{eq}</span></div>'
                for eq in seleccionados
            )
            st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:10px; margin:6px 0 14px 0;">{badges}</div>', unsafe_allow_html=True)

            metricas_comp = [
                ("Puntos / PJ", "puntos"),
                ("Goles a favor / PJ", "goles_favor"),
                ("Goles en contra / PJ", "goles_contra"),
                ("Posesión (%)", "ball_possession"),
                ("Tiros totales / PJ", "total_shots_on_goal"),
                ("Tiros al arco / PJ", "shots_on_goal"),
                ("Córners / PJ", "corner_kicks"),
                ("Atajadas / PJ", "goalkeeper_saves"),
            ]
            if solo_clausura:
                metricas_comp = [
                    ("Puntos / PJ", "puntos"),
                    ("Goles a favor / PJ", "goles_favor"),
                    ("xG a favor / PJ", "expected_goals"),
                    ("Goles en contra / PJ", "goles_contra"),
                    ("xG en contra / PJ", "expected_goals_contra"),
                    ("Posesión (%)", "ball_possession"),
                    ("Tiros totales / PJ", "total_shots_on_goal"),
                    ("Tiros al arco / PJ", "shots_on_goal"),
                    ("Ocasiones claras / PJ", "big_chance_created"),
                    ("Toques en área rival / PJ", "touches_in_opp_box"),
                    ("Precisión de pases (%)", "pct_pases"),
                    ("Duelos ganados (%)", "duel_won_percent"),
                    ("Recuperaciones / PJ", "ball_recovery"),
                ]

            filas = []
            for label, col in metricas_comp:
                if col not in df.columns:
                    continue
                fila = {"Métrica": label}
                for eq in seleccionados:
                    val_m = df[df["equipo"] == eq][col].mean()
                    fila[eq] = round(float(val_m), 2) if pd.notna(val_m) else 0.0
                filas.append(fila)

            df_comp = pd.DataFrame(filas)
            st.dataframe(
                df_comp.style.format({eq: "{:.2f}" for eq in seleccionados}).set_properties(subset=["Métrica"], **{"font-weight": "bold"}),
                hide_index=True,
                width="stretch",
                height=(len(df_comp) * 35) + 42,
            )

            st.markdown('<div class="section-header">Comparativa Visual (Promedios por Partido)</div>', unsafe_allow_html=True)
            claves_graf = (
                ["xG a favor / PJ", "xG en contra / PJ", "Goles a favor / PJ", "Ocasiones claras / PJ"]
                if solo_clausura
                else ["Puntos / PJ", "Goles a favor / PJ", "Goles en contra / PJ", "Tiros al arco / PJ"]
            )
            df_graf = df_comp[df_comp["Métrica"].isin(claves_graf)]
            fig_comp = go.Figure()
            for idx, eq in enumerate(seleccionados):
                fig_comp.add_trace(go.Bar(name=eq, x=df_graf["Métrica"], y=df_graf[eq], marker_color=PALETTE[idx % len(PALETTE)]))
            fig_comp.update_layout(**PLOT_LAYOUT, barmode="group", height=380, legend=dict(orientation="h", y=1.12, x=0))
            _estilizar_ejes(fig_comp)
            st.plotly_chart(fig_comp, width="stretch")

    # =========================================================================
    # VISTA 4: PELOTA PARADA (ABP) Y ZONAS DE PELIGRO
    # =========================================================================
    elif sub_eq == "⚽ Pelota Parada (ABP)":
        _render_pelota_parada_liga(df, df_tiros, df_jug)

    # =========================================================================
    # VISTA 5: BUSCADOR DE PARTIDOS
    # =========================================================================
    else:
        f1, f2 = st.columns([2, 2])
        eq_opts_busc = ["Todos los equipos"] + equipos_lista
        if st.session_state.get("busc_eq") not in eq_opts_busc:
            st.session_state["busc_eq"] = "Todos los equipos"

        with f1:
            filtro_eq = st.selectbox("Filtrar por equipo", eq_opts_busc, key="busc_eq")
        with f2:
            df_loc = df[df["condicion"].str.lower() == "local"].sort_values("fecha_dt", ascending=False).copy()
            if filtro_eq != "Todos los equipos":
                df_loc = df_loc[(df_loc["local"] == filtro_eq) | (df_loc["visitante"] == filtro_eq)]

            df_loc["Instancia_Txt"] = df_loc.apply(
                lambda r: f"Fecha {int(r['ronda_num'])}" if not bool(r.get("es_playoff", False)) else str(r["ronda_nombre"]),
                axis=1,
            )
            df_loc["Label_Partido"] = (
                df_loc["torneo"].astype(str)
                + " · "
                + df_loc["Instancia_Txt"]
                + " | "
                + df_loc["local"]
                + " "
                + df_loc["goles_local"].astype(int).astype(str)
                + " - "
                + df_loc["goles_visitante"].astype(int).astype(str)
                + " "
                + df_loc["visitante"]
            )
            opciones_part = df_loc["Label_Partido"].tolist()
            if opciones_part and st.session_state.get("busc_partido") not in opciones_part:
                st.session_state["busc_partido"] = opciones_part[0]

            partido_sel = st.selectbox("Seleccioná el partido", opciones_part, key="busc_partido")

        if partido_sel:
            fila_m = df_loc[df_loc["Label_Partido"] == partido_sel].iloc[0]
            mid = fila_m["match_id"]
            nom_loc = fila_m["local"]
            nom_vis = fila_m["visitante"]

            row_l = df[(df["match_id"] == mid) & (df["equipo"] == nom_loc)].iloc[0]
            row_v = df[(df["match_id"] == mid) & (df["equipo"] == nom_vis)].iloc[0]

            tiene_xg_partido = (
                pd.notna(row_l.get("expected_goals"))
                and pd.notna(row_v.get("expected_goals"))
                and (float(row_l["expected_goals"]) + float(row_v["expected_goals"])) > 0
            )

            tiros_ref = df_tiros if (df_tiros is not None and not df_tiros.empty) else _cargar_tiros_fallback()
            goles_l_txt, asist_l_txt = _resumen_goles_asistencias(mid, nom_loc, df_jug, tiros_ref)
            goles_v_txt, asist_v_txt = _resumen_goles_asistencias(mid, nom_vis, df_jug, tiros_ref)

            bloque_inc_l = ""
            if goles_l_txt:
                bloque_inc_l += f'<div style="font-size:0.82rem; color:#ececf0; margin-top:4px;">⚽ {goles_l_txt}</div>'
            if asist_l_txt:
                bloque_inc_l += f'<div style="font-size:0.75rem; color:#8b8b95; margin-top:2px;">👟 Asist.: {asist_l_txt}</div>'

            bloque_inc_v = ""
            if goles_v_txt:
                bloque_inc_v += f'<div style="font-size:0.82rem; color:#ececf0; margin-top:4px;">⚽ {goles_v_txt}</div>'
            if asist_v_txt:
                bloque_inc_v += f'<div style="font-size:0.75rem; color:#8b8b95; margin-top:2px;">👟 Asist.: {asist_v_txt}</div>'

            fila_incidencias = ""
            if bloque_inc_l or bloque_inc_v:
                fila_incidencias = (
                    '<div style="display:flex; justify-content:center; align-items:flex-start; gap:24px; margin-top:14px; padding-top:12px; border-top:1px solid #26262d;">'
                    f'<div style="flex:1; text-align:right;">{bloque_inc_l}</div>'
                    '<div style="width:110px;"></div>'
                    f'<div style="flex:1; text-align:left;">{bloque_inc_v}</div>'
                    '</div>'
                )

            esc_l_partido = img_escudo_html(nom_loc, 52)
            esc_v_partido = img_escudo_html(nom_vis, 52)

            html_placa = (
                '<div style="background:linear-gradient(180deg, #17171c 0%, #121216 100%); border:1px solid #26262d; border-radius:14px; padding:22px; text-align:center; margin:12px 0 14px;">'
                f'<div style="font-size:0.74rem; font-weight:800; color:#8b8b95; text-transform:uppercase; letter-spacing:2px; margin-bottom:12px;">{fila_m["torneo"]} · {fila_m["Instancia_Txt"]} · {fila_m["fecha"]}</div>'
                '<div style="display:flex; justify-content:center; align-items:center; gap:24px;">'
                '<div style="display:flex; align-items:center; justify-content:flex-end; gap:14px; flex:1;">'
                f'<span style="font-family:\'Bebas Neue\', sans-serif; font-size:2rem; color:#fff;">{nom_loc}</span>{esc_l_partido}'
                '</div>'
                f'<div style="font-family:\'Bebas Neue\', sans-serif; font-size:3rem; color:#ED1A3B; background:#0a0a0c; border:1px solid #26262d; padding:4px 22px; border-radius:10px;">{int(row_l["goles_favor"])} - {int(row_v["goles_favor"])}</div>'
                '<div style="display:flex; align-items:center; justify-content:flex-start; gap:14px; flex:1;">'
                f'{esc_v_partido}<span style="font-family:\'Bebas Neue\', sans-serif; font-size:2rem; color:#fff;">{nom_vis}</span>'
                '</div>'
                '</div>'
                f'{fila_incidencias}'
                '</div>'
            )
            st.markdown(html_placa, unsafe_allow_html=True)

            with st.expander("📲 Copiar resumen del partido para WhatsApp / X"):
                resumen_txt = _generar_texto_resumen_partido(
                    fila_m, row_l, row_v, mid, df_jug,
                    goles_l_txt, goles_v_txt, asist_l_txt, asist_v_txt,
                    tiene_xg_partido,
                )
                st.code(resumen_txt, language=None)

            stats_partido = [
                ("Posesión de balón", "ball_possession", "{:.1f}%"),
                ("Tiros totales", "total_shots_on_goal", "{:.0f}"),
                ("Tiros al arco", "shots_on_goal", "{:.0f}"),
                ("Tiros dentro del área", "total_shots_inside_box", "{:.0f}"),
                ("Córners", "corner_kicks", "{:.0f}"),
                ("Faltas cometidas", "fouls", "{:.0f}"),
                ("Atajadas del arquero", "goalkeeper_saves", "{:.0f}"),
            ]
            if tiene_xg_partido:
                stats_partido = [
                    ("Goles esperados (xG)", "expected_goals", "{:.2f}"),
                    ("Posesión de balón", "ball_possession", "{:.1f}%"),
                    ("Tiros totales", "total_shots_on_goal", "{:.0f}"),
                    ("Tiros al arco", "shots_on_goal", "{:.0f}"),
                    ("Tiros dentro del área", "total_shots_inside_box", "{:.0f}"),
                    ("Ocasiones claras", "big_chance_created", "{:.0f}"),
                    ("Toques en área rival", "touches_in_opp_box", "{:.0f}"),
                    ("Precisión de pases", "pct_pases", "{:.1f}%"),
                    ("Duelos ganados", "duel_won_percent", "{:.1f}%"),
                    ("Recuperaciones", "ball_recovery", "{:.0f}"),
                    ("Córners", "corner_kicks", "{:.0f}"),
                    ("Faltas cometidas", "fouls", "{:.0f}"),
                    ("Atajadas del arquero", "goalkeeper_saves", "{:.0f}"),
                ]

            filas_p = []
            for label, col, f_str in stats_partido:
                if col in df.columns:
                    vl = float(row_l[col]) if pd.notna(row_l[col]) else 0.0
                    vv = float(row_v[col]) if pd.notna(row_v[col]) else 0.0
                    filas_p.append({nom_loc: f_str.format(vl), "Estadística": label, nom_vis: f_str.format(vv)})

            df_p = pd.DataFrame(filas_p)
            st.dataframe(
                df_p.style.set_properties(subset=["Estadística"], **{"color": "#8b8b95", "font-weight": "600"})
                .set_properties(subset=[nom_loc, nom_vis], **{"font-weight": "bold"}),
                hide_index=True,
                width="stretch",
                height=(len(df_p) * 35) + 42,
            )

            # ── Estadísticas Individuales de Ambos Planteles ──
            st.markdown('<div class="section-header">👥 Estadísticas de Ambos Planteles</div>', unsafe_allow_html=True)
            expandir_planteles = st.checkbox(
                "Mostrar planillas completas sin scroll vertical",
                value=True,
                key="busc_expandir_planteles",
            )
            _render_plantel_partido(mid, nom_loc, df_jug, tiene_xg_partido, expandir_todo=expandir_planteles)
            _render_plantel_partido(mid, nom_vis, df_jug, tiene_xg_partido, expandir_todo=expandir_planteles)
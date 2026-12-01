from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from escudos_helper import (
    agregar_columna_escudo,
    config_columna_escudo,
    escudo_base64,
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

TRADUCCION_CUERPO = {
    "right-foot": "Pie derecho",
    "left-foot": "Pie izquierdo",
    "head": "Cabeza",
    "other": "Otro",
}

TRADUCCION_SITUACION = {
    "regular": "Jugada abierta",
    "assisted": "Asistido",
    "set-piece": "Pelota parada",
    "corner": "Córner",
    "free-kick": "Tiro libre",
    "penalty": "Penal",
    "fast-break": "Contraataque",
    "throw-in-set-piece": "Lateral",
}

TRADUCCION_ZONA = {
    "low-centre": "Abajo al centro",
    "low-left": "Abajo a la izquierda",
    "low-right": "Abajo a la derecha",
    "bottom-left": "Abajo a la izquierda",
    "bottom-right": "Abajo a la derecha",
    "bottom-centre": "Abajo al centro",
    "top-left": "Ángulo izquierdo",
    "top-right": "Ángulo derecho",
    "top-centre": "Arriba al centro",
    "high": "Por encima del travesaño",
    "high-left": "Afuera arriba izquierda",
    "high-right": "Afuera arriba derecha",
    "high-centre": "Por encima del travesaño",
    "close-high": "Cerca por arriba",
    "close-left": "Cerca palo izquierdo",
    "close-right": "Cerca palo derecho",
    "left": "Desviado a la izquierda",
    "right": "Desviado a la derecha",
    "wide-left": "Desviado a la izquierda",
    "wide-right": "Desviado a la derecha",
    "blocked": "Bloqueado",
    "post-left": "Palo izquierdo",
    "post-right": "Palo derecho",
    "bar": "Travesaño",
}


def _estilizar_ejes(fig, grid_x=False, grid_y=True):
    base = dict(zeroline=False, showline=True, linecolor=AXIS_LINE, tickfont=dict(size=11, color=AXIS_TXT))
    fig.update_xaxes(showgrid=grid_x, gridcolor=GRID, **base)
    fig.update_yaxes(showgrid=grid_y, gridcolor=GRID, **base)
    return fig


def _club_actual(equipo_str: str) -> str:
    """Devuelve el club más reciente (el último en 'Club Anterior / Club Actual')."""
    partes = [p.strip() for p in str(equipo_str).split(" / ") if p.strip()]
    return partes[-1] if partes else ""


def _ir_a_ficha_jugador(nombre_jugador: str):
    st.session_state["ficha_jug_eq"] = "Todos"
    st.session_state["ficha_jug_nombre"] = nombre_jugador
    st.session_state["jug_subvista_nav"] = "🔎 Ficha de Jugador"
    st.session_state["_scroll_top"] = True


def _ir_a_rendimiento_partido(equipo_jugador: str, nombre_jugador: str, etiqueta_partido: str):
    st.session_state["rend_part_eq"] = equipo_jugador
    st.session_state["rend_part_jug"] = nombre_jugador
    st.session_state["rend_part_match"] = etiqueta_partido
    st.session_state["jug_subvista_nav"] = "🎯 Rendimiento por Partido"
    st.session_state["_scroll_top"] = True


def _barra_acceso_ficha(jugadores_disponibles: list[str], key_prefix: str):
    if not jugadores_disponibles:
        return
    unicos = list(dict.fromkeys([j for j in jugadores_disponibles if pd.notna(j)]))
    if not unicos:
        return
    c_sel, c_btn = st.columns([3.5, 1])
    with c_sel:
        jug_ir = st.selectbox(
            "🔎 Abrir ficha directa de un jugador de esta lista",
            unicos,
            key=f"{key_prefix}_sel",
            label_visibility="collapsed",
        )
    with c_btn:
        st.button(
            "🔎 Abrir Ficha",
            key=f"{key_prefix}_btn",
            width="stretch",
            on_click=_ir_a_ficha_jugador,
            args=(jug_ir,),
        )


def _render_glosario_jugadores():
    with st.expander("📖 Glosario rápido de métricas"):
        st.markdown("""
        * **xG (Goles Esperados):** Probabilidad estadística (de `0` a `1`) de que un remate termine en gol según distancia, ángulo, parte del cuerpo y tipo de jugada.
        * **xGOT (xG al Arco):** Calidad de la ejecución de los remates que efectivamente fueron entre los tres palos (mide qué tan difícil fue la definición para el arquero).
        * **xA (Asistencias Esperadas):** Probabilidad de que un pase previo a un remate se convierta en asistencia según la peligrosidad de la ocasión generada.
        * **Cada 90' (`p90`):** Estadística normalizada cada 90 minutos reales jugados en cancha, ideal para comparar titulares contra suplentes con menos rodaje.
        * **Goles Evitados (Arqueros):** Diferencia entre los goles esperados al arco recibidos (`xGOT`) y los goles reales concedidos. Un valor positivo indica atajadas por encima de lo esperado.
        * **Nota SofaScore:** Calificación algorítmica del partido en escala `1` a `10` basada en el impacto positivo y negativo de cada intervención.
        """)


@st.cache_data(show_spinner=False)
def _cargar_tiros_fallback() -> pd.DataFrame:
    ruta = Path(__file__).resolve().parents[1] / "datos" / "tiros.parquet"
    if not ruta.exists():
        return pd.DataFrame()
    df = pd.read_parquet(ruta)
    if "fecha_dt" in df.columns:
        df["fecha_dt"] = pd.to_datetime(df["fecha_dt"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def _agregar_jugadores(df_jug: pd.DataFrame) -> pd.DataFrame:
    """Agrupa estadísticas por jugador consolidando partidos en distintas posiciones."""
    d = df_jug[df_jug["minutesPlayed"].fillna(0) > 0].copy()
    if d.empty:
        return pd.DataFrame()

    if "fecha_dt" in d.columns:
        d = d.sort_values("fecha_dt")

    d["titular"] = (~d["suplente"].fillna(True)).astype(int)
    d["tiros_calc"] = np.where(
        d["totalShots"].notna(),
        d["totalShots"],
        d["onTargetScoringAttempt"].fillna(0) + d["shotOffTarget"].fillna(0) + d["blockedScoringAttempt"].fillna(0),
    )

    if "jugador_id" in d.columns:
        d["_uid"] = d["jugador_id"].fillna(d["jugador"]).astype(str)
    else:
        d["_uid"] = d["jugador"].astype(str)
    id_col = "_uid"

    pos_principal = (
        d.groupby([id_col, "posicion_desc"], as_index=False)["minutesPlayed"]
        .sum()
        .sort_values("minutesPlayed", ascending=False)
        .drop_duplicates(id_col)
        .set_index(id_col)["posicion_desc"]
    )

    agg_dict = dict(
        Jugador=("jugador", "first"),
        Equipo=("equipo", lambda s: " / ".join(dict.fromkeys(s.dropna()))),
        PJ=("match_id", "count"),
        Titular=("titular", "sum"),
        Minutos=("minutesPlayed", "sum"),
        Nota=("rating", "mean"),
        Goles=("goals", "sum"),
        Asist=("goalAssist", "sum"),
        xG=("expectedGoals", "sum"),
        xGOT=("expectedGoalsOnTarget", "sum"),
        xA=("expectedAssists", "sum"),
        Tiros=("tiros_calc", "sum"),
        Al_Arco=("onTargetScoringAttempt", "sum"),
        Oc_Falladas=("bigChanceMissed", "sum"),
        Oc_Creadas=("bigChanceCreated", "sum"),
        Pases_Clave=("keyPass", "sum"),
        Pases_Ok=("accuratePass", "sum"),
        Pases_Tot=("totalPass", "sum"),
        Regates_Ok=("wonContest", "sum"),
        Regates_Tot=("totalContest", "sum"),
        Dist_Prog=("totalProgressiveBallCarriesDistance", "sum"),
        Cond_Prog=("progressiveBallCarriesCount", "sum"),
        Quites_Ok=("wonTackle", "sum"),
        Intercep=("interceptionWon", "sum"),
        Recup=("ballRecovery", "sum"),
        Despejes=("totalClearance", "sum"),
        Duelos_Ok=("duelWon", "sum"),
        Duelos_Perd=("duelLost", "sum"),
        Aereos_Ok=("aerialWon", "sum"),
        Aereos_Perd=("aerialLost", "sum"),
        Perdidas=("possessionLostCtrl", "sum"),
        Atajadas=("saves", "sum"),
        Goles_Rec=("goalsConceded", "sum"),
        Goles_Evit=("goalsPrevented", "sum"),
        Ataj_Area=("savedShotsFromInsideTheBox", "sum"),
        Pen_Ataj=("penaltySave", "sum"),
        Salidas_Arq=("accurateKeeperSweeper", "sum"),
    )

    cols_df = set(d.columns) | {"titular", "tiros_calc"}
    agg_valid = {k: v for k, v in agg_dict.items() if v[0] in cols_df}
    res = d.groupby(id_col, as_index=False).agg(**agg_valid)

    res["Posicion"] = res[id_col].map(pos_principal).fillna("Sin dato")
    res = res.drop(columns=[id_col], errors="ignore")

    res["Minutos"] = res["Minutos"].fillna(0).round(0).astype(int)
    res["PJ"] = res["PJ"].astype(int)
    res["Titular"] = res["Titular"].astype(int)

    res["Pases_Pct"] = np.where(res["Pases_Tot"] > 0, (res["Pases_Ok"] / res["Pases_Tot"]) * 100, 0.0)
    res["Regates_Pct"] = np.where(res["Regates_Tot"] > 0, (res["Regates_Ok"] / res["Regates_Tot"]) * 100, 0.0)
    duelos_tot = res["Duelos_Ok"] + res["Duelos_Perd"]
    res["Duelos_Pct"] = np.where(duelos_tot > 0, (res["Duelos_Ok"] / duelos_tot) * 100, 0.0)
    aereos_tot = res["Aereos_Ok"] + res["Aereos_Perd"]
    res["Aereos_Pct"] = np.where(aereos_tot > 0, (res["Aereos_Ok"] / aereos_tot) * 100, 0.0)

    res["Factor_90"] = np.where(res["Minutos"] > 0, 90.0 / res["Minutos"], 0.0)
    return res


def _formatear_etiqueta_partido_jug(r: pd.Series) -> str:
    fecha_str = pd.to_datetime(r["fecha_dt"]).strftime("%d/%m") if pd.notna(r.get("fecha_dt")) else ""
    inst = (
        f"F{int(r['ronda_num'])}"
        if not bool(r.get("es_playoff", False)) and pd.notna(r.get("ronda_num"))
        else str(r.get("instancia", r.get("fase", "")))
    )
    pref = f"{inst} · " if inst else ""
    rival = r.get("rival", "Rival")
    mins = int(round(r.get("minutesPlayed", 0)))
    nota = f" · Nota {r['rating']:.1f}" if pd.notna(r.get("rating")) else ""
    return f"{pref}{fecha_str} vs {rival} ({mins}'{nota})"


def _render_rendimiento_partido(df_jug: pd.DataFrame, df_tiros: pd.DataFrame, tiene_avanzadas: bool):
    d_act = df_jug[df_jug["minutesPlayed"].fillna(0) > 0].copy()
    if d_act.empty:
        st.info("No hay partidos con minutos registrados para el período seleccionado.")
        return

    if df_tiros is None or df_tiros.empty:
        df_tiros = _cargar_tiros_fallback()

    c1, c2, c3 = st.columns([1.3, 1.5, 2.2])
    equipos = sorted(d_act["equipo"].dropna().unique().tolist())
    if equipos and st.session_state.get("rend_part_eq") not in equipos:
        st.session_state["rend_part_eq"] = equipos[0]

    with c1:
        eq_sel = st.selectbox("Club", equipos, key="rend_part_eq")

    sub_eq = d_act[d_act["equipo"] == eq_sel].copy()
    jugadores = (
        sub_eq.groupby("jugador", as_index=False)["minutesPlayed"]
        .sum()
        .sort_values("minutesPlayed", ascending=False)["jugador"]
        .tolist()
    )
    if jugadores and st.session_state.get("rend_part_jug") not in jugadores:
        st.session_state["rend_part_jug"] = jugadores[0]

    with c2:
        jug_sel = st.selectbox("Jugador", jugadores, key="rend_part_jug")

    sub_jug = sub_eq[sub_eq["jugador"] == jug_sel].sort_values("fecha_dt", ascending=False).copy()

    opciones_partido = ["Todos los partidos del período"]
    mapa_mid = {}
    for _, r in sub_jug.iterrows():
        etiqueta = _formatear_etiqueta_partido_jug(r)
        opciones_partido.append(etiqueta)
        mapa_mid[etiqueta] = r["match_id"]

    if st.session_state.get("rend_part_match") not in opciones_partido:
        st.session_state["rend_part_match"] = opciones_partido[0]

    with c3:
        partido_sel = st.selectbox("Partido", opciones_partido, key="rend_part_match")

    mid_sel = mapa_mid.get(partido_sel)
    df_p = sub_jug[sub_jug["match_id"] == mid_sel].copy() if mid_sel is not None else sub_jug.copy()

    pos_jugador = (
        df_p.groupby("posicion_desc")["minutesPlayed"].sum().idxmax()
        if "posicion_desc" in df_p.columns and not df_p["posicion_desc"].dropna().empty
        else "Jugador"
    )
    if mid_sel is not None and len(df_p) > 0:
        r0 = df_p.iloc[0]
        cond_txt = "Titular" if not bool(r0.get("suplente", True)) else "Ingresó desde el banco"
        subtitulo_partido = f"vs {r0['rival']} ({r0['fecha']}) · {cond_txt}"
    else:
        subtitulo_partido = f"Acumulado en {len(df_p)} partidos disputados"

    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:14px; margin:6px 0 14px 0;">
        {img_escudo_html(eq_sel, 46)}
        <div>
            <div style="font-family:'Oswald',sans-serif; font-size:1.65rem; color:#ffffff; line-height:1.05; letter-spacing:0.8px;">
                {jug_sel.upper()}
            </div>
            <div style="font-size:0.82rem; color:#8b8b95;">{eq_sel} · {pos_jugador} · <b style="color:#ececf0;">{subtitulo_partido}</b></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs Principales ──
    mins_tot = int(round(df_p["minutesPlayed"].sum()))
    nota_prom = df_p["rating"].mean() if "rating" in df_p.columns and df_p["rating"].notna().any() else np.nan
    nota_txt = f"{nota_prom:.2f}" if pd.notna(nota_prom) else "-"
    pases_ok = int(df_p["accuratePass"].fillna(0).sum()) if "accuratePass" in df_p.columns else 0
    pases_tot = int(df_p["totalPass"].fillna(0).sum()) if "totalPass" in df_p.columns else 0
    pct_pase = (pases_ok / pases_tot * 100) if pases_tot > 0 else 0.0

    def _s_int(col):
        return int(round(df_p[col].fillna(0).sum())) if col in df_p.columns else 0

    def _s_flt(col):
        return float(df_p[col].fillna(0).sum()) if col in df_p.columns else 0.0

    tiros_tot = (
        _s_int("totalShots")
        if ("totalShots" in df_p.columns and df_p["totalShots"].notna().any())
        else (_s_int("onTargetScoringAttempt") + _s_int("shotOffTarget") + _s_int("blockedScoringAttempt"))
    )

    if "arquero" in pos_jugador.lower():
        ataj = _s_int("saves")
        g_rec = _s_int("goalsConceded")
        g_evit = _s_flt("goalsPrevented")
        evit_sub = f"Goles evitados: {g_evit:+.2f}" if tiene_avanzadas else "Valla del equipo"
        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Nota SofaScore</div><div class="kpi-value" style="color:#cfb45e">{nota_txt}</div><div class="kpi-sub">{mins_tot}' jugados</div></div>
            <div class="kpi-card"><div class="kpi-label">Atajadas</div><div class="kpi-value">{ataj}</div><div class="kpi-sub">Dentro del área: {_s_int('savedShotsFromInsideTheBox')}</div></div>
            <div class="kpi-card"><div class="kpi-label">Goles Recibidos</div><div class="kpi-value">{g_rec}</div><div class="kpi-sub">{evit_sub}</div></div>
            <div class="kpi-card"><div class="kpi-label">Precisión de Pases</div><div class="kpi-value">{pct_pase:.0f}%</div><div class="kpi-sub">{pases_ok}/{pases_tot} completados</div></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        goles = _s_int("goals")
        asist = _s_int("goalAssist")
        xg = _s_flt("expectedGoals")
        xa = _s_flt("expectedAssists")
        p_clave = _s_int("keyPass")
        recup = _s_int("ballRecovery")
        quites = _s_int("wonTackle")
        interc = _s_int("interceptionWon")
        duelos_g = _s_int("duelWon")

        xg_txt = f"xG: {xg:.2f}" if tiene_avanzadas else f"Tiros: {tiros_tot} ({_s_int('onTargetScoringAttempt')} al arco)"
        xa_txt = f"xA: {xa:.2f} · P. clave: {p_clave}" if tiene_avanzadas else f"Pases clave: {p_clave}"

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Nota SofaScore</div><div class="kpi-value" style="color:#cfb45e">{nota_txt}</div><div class="kpi-sub">{mins_tot}' en cancha</div></div>
            <div class="kpi-card"><div class="kpi-label">Goles / Asistencias</div><div class="kpi-value">{goles} <span style="color:#8b8b95; font-size:1.4rem;">/</span> {asist}</div><div class="kpi-sub">{xg_txt} · {xa_txt}</div></div>
            <div class="kpi-card"><div class="kpi-label">Distribución</div><div class="kpi-value">{pct_pase:.0f}%</div><div class="kpi-sub">{pases_ok}/{pases_tot} pases · {_s_int('wonContest')} regates</div></div>
            <div class="kpi-card"><div class="kpi-label">Defensa y Duelos</div><div class="kpi-value">{recup} <span style="font-size:1.1rem; color:#8b8b95;">recup.</span></div><div class="kpi-sub">{quites} quites · {interc} interc. · {duelos_g} duelos</div></div>
        </div>
        """, unsafe_allow_html=True)

    # ── Todas las Estadísticas del Partido por Bloque ──
    st.markdown('<div class="section-header">📊 Estadísticas Completas</div>', unsafe_allow_html=True)

    def _tabla_bloque(filas: list[tuple[str, str]]):
        df_b = pd.DataFrame(filas, columns=["Métrica", "Valor"])
        st.dataframe(
            df_b.style.set_properties(subset=["Valor"], **{"font-weight": "bold", "color": "#ececf0"}),
            hide_index=True,
            width="stretch",
            height=(len(df_b) * 35) + 38,
        )

    duelos_g = _s_int("duelWon")
    duelos_tot = duelos_g + _s_int("duelLost")
    duelos_pct = (duelos_g / duelos_tot * 100) if duelos_tot > 0 else 0.0

    aereos_g = _s_int("aerialWon")
    aereos_tot = aereos_g + _s_int("aerialLost")
    aereos_pct = (aereos_g / aereos_tot * 100) if aereos_tot > 0 else 0.0

    reg_ok = _s_int("wonContest")
    reg_tot = _s_int("totalContest")
    reg_pct = (reg_ok / reg_tot * 100) if reg_tot > 0 else 0.0

    b1, b2, b3 = st.columns(3)

    with b1:
        st.caption("⚔️ ATAQUE Y DEFINICIÓN")
        filas_atq = [
            ("Goles", str(_s_int("goals"))),
            ("Remates totales", str(tiros_tot)),
            ("Remates al arco", str(_s_int("onTargetScoringAttempt"))),
            ("Remates desviados", str(_s_int("shotOffTarget"))),
            ("Remates bloqueados", str(_s_int("blockedScoringAttempt"))),
            ("Ocasiones claras falladas", str(_s_int("bigChanceMissed"))),
        ]
        if tiene_avanzadas:
            filas_atq.insert(1, ("Goles esperados (xG)", f"{_s_flt('expectedGoals'):.2f}"))
            filas_atq.insert(2, ("xG al arco (xGOT)", f"{_s_flt('expectedGoalsOnTarget'):.2f}"))
        if "arquero" in pos_jugador.lower():
            filas_atq = [
                ("Atajadas totales", str(_s_int("saves"))),
                ("Atajadas dentro del área", str(_s_int("savedShotsFromInsideTheBox"))),
                ("Goles recibidos", str(_s_int("goalsConceded"))),
                ("Penales atajados", str(_s_int("penaltySave"))),
                ("Salidas de arquero ok", str(_s_int("accurateKeeperSweeper"))),
            ]
            if tiene_avanzadas:
                filas_atq.insert(3, ("Goles evitados", f"{_s_flt('goalsPrevented'):+.2f}"))
        _tabla_bloque(filas_atq)

    with b2:
        st.caption("🎯 CREACIÓN, PASES Y CONDUCCIÓN")
        filas_cre = [
            ("Asistencias", str(_s_int("goalAssist"))),
            ("Ocasiones claras creadas", str(_s_int("bigChanceCreated"))),
            ("Pases clave", str(_s_int("keyPass"))),
            ("Pases precisos", f"{pases_ok}/{pases_tot} ({pct_pase:.1f}%)"),
            ("Regates completados", f"{reg_ok}/{reg_tot} ({reg_pct:.1f}%)"),
            ("Posesiones perdidas", str(_s_int("possessionLostCtrl"))),
        ]
        if tiene_avanzadas:
            filas_cre.insert(1, ("Asistencias esperadas (xA)", f"{_s_flt('expectedAssists'):.2f}"))
        if "progressiveBallCarriesCount" in df_p.columns and df_p["progressiveBallCarriesCount"].notna().any():
            filas_cre.append(("Conducciones progresivas", str(_s_int("progressiveBallCarriesCount"))))
        if "totalProgressiveBallCarriesDistance" in df_p.columns and df_p["totalProgressiveBallCarriesDistance"].notna().any():
            filas_cre.append(("Distancia progresiva", f"{_s_flt('totalProgressiveBallCarriesDistance'):.1f} m"))
        _tabla_bloque(filas_cre)

    with b3:
        st.caption("🛡️ DEFENSA Y DUELOS")
        filas_def = [
            ("Recuperaciones", str(_s_int("ballRecovery"))),
            ("Quites ganados", str(_s_int("wonTackle"))),
            ("Intercepciones", str(_s_int("interceptionWon"))),
            ("Despejes", str(_s_int("totalClearance"))),
            ("Duelos en el suelo", f"{duelos_g}/{duelos_tot} ({duelos_pct:.1f}%)"),
            ("Duelos aéreos", f"{aereos_g}/{aereos_tot} ({aereos_pct:.1f}%)"),
        ]
        _tabla_bloque(filas_def)

    # ── Desglose de Remates ──
    col_jug_t = next((c for c in ["jugador", "player", "player_name"] if c in df_tiros.columns), None) if not df_tiros.empty else None
    t_sub = df_tiros[df_tiros[col_jug_t] == jug_sel].copy() if col_jug_t else pd.DataFrame()
    if not t_sub.empty and "match_id" in t_sub.columns:
        if mid_sel is not None:
            t_sub = t_sub[t_sub["match_id"] == mid_sel].copy()
        else:
            t_sub = t_sub[t_sub["match_id"].isin(sub_jug["match_id"].unique())].copy()

    st.markdown('<div class="section-header">🎯 Desglose de Remates</div>', unsafe_allow_html=True)
    if t_sub.empty:
        st.caption("Sin remates individuales registrados para esta selección.")
    else:
        res_col = "resultado" if "resultado" in t_sub.columns else None
        xg_col = next((c for c in ["xg", "expectedGoals", "xG"] if c in t_sub.columns), None)
        t_sub["_xg_val"] = pd.to_numeric(t_sub[xg_col], errors="coerce").fillna(0.0) if xg_col else 0.0
        t_sub["_xgot_val"] = pd.to_numeric(t_sub["xgot"], errors="coerce").fillna(0.0) if "xgot" in t_sub.columns else 0.0
        t_sub["_gol"] = (
            (t_sub["es_gol"].fillna(0).astype(int) == 1)
            if "es_gol" in t_sub.columns
            else (t_sub[res_col].astype(str).str.lower() == "goal" if res_col else False)
        )

        def _cat_tiro(r):
            val = str(r.get(res_col, "")).lower() if res_col else ""
            if r["_gol"] or val == "goal":
                return "⚽ Gol"
            if val in ("save", "post", "on_target"):
                return "🧤 Al arco / Palo"
            return "❌ Afuera / Bloqueado"

        t_sub["Desenlace"] = t_sub.apply(_cat_tiro, axis=1)
        t_sub["_zona_es"] = (
            t_sub["zona_arco"].astype(str).str.lower().map(TRADUCCION_ZONA).fillna("-")
            if "zona_arco" in t_sub.columns
            else "-"
        )
        t_sub["_cuerpo_es"] = (
            t_sub["parte_cuerpo"].astype(str).str.lower().map(TRADUCCION_CUERPO).fillna("-")
            if "parte_cuerpo" in t_sub.columns
            else "-"
        )
        t_sub["_sit_es"] = (
            t_sub["situacion"].astype(str).str.lower().map(TRADUCCION_SITUACION).fillna("-")
            if "situacion" in t_sub.columns
            else "-"
        )

        if mid_sel is None and "match_id" in t_sub.columns:
            mapa_part = sub_jug.set_index("match_id")[["fecha", "rival"]].to_dict("index")
            t_sub["Partido"] = t_sub["match_id"].map(
                lambda m: f"{mapa_part[m]['fecha']} vs {mapa_part[m]['rival']}" if m in mapa_part else "-"
            )

        col_det, col_res = st.columns([1.5, 1.0])

        with col_det:
            st.caption("REGISTRO TIRO POR TIRO")
            data_tiros = {}
            if "Partido" in t_sub.columns:
                data_tiros["Partido"] = t_sub["Partido"]
            if "minuto" in t_sub.columns:
                data_tiros["Min'"] = pd.to_numeric(t_sub["minuto"], errors="coerce").fillna(0).astype(int)
            data_tiros["Desenlace"] = t_sub["Desenlace"]
            if tiene_avanzadas:
                data_tiros["xG"] = t_sub["_xg_val"]
                data_tiros["xGOT"] = t_sub["_xgot_val"]
            data_tiros["Destino"] = t_sub["_zona_es"]
            data_tiros["Perfil"] = t_sub["_cuerpo_es"]
            data_tiros["Situación"] = t_sub["_sit_es"]

            df_t_show = pd.DataFrame(data_tiros)
            fmt_t = {"xG": "{:.2f}", "xGOT": "{:.2f}"} if tiene_avanzadas else {}
            st.dataframe(
                df_t_show.style.format(fmt_t),
                hide_index=True,
                width="stretch",
                height=min(360, (len(df_t_show) * 35) + 42),
            )

        with col_res:
            st.caption("RESUMEN POR DESTINO Y PERFIL")
            df_z_res = (
                t_sub.groupby("_zona_es", as_index=False)
                .agg(Tiros=("Desenlace", "count"), Goles=("_gol", "sum"), xG=("_xg_val", "sum"))
                .rename(columns={"_zona_es": "Destino"})
                .sort_values("Tiros", ascending=False)
            )
            df_z_res["Goles"] = df_z_res["Goles"].astype(int)
            cols_z = ["Destino", "Tiros", "Goles", "xG"] if tiene_avanzadas else ["Destino", "Tiros", "Goles"]
            st.dataframe(
                df_z_res[cols_z].style.format({"xG": "{:.2f}"} if tiene_avanzadas else {}),
                hide_index=True,
                width="stretch",
            )

            df_c_res = (
                t_sub.groupby("_cuerpo_es", as_index=False)
                .agg(Tiros=("Desenlace", "count"), Goles=("_gol", "sum"), xG=("_xg_val", "sum"))
                .rename(columns={"_cuerpo_es": "Perfil"})
                .sort_values("Tiros", ascending=False)
            )
            df_c_res["Goles"] = df_c_res["Goles"].astype(int)
            cols_c = ["Perfil", "Tiros", "Goles", "xG"] if tiene_avanzadas else ["Perfil", "Tiros", "Goles"]
            st.dataframe(
                df_c_res[cols_c].style.format({"xG": "{:.2f}"} if tiene_avanzadas else {}),
                hide_index=True,
                width="stretch",
            )


def _metricas_por_posicion(pos_str: str, tiene_avanzadas: bool) -> list[tuple[str, str, bool]]:
    """
    Devuelve lista de (Etiqueta, columna_base, es_por_90) para el cálculo de similitud
    y el radar de percentiles según la posición táctica.
    """
    pos_low = str(pos_str).lower()
    if "arquero" in pos_low:
        mets = [
            ("Atajadas / 90'", "Atajadas", True),
            ("Ataj. Área / 90'", "Ataj_Area", True),
            ("Salidas / 90'", "Salidas_Arq", True),
            ("Pases Ok / 90'", "Pases_Ok", True),
            ("Pases %", "Pases_Pct", False),
            ("Aéreos / 90'", "Aereos_Ok", True),
        ]
        if tiene_avanzadas:
            mets.insert(1, ("Goles Evit. / 90'", "Goles_Evit", True))
        return mets

    if "defensor" in pos_low:
        mets = [
            ("Quites / 90'", "Quites_Ok", True),
            ("Intercep. / 90'", "Intercep", True),
            ("Recup. / 90'", "Recup", True),
            ("Despejes / 90'", "Despejes", True),
            ("Duelos %", "Duelos_Pct", False),
            ("Aéreos / 90'", "Aereos_Ok", True),
            ("Aéreos %", "Aereos_Pct", False),
            ("Pases Ok / 90'", "Pases_Ok", True),
            ("Pases %", "Pases_Pct", False),
        ]
        if tiene_avanzadas:
            mets.append(("Cond. Prog. / 90'", "Cond_Prog", True))
        return mets

    if "mediocampista" in pos_low:
        mets = [
            ("Goles / 90'", "Goles", True),
            ("Tiros / 90'", "Tiros", True),
            ("Pases Clave / 90'", "Pases_Clave", True),
            ("Asist. / 90'", "Asist", True),
            ("Oc. Creadas / 90'", "Oc_Creadas", True),
            ("Pases Ok / 90'", "Pases_Ok", True),
            ("Pases %", "Pases_Pct", False),
            ("Regates / 90'", "Regates_Ok", True),
            ("Recup. / 90'", "Recup", True),
            ("Quites / 90'", "Quites_Ok", True),
            ("Duelos %", "Duelos_Pct", False),
        ]
        if tiene_avanzadas:
            mets.insert(4, ("xA / 90'", "xA", True))
            mets.insert(8, ("Cond. Prog. / 90'", "Cond_Prog", True))
        return mets

    # Delanteros / atacantes
    mets = [
        ("Goles / 90'", "Goles", True),
        ("Tiros / 90'", "Tiros", True),
        ("Al Arco / 90'", "Al_Arco", True),
        ("Asist. / 90'", "Asist", True),
        ("Pases Clave / 90'", "Pases_Clave", True),
        ("Regates / 90'", "Regates_Ok", True),
        ("Aéreos / 90'", "Aereos_Ok", True),
        ("Duelos %", "Duelos_Pct", False),
    ]
    if tiene_avanzadas:
        mets.insert(1, ("xG / 90'", "xG", True))
        mets.insert(2, ("xGOT / 90'", "xGOT", True))
        mets.insert(5, ("xA / 90'", "xA", True))
    return mets


def _render_jugadores_similares(df_jug: pd.DataFrame, tiene_avanzadas: bool):
    df_agg = _agregar_jugadores(df_jug)
    if df_agg.empty:
        st.info("No hay datos suficientes de jugadores para el período seleccionado.")
        return

    max_min_global = int(df_agg["Minutos"].max())
    default_min = min(270, max(90, max_min_global // 3))

    c1, c2, c3 = st.columns([1.4, 1.8, 1.1])
    equipos_opts = ["Todos los clubes"] + sorted(df_jug["equipo"].dropna().unique().tolist())

    with c1:
        club_busq = st.selectbox("Club del jugador base", equipos_opts, key="sim_club_sel")

    df_cand = df_agg[df_agg["Minutos"] >= 90].copy()
    if club_busq != "Todos los clubes":
        df_cand = df_cand[
            df_cand["Equipo"].apply(lambda eq: club_busq in [p.strip() for p in str(eq).split(" / ")])
        ].copy()

    if df_cand.empty:
        st.warning("No hay jugadores con al menos 90 minutos en ese club.")
        return

    df_cand = df_cand.sort_values("Minutos", ascending=False).reset_index(drop=True)
    jugadores_opts = df_cand["Jugador"].tolist()

    with c2:
        jug_obj = st.selectbox("Jugador de referencia", jugadores_opts, key="sim_jug_obj")

    with c3:
        top_n = st.selectbox("Mostrar Top", [5, 10, 15], index=1, key="sim_top_n")

    with st.expander("⚙️ Ajustes del algoritmo de similitud"):
        a1, a2, a3 = st.columns([1.5, 1.5, 1.2])
        with a1:
            metodo_sim = st.radio(
                "Criterio de comparación",
                ["Híbrido (Estilo + Nivel)", "Estilo puro (Coseno)", "Producción exacta (Euclídea)"],
                horizontal=False,
                key="sim_metodo",
                help="Híbrido combina perfil táctico (dirección) y volumen real (magnitud) para equilibrar estilo de juego y nivel de impacto.",
            )
        with a2:
            min_min_pool = st.slider(
                "Mínimo de minutos del universo a comparar",
                90,
                max(120, max_min_global),
                default_min,
                step=30,
                key="sim_min_minutos",
            )
        with a3:
            misma_pos = st.checkbox(
                "Solo misma posición",
                value=True,
                key="sim_misma_pos",
                help="Desactivalo si querés detectar jugadores de otra posición nominal que cumplen un rol estadístico parecido.",
            )

    row_obj = df_agg[df_agg["Jugador"] == jug_obj].iloc[0]
    pos_obj = row_obj["Posicion"]
    eq_obj_actual = _club_actual(row_obj["Equipo"])

    pool = df_agg[(df_agg["Minutos"] >= min_min_pool) | (df_agg["Jugador"] == jug_obj)].copy()
    if misma_pos:
        pool = pool[pool["Posicion"] == pos_obj].copy()

    pool = pool.reset_index(drop=True)
    if len(pool) < 2:
        st.warning("No hay suficientes jugadores en el universo seleccionado. Bajá el mínimo de minutos en Ajustes.")
        return

    metricas_def = _metricas_por_posicion(pos_obj, tiene_avanzadas)
    cols_vector = []
    mapa_etiquetas = {}
    for etq, col_base, es_p90 in metricas_def:
        if col_base not in pool.columns:
            continue
        col_vec = f"{col_base}_vec"
        pool[col_vec] = pool[col_base] * pool["Factor_90"] if es_p90 else pool[col_base]
        cols_vector.append(col_vec)
        mapa_etiquetas[col_vec] = etq

    # Matriz estandarizada (Z-Score)
    X = pool[cols_vector].fillna(0.0).to_numpy(dtype=float)
    medias = X.mean(axis=0)
    stds = X.std(axis=0)
    stds_safe = np.where(stds == 0, 1.0, stds)
    Z = (X - medias) / stds_safe

    idx_obj = pool[pool["Jugador"] == jug_obj].index[0]
    v_obj = Z[idx_obj]

    # Similitud de coseno directa [0, 1]
    norm_obj = np.linalg.norm(v_obj)
    norms = np.linalg.norm(Z, axis=1)
    denom = np.where((norms * norm_obj) == 0, 1.0, norms * norm_obj)
    cos_sim = np.clip((Z @ v_obj) / denom, 0.0, 1.0)

    # Similitud euclídea calibrada (punto intermedio: Top 1-3 en 82-90%, Top 10 en 65-73%)
    dists = np.linalg.norm(Z - v_obj, axis=1)
    dist_norm = dists / np.sqrt(max(1, len(cols_vector)))
    euc_sim = np.exp(-0.35 * dist_norm)

    if "Híbrido" in metodo_sim:
        pool["Similitud"] = (0.60 * cos_sim + 0.40 * euc_sim) * 100.0
    elif "Coseno" in metodo_sim:
        pool["Similitud"] = (cos_sim ** 1.15) * 100.0
    else:
        pool["Similitud"] = euc_sim * 100.0

    similares = (
        pool[pool["Jugador"] != jug_obj]
        .sort_values(by=["Similitud", "Nota"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )

    if similares.empty:
        st.info("No se encontraron jugadores similares con los filtros actuales.")
        return

    top1 = similares.iloc[0]
    st.markdown(f"""
    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; background:#141418; border:1px solid #26262d; border-left:4px solid {RED}; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0;">
        <div style="display:flex; align-items:center; gap:14px;">
            {img_escudo_html(eq_obj_actual, 44)}
            <div>
                <div style="font-size:0.74rem; color:#8b8b95; text-transform:uppercase; letter-spacing:0.8px;">Perfil de referencia · {pos_obj}</div>
                <div style="font-family:'Oswald',sans-serif; font-size:1.5rem; color:#ffffff; line-height:1.1;">{jug_obj.upper()}</div>
                <div style="font-size:0.8rem; color:#a0a0a8;">{row_obj['Equipo']} · {int(row_obj['Minutos'])}' jugados · Nota {row_obj['Nota']:.2f}</div>
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:0.74rem; color:#8b8b95; text-transform:uppercase; letter-spacing:0.8px;">Match más cercano</div>
            <div style="font-size:1.15rem; font-weight:800; color:#10b981;">{top1['Jugador']} ({top1['Similitud']:.1f}%)</div>
            <div style="font-size:0.78rem; color:#8b8b95;">{_club_actual(top1['Equipo'])} · {int(top1['Minutos'])}'</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabla de Ranking de Similares ──
    st.markdown('<div class="section-header">🧬 Ranking de Jugadores Similares</div>', unsafe_allow_html=True)
    cols_tabla = ["Jugador", "Equipo", "Posicion", "Minutos", "Nota", "Similitud"] + cols_vector[:6]
    df_tbl = similares[cols_tabla].copy()
    df_tbl.insert(0, "#", df_tbl.index + 1)
    df_tbl.insert(
        df_tbl.columns.get_loc("Equipo"),
        "Escudo",
        df_tbl["Equipo"].map(lambda x: escudo_base64(_club_actual(x))),
    )
    df_tbl = df_tbl.rename(columns={"Posicion": "Pos", "Minutos": "Min'", **mapa_etiquetas})

    fmt_sim = {"Nota": "{:.2f}", "Similitud": "{:.1f}%"}
    for cv in cols_vector[:6]:
        etq_c = mapa_etiquetas[cv]
        fmt_sim[etq_c] = "{:.1f}%" if "%" in etq_c else "{:.2f}"

    _barra_acceso_ficha(df_tbl["Jugador"].tolist(), key_prefix="sim_ficha_rapida")

    st.dataframe(
        df_tbl.style.format(fmt_sim)
        .set_properties(subset=["#"], **{"color": RED, "font-weight": "bold"})
        .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
        .set_properties(subset=["Similitud"], **{"color": "#10b981", "font-weight": "bold"})
        .set_properties(subset=["Nota"], **{"color": "#cfb45e", "font-weight": "bold"}),
        column_config={"Escudo": config_columna_escudo("")},
        hide_index=True,
        width="stretch",
        height=min(430, (len(df_tbl) * 35) + 42),
    )

    # ── Comparación Visual Directa (Radar Superpuesto + Tabla Mano a Mano) ──
    st.markdown('<div class="section-header">📡 Comparativa Directa de Perfil</div>', unsafe_allow_html=True)
    opciones_comp = [f"#{i+1} · {r['Jugador']} ({_club_actual(r['Equipo'])}) — {r['Similitud']:.1f}%" for i, r in similares.iterrows()]
    sel_gemelo = st.selectbox("Elegí un jugador del ranking para superponer su radar", opciones_comp, key="sim_gemelo_sel")
    idx_gemelo = opciones_comp.index(sel_gemelo)
    row_gemelo = similares.iloc[idx_gemelo]
    jug_gemelo = row_gemelo["Jugador"]

    col_rad, col_det = st.columns([1.35, 1.0])

    with col_rad:
        categorias_rad = [mapa_etiquetas[c] for c in cols_vector]
        fig_rad = go.Figure()

        for nombre_p, row_p, color_p in [
            (jug_obj, pool.iloc[idx_obj], RED),
            (jug_gemelo, row_gemelo, "#3b82f6"),
        ]:
            vals_pct = []
            vals_reales = []
            for cv in cols_vector:
                serie = pool[cv]
                val = float(row_p[cv])
                pct = float((serie <= val).mean() * 100.0) if len(serie) > 1 else 50.0
                vals_pct.append(round(pct, 1))
                vals_reales.append(val)

            fig_rad.add_trace(go.Scatterpolar(
                r=vals_pct + [vals_pct[0]],
                theta=categorias_rad + [categorias_rad[0]],
                fill="toself",
                name=nombre_p,
                line=dict(color=color_p, width=2.5),
                customdata=vals_reales + [vals_reales[0]],
                hovertemplate="<b>%{theta}</b><br>Percentil: %{r:.0f}<br>Valor: %{customdata:.2f}<extra></extra>",
            ))

        radar_layout = {
            **PLOT_LAYOUT,
            "margin": dict(l=75, r=75, t=65, b=55),
            "height": 470,
            "polar": dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID, tickfont=dict(size=9, color=AXIS_TXT)),
                angularaxis=dict(gridcolor=GRID, tickfont=dict(size=10.5, color="#ececf0")),
            ),
            "legend": dict(orientation="h", y=1.14, x=0.5, xanchor="center", font=dict(size=12, color="#ffffff")),
        }
        fig_rad.update_layout(**radar_layout)
        st.plotly_chart(fig_rad, width="stretch")

    with col_det:
        filas_mano = [
            {"Métrica": "Club", jug_obj: _club_actual(row_obj["Equipo"]), jug_gemelo: _club_actual(row_gemelo["Equipo"])},
            {"Métrica": "Minutos", jug_obj: str(int(row_obj["Minutos"])), jug_gemelo: str(int(row_gemelo["Minutos"]))},
            {"Métrica": "Nota SofaScore", jug_obj: f"{row_obj['Nota']:.2f}", jug_gemelo: f"{row_gemelo['Nota']:.2f}"},
        ]
        row_obj_vec = pool.iloc[idx_obj]
        for cv in cols_vector:
            etq_m = mapa_etiquetas[cv]
            fmt_m = "{:.1f}%" if "%" in etq_m else "{:.2f}"
            filas_mano.append({
                "Métrica": etq_m,
                jug_obj: fmt_m.format(float(row_obj_vec[cv])),
                jug_gemelo: fmt_m.format(float(row_gemelo[cv])),
            })

        df_mano = pd.DataFrame(filas_mano)
        st.dataframe(
            df_mano.style.set_properties(subset=[jug_obj], **{"color": "#ff6b81", "font-weight": "bold"})
            .set_properties(subset=[jug_gemelo], **{"color": "#60a5fa", "font-weight": "bold"}),
            hide_index=True,
            width="stretch",
            height=(len(df_mano) * 35) + 42,
        )


def render_jugadores(df_jug: pd.DataFrame, df_tiros: pd.DataFrame, periodo: str = "Temporada Completa"):
    if df_jug.empty:
        st.warning("No hay datos de jugadores para el período seleccionado.")
        return

    tiene_avanzadas = (periodo == "Torneo Clausura") and (df_jug["expectedGoals"].fillna(0).sum() > 0)

    # Sub-navegación con carga diferida (solo ejecuta la vista activa)
    sub_vista = st.radio(
        "Vista de jugadores",
        options=[
            "📋 Tablas y Rankings",
            "🔎 Ficha de Jugador",
            "🎯 Rendimiento por Partido",
            "⚔️ Comparador",
            "🧬 Jugadores Similares",
            "🏆 Líderes por Fecha",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="jug_subvista_nav",
    )

    # =========================================================================
    # VISTA 1: TABLAS Y RANKINGS
    # =========================================================================
    if sub_vista == "📋 Tablas y Rankings":
        f1, f2, f3, f4 = st.columns([1.4, 1.3, 1.3, 1.2])
        equipos_disp = ["Todos los equipos"] + sorted(df_jug["equipo"].dropna().unique())
        posiciones_disp = ["Todas las posiciones"] + sorted(df_jug["posicion_desc"].dropna().unique())

        with f1:
            club_sel = st.selectbox("Club", equipos_disp, key="jug_club_filt")
        with f2:
            pos_sel = st.selectbox("Posición", posiciones_disp, key="jug_pos_filt")
        with f3:
            categorias = ["General (Todas)", "Ataque", "Creación y Pases", "Defensa y Duelos", "Arqueros"]
            cat_sel = st.selectbox("Bloque de métricas", categorias, key="jug_cat_filt")
        with f4:
            modo_val = st.radio("Valores", ["Totales", "Cada 90'"], horizontal=True, key="jug_modo_val")

        d_sub = df_jug if club_sel == "Todos los equipos" else df_jug[df_jug["equipo"] == club_sel]

        df_agg = _agregar_jugadores(d_sub)
        if not df_agg.empty and pos_sel != "Todas las posiciones":
            df_agg = df_agg[df_agg["Posicion"] == pos_sel].copy()

        if df_agg.empty:
            st.info("No hay jugadores con minutos registrados para ese filtro.")
        else:
            max_min = int(df_agg["Minutos"].max())
            default_min = 0 if club_sel != "Todos los equipos" else min(270, max_min // 3)
            min_minutos = st.slider(
                "Mínimo de minutos jugados",
                0,
                max(10, max_min),
                default_min,
                step=30,
                help="Para rankings 'Cada 90'' se recomienda filtrar al menos 270 minutos (3 partidos completos) para evitar valores extremos por muestras chicas.",
            )

            es_p90 = modo_val == "Cada 90'"
            if es_p90 and min_minutos < 180 and club_sel == "Todos los equipos":
                st.caption("💡 Tip: en modo **Cada 90'**, subí el mínimo a 180'-270' para evitar que suplentes con pocos minutos lideren el ranking.")

            df_f = df_agg[df_agg["Minutos"] >= min_minutos].copy()
            if df_f.empty:
                st.warning("Ningún jugador supera ese mínimo de minutos. Bajá el deslizador.")
            else:
                if es_p90:
                    cols_escalar = [
                        "Goles", "Asist", "xG", "xGOT", "xA", "Tiros", "Al_Arco",
                        "Oc_Falladas", "Oc_Creadas", "Pases_Clave", "Pases_Ok",
                        "Regates_Ok", "Dist_Prog", "Cond_Prog", "Quites_Ok",
                        "Intercep", "Recup", "Despejes", "Perdidas", "Atajadas",
                        "Goles_Rec", "Goles_Evit", "Ataj_Area",
                    ]
                    for c in cols_escalar:
                        if c in df_f.columns:
                            df_f[c] = df_f[c] * df_f["Factor_90"]

                base_cols = ["Jugador", "Equipo", "Posicion", "PJ", "Titular", "Minutos", "Nota"]
                if cat_sel == "General (Todas)":
                    if tiene_avanzadas:
                        extra = [
                            "Goles", "xG", "xGOT", "Asist", "xA", "Tiros", "Al_Arco", "Oc_Creadas", "Oc_Falladas",
                            "Pases_Clave", "Pases_Pct", "Cond_Prog", "Regates_Ok", "Perdidas",
                            "Quites_Ok", "Intercep", "Recup", "Despejes", "Duelos_Pct", "Aereos_Pct",
                            "Atajadas", "Goles_Rec", "Goles_Evit",
                        ]
                    else:
                        extra = [
                            "Goles", "Asist", "Tiros", "Al_Arco", "Oc_Creadas", "Oc_Falladas",
                            "Pases_Clave", "Pases_Pct", "Regates_Ok", "Perdidas",
                            "Quites_Ok", "Intercep", "Recup", "Despejes", "Duelos_Pct", "Aereos_Pct",
                            "Atajadas", "Goles_Rec",
                        ]
                    orden_col = "Nota"
                elif cat_sel == "Ataque":
                    extra = ["Goles", "xG", "xGOT", "Tiros", "Al_Arco", "Oc_Falladas"] if tiene_avanzadas else ["Goles", "Tiros", "Al_Arco", "Oc_Falladas"]
                    orden_col = "Goles"
                elif cat_sel == "Creación y Pases":
                    extra = ["Asist", "xA", "Pases_Clave", "Oc_Creadas", "Pases_Pct", "Cond_Prog", "Regates_Ok", "Perdidas"] if tiene_avanzadas else ["Asist", "Pases_Clave", "Oc_Creadas", "Pases_Pct", "Regates_Ok", "Perdidas"]
                    orden_col = "Pases_Clave"
                elif cat_sel == "Defensa y Duelos":
                    extra = ["Quites_Ok", "Intercep", "Recup", "Despejes", "Duelos_Pct", "Aereos_Pct", "Perdidas"]
                    orden_col = "Recup"
                else:
                    df_f = df_f[df_f["Atajadas"] > 0] if pos_sel == "Todas las posiciones" else df_f
                    extra = ["Atajadas", "Goles_Rec", "Goles_Evit", "Pen_Ataj"] if tiene_avanzadas else ["Atajadas", "Goles_Rec", "Pen_Ataj"]
                    orden_col = "Atajadas"

                cols_finales = [c for c in (base_cols + extra) if c in df_f.columns]
                df_show = df_f[cols_finales].sort_values([orden_col, "Minutos"], ascending=[False, False]).reset_index(drop=True)
                df_show.insert(0, "#", df_show.index + 1)

                renombres = {
                    "Posicion": "Pos", "Al_Arco": "Al Arco", "Oc_Falladas": "Oc. Falladas",
                    "Oc_Creadas": "Oc. Creadas", "Pases_Clave": "Pases Clave", "Pases_Pct": "Pases %",
                    "Cond_Prog": "Cond. Prog.", "Regates_Ok": "Regates", "Perdidas": "Pérdidas",
                    "Quites_Ok": "Quites", "Intercep": "Intercep.", "Recup": "Recuperac.",
                    "Duelos_Pct": "Duelos %", "Aereos_Pct": "Aéreos %", "Goles_Rec": "Goles Rec.",
                    "Goles_Evit": "Goles Evit.", "Pen_Ataj": "Pen. Ataj.",
                }
                df_show = df_show.rename(columns=renombres)
                df_show.insert(
                    df_show.columns.get_loc("Equipo"),
                    "Escudo",
                    df_show["Equipo"].map(lambda x: escudo_base64(_club_actual(x))),
                )

                fmt = {"Nota": "{:.2f}", "Pases %": "{:.1f}%", "Duelos %": "{:.1f}%", "Aéreos %": "{:.1f}%"}
                cols_dec = ["xG", "xGOT", "xA", "Goles Evit."]
                if es_p90:
                    cols_dec += ["Goles", "Asist", "Tiros", "Al Arco", "Oc. Falladas", "Oc. Creadas", "Pases Clave", "Cond. Prog.", "Regates", "Pérdidas", "Quites", "Intercep.", "Recuperac.", "Despejes", "Atajadas", "Goles Rec."]
                else:
                    for ci in ["Goles", "Asist", "Tiros", "Al Arco", "Oc. Falladas", "Oc. Creadas", "Pases Clave", "Cond. Prog.", "Regates", "Pérdidas", "Quites", "Intercep.", "Recuperac.", "Despejes", "Atajadas", "Goles Rec.", "Pen. Ataj."]:
                        if ci in df_show.columns:
                            df_show[ci] = df_show[ci].fillna(0).round(0).astype(int)

                for cd in cols_dec:
                    if cd in df_show.columns:
                        fmt[cd] = "{:.2f}"

                _barra_acceso_ficha(df_show["Jugador"].tolist(), key_prefix="rank_ficha_rapida")

                st.dataframe(
                    df_show.style.format(fmt)
                    .set_properties(subset=["#"], **{"color": RED, "font-weight": "bold"})
                    .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
                    .set_properties(subset=["Nota"], **{"color": "#cfb45e", "font-weight": "bold"}),
                    column_config={"Escudo": config_columna_escudo("")},
                    hide_index=True,
                    width="stretch",
                    height=min(680, (len(df_show) * 35) + 42),
                )

    # =========================================================================
    # VISTA 2: FICHA DE JUGADOR
    # =========================================================================
    elif sub_vista == "🔎 Ficha de Jugador":
        cf1, cf2 = st.columns([1.5, 2])
        equipos_ficha_opts = ["Todos"] + sorted(df_jug["equipo"].dropna().unique())
        if st.session_state.get("ficha_jug_eq") not in equipos_ficha_opts:
            st.session_state["ficha_jug_eq"] = "Todos"

        with cf1:
            eq_ficha = st.selectbox("Filtrar por club", equipos_ficha_opts, key="ficha_jug_eq")
        d_pool = df_jug if eq_ficha == "Todos" else df_jug[df_jug["equipo"] == eq_ficha]
        d_pool = d_pool[d_pool["minutesPlayed"].fillna(0) > 0]

        jugadores_lista = sorted(d_pool["jugador"].dropna().unique())
        if jugadores_lista and st.session_state.get("ficha_jug_nombre") not in jugadores_lista:
            st.session_state["ficha_jug_nombre"] = jugadores_lista[0]

        with cf2:
            jug_sel = st.selectbox("Seleccioná un jugador", jugadores_lista, key="ficha_jug_nombre")

        dj = d_pool[d_pool["jugador"] == jug_sel].sort_values("fecha_dt").reset_index(drop=True)
        if not dj.empty:
            pj = len(dj)
            tit = int((~dj["suplente"].fillna(True)).sum())
            mins = int(round(dj["minutesPlayed"].sum()))
            nota_m = dj["rating"].mean()
            pos_jugador = (
                dj.groupby("posicion_desc")["minutesPlayed"].sum().idxmax()
                if "posicion_desc" in dj.columns and not dj["posicion_desc"].dropna().empty
                else "Jugador"
            )
            equipos_j = list(dict.fromkeys(dj["equipo"].dropna()))
            eq_actual_j = equipos_j[-1] if equipos_j else ""
            eq_txt_j = " / ".join(equipos_j)

            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:14px; margin:6px 0 14px 0;">
                {img_escudo_html(eq_actual_j, 48)}
                <div>
                    <div style="font-family:'Oswald',sans-serif; font-size:1.75rem; color:#ffffff; line-height:1.05; letter-spacing:0.8px;">
                        {jug_sel.upper()}
                    </div>
                    <div style="font-size:0.82rem; color:#8b8b95;">{eq_txt_j} · {pos_jugador}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if "arquero" in pos_jugador.lower():
                ataj_t = int(dj["saves"].fillna(0).sum())
                grec_t = int(dj["goalsConceded"].fillna(0).sum())
                vallas_j = int((dj["goalsConceded"].fillna(99) == 0).sum())
                gevit_txt = f" · Evitados: {dj['goalsPrevented'].fillna(0).sum():+.2f}" if tiene_avanzadas else ""
                st.markdown(f"""
                <div class="kpi-grid">
                    <div class="kpi-card"><div class="kpi-label">Presencias · {pos_jugador}</div><div class="kpi-value">{pj} PJ · <span style="color:#ED1A3B">{tit} TIT</span></div><div class="kpi-sub">{mins} minutos jugados</div></div>
                    <div class="kpi-card"><div class="kpi-label">Nota Promedio</div><div class="kpi-value" style="color:#cfb45e">{nota_m:.2f}</div><div class="kpi-sub">Calificación SofaScore</div></div>
                    <div class="kpi-card"><div class="kpi-label">Atajadas Totales</div><div class="kpi-value">{ataj_t}</div><div class="kpi-sub">Promedio: {(ataj_t/pj if pj else 0):.2f} por partido</div></div>
                    <div class="kpi-card"><div class="kpi-label">Goles Recibidos</div><div class="kpi-value">{grec_t}</div><div class="kpi-sub">Vallas invictas: {vallas_j}{gevit_txt}</div></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                goles_t = int(dj["goals"].fillna(0).sum())
                asist_t = int(dj["goalAssist"].fillna(0).sum())
                recup_t = int(dj["ballRecovery"].fillna(0).sum())
                quites_t = int(dj["wonTackle"].fillna(0).sum())

                if "defensor" in pos_jugador.lower():
                    st.markdown(f"""
                    <div class="kpi-grid">
                        <div class="kpi-card"><div class="kpi-label">Presencias · {pos_jugador}</div><div class="kpi-value">{pj} PJ · <span style="color:#ED1A3B">{tit} TIT</span></div><div class="kpi-sub">{mins} minutos jugados</div></div>
                        <div class="kpi-card"><div class="kpi-label">Nota Promedio</div><div class="kpi-value" style="color:#cfb45e">{nota_m:.2f}</div><div class="kpi-sub">Calificación SofaScore</div></div>
                        <div class="kpi-card"><div class="kpi-label">Recuperaciones / Quites</div><div class="kpi-value">{recup_t} · <span style="font-size:1.5rem; color:#8b8b95">({quites_t} quites)</span></div><div class="kpi-sub">Intercepciones: {int(dj['interceptionWon'].fillna(0).sum())}</div></div>
                        <div class="kpi-card"><div class="kpi-label">Duelos Aéreos / Despejes</div><div class="kpi-value">{int(dj['aerialWon'].fillna(0).sum())} · <span style="font-size:1.5rem; color:#8b8b95">({int(dj['totalClearance'].fillna(0).sum())} desp.)</span></div><div class="kpi-sub">Goles: {goles_t} · Asist: {asist_t}</div></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    xg_sub = f" · xG: {dj['expectedGoals'].fillna(0).sum():.2f}" if tiene_avanzadas else ""
                    xa_sub = f" · xA: {dj['expectedAssists'].fillna(0).sum():.2f}" if tiene_avanzadas else ""
                    st.markdown(f"""
                    <div class="kpi-grid">
                        <div class="kpi-card"><div class="kpi-label">Presencias · {pos_jugador}</div><div class="kpi-value">{pj} PJ · <span style="color:#ED1A3B">{tit} TIT</span></div><div class="kpi-sub">{mins} minutos jugados</div></div>
                        <div class="kpi-card"><div class="kpi-label">Nota Promedio</div><div class="kpi-value" style="color:#cfb45e">{nota_m:.2f}</div><div class="kpi-sub">Calificación SofaScore</div></div>
                        <div class="kpi-card"><div class="kpi-label">Goles</div><div class="kpi-value">{goles_t}</div><div class="kpi-sub">Cada 90': {(goles_t*90/mins if mins else 0):.2f}{xg_sub}</div></div>
                        <div class="kpi-card"><div class="kpi-label">Asistencias</div><div class="kpi-value">{asist_t}</div><div class="kpi-sub">Pases clave: {int(dj['keyPass'].fillna(0).sum())}{xa_sub}</div></div>
                    </div>
                    """, unsafe_allow_html=True)

            # Evolución de nota
            st.markdown('<div class="section-header">Evolución de Rendimiento (Nota por Partido)</div>', unsafe_allow_html=True)
            multi_torneo_j = dj["torneo"].nunique() > 1 if "torneo" in dj.columns else False

            def _etiqueta_nota(r):
                pref = ""
                if multi_torneo_j:
                    t_str = str(r.get("torneo", "")).lower()
                    pref = "AP · " if "apertura" in t_str else ("CL · " if "clausura" in t_str else f"{str(r.get('torneo', ''))[:3].upper()} · ")
                inst = (
                    f"F{int(r['ronda_num'])}"
                    if not bool(r.get("es_playoff", False))
                    else str(r.get("instancia", r.get("fase", "PO")))
                )
                return f"{pref}{inst} vs {str(r['rival'])[:12]}"

            dj["Etiqueta"] = dj.apply(_etiqueta_nota, axis=1)
            fig_nota = go.Figure(go.Scatter(
                x=dj["Etiqueta"],
                y=dj["rating"].round(2),
                mode="lines+markers+text",
                text=dj["rating"].round(1),
                textposition="top center",
                line=dict(color=RED, width=3),
                marker=dict(size=9, color="#cfb45e", line=dict(width=1.5, color="#0a0a0c")),
                textfont=dict(size=10.5, color="#ececf0"),
                customdata=dj["minutesPlayed"].round(0).astype(int),
                hovertemplate="<b>%{x}</b><br>Nota: %{y:.2f}<br>Minutos: %{customdata}'<extra></extra>",
            ))
            fig_nota.add_hline(y=dj["rating"].mean(), line=dict(color=GRAY, dash="dash", width=1))
            fig_nota.update_layout(**PLOT_LAYOUT, height=320, yaxis=dict(range=[5.0, 10.2]))
            _estilizar_ejes(fig_nota)
            fig_nota.update_xaxes(
                tickangle=-35,
                type="category",
                categoryorder="array",
                categoryarray=dj["Etiqueta"].tolist(),
            )
            st.plotly_chart(fig_nota, width="stretch")

            # Perfil de Remates en español
            tiros_j = df_tiros[df_tiros["jugador"] == jug_sel].copy() if not df_tiros.empty and "jugador" in df_tiros.columns else pd.DataFrame()
            if not tiros_j.empty and tiene_avanzadas:
                st.markdown('<div class="section-header">Perfil de Definición y Remates</div>', unsafe_allow_html=True)
                ct1, ct2 = st.columns(2)
                with ct1:
                    tiros_j["Zona"] = (
                        tiros_j["zona_arco"].astype(str).str.lower()
                        .map(TRADUCCION_ZONA)
                        .fillna(tiros_j["zona_arco"].astype(str).str.capitalize())
                    )
                    df_z = tiros_j.groupby("Zona", as_index=False).agg(Remates=("xg", "count"), Goles=("es_gol", "sum"), xG=("xg", "sum"), xGOT=("xgot", "sum")).sort_values("Remates", ascending=False)
                    df_z["Goles"] = df_z["Goles"].astype(int)
                    st.dataframe(df_z.style.format({"xG": "{:.2f}", "xGOT": "{:.2f}"}), hide_index=True, width="stretch")
                with ct2:
                    tiros_j["Perfil"] = (
                        tiros_j["parte_cuerpo"].astype(str).str.lower()
                        .map(TRADUCCION_CUERPO)
                        .fillna(tiros_j["parte_cuerpo"].astype(str).str.capitalize())
                    )
                    df_c = tiros_j.groupby("Perfil", as_index=False).agg(Remates=("xg", "count"), Goles=("es_gol", "sum"), xG=("xg", "sum")).sort_values("Remates", ascending=False)
                    df_c["Goles"] = df_c["Goles"].astype(int)
                    st.dataframe(df_c.style.format({"xG": "{:.2f}"}), hide_index=True, width="stretch")

            # Registro partido a partido + Conector directo a Rendimiento por Partido
            st.markdown('<div class="section-header">Registro Partido a Partido</div>', unsafe_allow_html=True)
            dj["Instancia"] = dj.apply(
                lambda r: f"Fecha {int(r['ronda_num'])}"
                if not bool(r.get("es_playoff", False))
                else str(r.get("instancia", r["fase"])),
                axis=1,
            )
            dj["Label_Rendimiento"] = dj.apply(_formatear_etiqueta_partido_jug, axis=1)

            dj_rev = dj.iloc[::-1].reset_index(drop=True)
            if not dj_rev.empty:
                c_rs, c_rb = st.columns([3.5, 1])
                with c_rs:
                    part_rend_sel = st.selectbox(
                        "Abrir desglose completo y remates de un partido",
                        dj_rev["Label_Rendimiento"].tolist(),
                        key=f"ficha_jug_ir_rend_{jug_sel}",
                        label_visibility="collapsed",
                    )
                fila_rend = dj_rev[dj_rev["Label_Rendimiento"] == part_rend_sel].iloc[0]
                with c_rb:
                    st.button(
                        "🎯 Ver en Partido",
                        key=f"ficha_jug_ir_rend_btn_{jug_sel}",
                        width="stretch",
                        on_click=_ir_a_rendimiento_partido,
                        args=(fila_rend["equipo"], jug_sel, part_rend_sel),
                    )

            base_log = ["fecha", "torneo", "Instancia", "equipo", "rival", "minutesPlayed", "rating"]
            if "arquero" in pos_jugador.lower():
                pos_cols = ["saves", "goalsConceded", "accuratePass"]
                if tiene_avanzadas:
                    pos_cols.insert(2, "goalsPrevented")
            elif "defensor" in pos_jugador.lower():
                pos_cols = ["wonTackle", "interceptionWon", "ballRecovery", "totalClearance", "duelWon", "aerialWon", "possessionLostCtrl", "goals", "goalAssist"]
            elif "mediocampista" in pos_jugador.lower():
                pos_cols = ["accuratePass", "keyPass", "goalAssist", "ballRecovery", "wonTackle", "wonContest", "possessionLostCtrl", "goals"]
                if tiene_avanzadas:
                    pos_cols.insert(3, "expectedAssists")
            else:
                pos_cols = ["goals", "onTargetScoringAttempt", "goalAssist", "keyPass", "wonContest"]
                if tiene_avanzadas:
                    pos_cols.insert(1, "expectedGoals")
                    pos_cols.insert(2, "expectedGoalsOnTarget")
                    pos_cols.insert(5, "expectedAssists")

            cols_log = [c for c in (base_log + pos_cols) if c in dj_rev.columns]
            log_show = dj_rev[cols_log].copy()

            cols_enteras_log = [
                "minutesPlayed", "saves", "goalsConceded", "accuratePass",
                "wonTackle", "interceptionWon", "ballRecovery", "totalClearance",
                "duelWon", "aerialWon", "possessionLostCtrl", "goals", "goalAssist",
                "keyPass", "wonContest", "onTargetScoringAttempt",
            ]
            for ce in cols_enteras_log:
                if ce in log_show.columns:
                    log_show[ce] = log_show[ce].fillna(0).round(0).astype(int)

            ren_log = {
                "fecha": "Fecha", "torneo": "Torneo", "equipo": "Club", "rival": "Rival",
                "minutesPlayed": "Min'", "rating": "Nota", "goals": "Goles",
                "expectedGoals": "xG", "expectedGoalsOnTarget": "xGOT",
                "goalAssist": "Asist.", "expectedAssists": "xA",
                "keyPass": "Pases Clave", "ballRecovery": "Recup.", "wonTackle": "Quites",
                "interceptionWon": "Intercep.", "totalClearance": "Despejes",
                "duelWon": "Duelos Gan.", "aerialWon": "Aéreos Gan.", "accuratePass": "Pases Ok",
                "wonContest": "Regates", "possessionLostCtrl": "Pérdidas",
                "onTargetScoringAttempt": "Al Arco", "saves": "Atajadas",
                "goalsConceded": "Goles Rec.", "goalsPrevented": "Goles Evit.",
            }
            log_show = log_show.rename(columns=ren_log)
            fmt_log = {"Nota": "{:.2f}"}
            for dec_c in ["xG", "xGOT", "xA", "Goles Evit."]:
                if dec_c in log_show.columns:
                    fmt_log[dec_c] = "{:.2f}"

            log_show_tbl = agregar_columna_escudo(log_show, col_equipo="Rival")
            st.dataframe(
                log_show_tbl.style.format(fmt_log),
                column_config={"Escudo": config_columna_escudo("")},
                hide_index=True,
                width="stretch",
            )

    # =========================================================================
    # VISTA 3: RENDIMIENTO POR PARTIDO (ESTADÍSTICAS COMPLETAS + REMATES)
    # =========================================================================
    elif sub_vista == "🎯 Rendimiento por Partido":
        _render_rendimiento_partido(df_jug, df_tiros, tiene_avanzadas)

    # =========================================================================
    # VISTA 4: COMPARADOR
    # =========================================================================
    elif sub_vista == "⚔️ Comparador":
        df_base_comp = _agregar_jugadores(df_jug)
        df_base_comp = df_base_comp[df_base_comp["Minutos"] >= 90].copy()

        pos_comp = st.selectbox(
            "Posición a comparar (adapta los ejes del radar y métricas clave)",
            sorted(df_base_comp["Posicion"].unique()),
            key="comp_jug_pos",
        )
        pool_comp = df_base_comp[df_base_comp["Posicion"] == pos_comp].copy()
        pool_comp["Label"] = pool_comp["Jugador"] + " (" + pool_comp["Equipo"] + ")"
        opciones_j = sorted(pool_comp["Label"].tolist())

        sel_jugs = st.multiselect("Elegí 2 o más jugadores", opciones_j, default=opciones_j[:2] if len(opciones_j) >= 2 else opciones_j)

        if len(sel_jugs) < 2:
            st.info("Seleccioná al menos 2 jugadores para activar la comparativa.")
        else:
            badges_j = []
            for l in sel_jugs:
                rj_b = pool_comp[pool_comp["Label"] == l].iloc[0]
                eq_b = _club_actual(rj_b["Equipo"])
                badges_j.append(
                    f'<div style="display:inline-flex; align-items:center; gap:8px; background:#17171c; border:1px solid #26262d; padding:6px 14px; border-radius:999px;">'
                    f'{img_escudo_html(eq_b, 24)}<span style="font-weight:700; color:#ffffff; font-size:0.86rem;">{rj_b["Jugador"]}</span></div>'
                )
            st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:10px; margin:6px 0 14px 0;">{"".join(badges_j)}</div>', unsafe_allow_html=True)

            pos_low = pos_comp.lower()
            if "arquero" in pos_low:
                metricas_radar = [
                    ("Atajadas / 90'", "Atajadas"),
                    ("Salidas / 90'", "Salidas_Arq"),
                    ("Pases Ok / 90'", "Pases_Ok"),
                    ("Aéreos / 90'", "Aereos_Ok"),
                ]
                if tiene_avanzadas:
                    metricas_radar.insert(1, ("Goles Evitados / 90'", "Goles_Evit"))
            elif "defensor" in pos_low:
                metricas_radar = [
                    ("Quites / 90'", "Quites_Ok"),
                    ("Intercepciones / 90'", "Intercep"),
                    ("Recuperaciones / 90'", "Recup"),
                    ("Despejes / 90'", "Despejes"),
                    ("Duelos Gan. / 90'", "Duelos_Ok"),
                    ("Aéreos Gan. / 90'", "Aereos_Ok"),
                ]
            elif "mediocampista" in pos_low:
                metricas_radar = [
                    ("Pases Clave / 90'", "Pases_Clave"),
                    ("Asistencias / 90'", "Asist"),
                    ("Regates / 90'", "Regates_Ok"),
                    ("Recuperaciones / 90'", "Recup"),
                    ("Quites / 90'", "Quites_Ok"),
                    ("Duelos Gan. / 90'", "Duelos_Ok"),
                ]
                if tiene_avanzadas:
                    metricas_radar.insert(2, ("xA / 90'", "xA"))
                    metricas_radar.insert(3, ("Cond. Prog. / 90'", "Cond_Prog"))
            else:
                metricas_radar = [
                    ("Goles / 90'", "Goles"),
                    ("Tiros al Arco / 90'", "Al_Arco"),
                    ("Asistencias / 90'", "Asist"),
                    ("Pases Clave / 90'", "Pases_Clave"),
                    ("Regates / 90'", "Regates_Ok"),
                    ("Aéreos Gan. / 90'", "Aereos_Ok"),
                ]
                if tiene_avanzadas:
                    metricas_radar.insert(1, ("xG / 90'", "xG"))
                    metricas_radar.insert(2, ("xGOT / 90'", "xGOT"))
                    metricas_radar.insert(5, ("xA / 90'", "xA"))

            pool_p90 = pool_comp.copy()
            for _, col in metricas_radar:
                if col in pool_p90.columns:
                    pool_p90[f"{col}_p90"] = pool_p90[col] * pool_p90["Factor_90"]

            col_rad, col_tbl = st.columns([1.2, 1])

            with col_rad:
                st.markdown('<div class="section-header">Radar de Percentiles (Cada 90\')</div>', unsafe_allow_html=True)
                categorias_rad = [m[0] for m in metricas_radar if m[1] in pool_p90.columns]
                fig_rad = go.Figure()

                for idx, lbl in enumerate(sel_jugs):
                    row_j = pool_p90[pool_p90["Label"] == lbl].iloc[0]
                    vals_pct = []
                    for _, col in metricas_radar:
                        if col not in pool_p90.columns:
                            continue
                        serie = pool_p90[f"{col}_p90"]
                        val_j = row_j[f"{col}_p90"]
                        pct = float((serie <= val_j).mean() * 100) if len(serie) > 1 else 50.0
                        vals_pct.append(round(pct, 1))

                    fig_rad.add_trace(go.Scatterpolar(
                        r=vals_pct + [vals_pct[0]],
                        theta=categorias_rad + [categorias_rad[0]],
                        fill="toself",
                        name=row_j["Jugador"],
                        line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5),
                    ))

                fig_rad.update_layout(
                    **PLOT_LAYOUT,
                    height=430,
                    polar=dict(
                        bgcolor="rgba(0,0,0,0)",
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID, tickfont=dict(size=9, color=AXIS_TXT)),
                        angularaxis=dict(gridcolor=GRID, tickfont=dict(size=10.5, color="#ececf0")),
                    ),
                    legend=dict(orientation="h", y=1.15, x=0),
                )
                st.plotly_chart(fig_rad, width="stretch")

            with col_tbl:
                st.markdown('<div class="section-header">Valores Reales (Cada 90\')</div>', unsafe_allow_html=True)
                filas_c = [
                    {"Métrica": "Minutos jugados", **{pool_p90[pool_p90["Label"] == l].iloc[0]["Jugador"]: int(pool_p90[pool_p90["Label"] == l].iloc[0]["Minutos"]) for l in sel_jugs}},
                    {"Métrica": "Nota promedio", **{pool_p90[pool_p90["Label"] == l].iloc[0]["Jugador"]: round(float(pool_p90[pool_p90["Label"] == l].iloc[0]["Nota"]), 2) for l in sel_jugs}},
                ]
                for label_m, col in metricas_radar:
                    if f"{col}_p90" not in pool_p90.columns:
                        continue
                    fila = {"Métrica": label_m}
                    for l in sel_jugs:
                        rj = pool_p90[pool_p90["Label"] == l].iloc[0]
                        fila[rj["Jugador"]] = round(float(rj[f"{col}_p90"]), 2)
                    filas_c.append(fila)

                df_c = pd.DataFrame(filas_c)
                st.dataframe(df_c, hide_index=True, width="stretch", height=(len(df_c) * 36) + 42)

    # =========================================================================
    # VISTA 5: JUGADORES SIMILARES
    # =========================================================================
    elif sub_vista == "🧬 Jugadores Similares":
        _render_jugadores_similares(df_jug, tiene_avanzadas)

    # =========================================================================
    # VISTA 6: LÍDERES POR FECHA
    # =========================================================================
    else:
        df_vf = df_jug[df_jug["minutesPlayed"].fillna(0) > 0].copy()
        df_vf["Instancia_Label"] = df_vf.apply(
            lambda r: f"{r['torneo']} · Fecha {int(r['ronda_num'])}"
            if not bool(r.get("es_playoff", False))
            else f"{r['torneo']} · {r.get('instancia', r['fase'])}",
            axis=1,
        )
        orden_inst = (
            df_vf.groupby("Instancia_Label", as_index=False)["fecha_dt"]
            .max()
            .sort_values("fecha_dt", ascending=False)["Instancia_Label"]
            .tolist()
        )

        inst_sel = st.selectbox("Seleccioná la Fecha / Instancia", orden_inst, key="lideres_fecha_sel")
        df_f_act = df_vf[df_vf["Instancia_Label"] == inst_sel].copy()
        df_f_act["Min"] = df_f_act["minutesPlayed"].fillna(0).round(0).astype(int)
        df_f_act["Tiros"] = np.where(
            df_f_act["totalShots"].notna(),
            df_f_act["totalShots"],
            df_f_act["onTargetScoringAttempt"].fillna(0) + df_f_act["shotOffTarget"].fillna(0) + df_f_act["blockedScoringAttempt"].fillna(0),
        )

        pases_tot_f = df_f_act["totalPass"].fillna(0)
        df_f_act["Pases_Pct"] = np.where(pases_tot_f > 0, (df_f_act["accuratePass"].fillna(0) / pases_tot_f) * 100, 0.0)
        duelos_tot_f = df_f_act["duelWon"].fillna(0) + df_f_act["duelLost"].fillna(0)
        df_f_act["Duelos_Pct"] = np.where(duelos_tot_f > 0, (df_f_act["duelWon"].fillna(0) / duelos_tot_f) * 100, 0.0)

        tiene_xg_fecha = df_f_act["expectedGoals"].fillna(0).sum() > 0

        def _tabla_top_posicion(
            sub_pos: pd.DataFrame,
            cols_extra: list,
            renombres_extra: dict,
            cols_decimales: list,
            cols_pct: list,
            key_prefix: str,
        ):
            if sub_pos.empty:
                return None
            top = sub_pos.sort_values(by=["rating", "Min"], ascending=[False, False]).reset_index(drop=True)
            top.insert(0, "#", top.index + 1)
            cols_usar = ["#", "jugador", "equipo", "Min", "rating"] + [c for c in cols_extra if c in top.columns]
            out = top[cols_usar].copy()
            out = out.rename(columns={"jugador": "Jugador", "equipo": "Club", "Min": "Min'", "rating": "Nota", **renombres_extra})
            out = agregar_columna_escudo(out, col_equipo="Club")

            fmt_pos = {"Nota": "{:.2f}"}
            for col_name in out.columns:
                if col_name in ["#", "Jugador", "Escudo", "Club", "Min'", "Nota"]:
                    continue
                if col_name in cols_pct:
                    fmt_pos[col_name] = "{:.1f}%"
                elif col_name in cols_decimales:
                    fmt_pos[col_name] = "{:+.2f}" if col_name == "Goles Evit." else "{:.2f}"
                else:
                    out[col_name] = out[col_name].fillna(0).round(0).astype(int)

            _barra_acceso_ficha(out["Jugador"].tolist(), key_prefix=key_prefix)

            alto_visible = min(392, (len(out) * 35) + 42)
            st.dataframe(
                out.style.format(fmt_pos)
                .set_properties(subset=["#"], **{"color": RED, "font-weight": "bold"})
                .set_properties(subset=["Jugador"], **{"font-weight": "bold"})
                .set_properties(subset=["Nota"], **{"color": "#cfb45e", "font-weight": "bold"}),
                column_config={"Escudo": config_columna_escudo("")},
                hide_index=True,
                width="stretch",
                height=alto_visible,
            )

        st.markdown('<div class="section-header">🧤 Arqueros de la Fecha</div>', unsafe_allow_html=True)
        df_arq = df_f_act[df_f_act["posicion_desc"].str.contains("arquero", case=False, na=False)]
        cols_arq = ["saves", "goalsConceded"]
        if tiene_xg_fecha:
            cols_arq.append("goalsPrevented")
        _tabla_top_posicion(
            df_arq,
            cols_arq,
            {"saves": "Atajadas", "goalsConceded": "Goles Rec.", "goalsPrevented": "Goles Evit."},
            ["Goles Evit."],
            [],
            key_prefix="lid_arq_ficha",
        )

        st.markdown('<div class="section-header">🛡️ Defensores de la Fecha</div>', unsafe_allow_html=True)
        df_def = df_f_act[df_f_act["posicion_desc"].str.contains("defensor", case=False, na=False)]
        _tabla_top_posicion(
            df_def,
            ["goals", "goalAssist", "wonTackle", "interceptionWon", "ballRecovery", "totalClearance", "aerialWon", "Duelos_Pct", "Pases_Pct", "possessionLostCtrl"],
            {
                "goals": "Goles", "goalAssist": "Asist.", "wonTackle": "Quites",
                "interceptionWon": "Intercep.", "ballRecovery": "Recup.",
                "totalClearance": "Despejes", "aerialWon": "Aéreos",
                "Duelos_Pct": "Duelos %", "Pases_Pct": "Pases %", "possessionLostCtrl": "Pérdidas",
            },
            [],
            ["Duelos %", "Pases %"],
            key_prefix="lid_def_ficha",
        )

        st.markdown('<div class="section-header">🎯 Mediocampistas de la Fecha</div>', unsafe_allow_html=True)
        df_med = df_f_act[df_f_act["posicion_desc"].str.contains("mediocampista", case=False, na=False)]
        cols_med = ["goals", "goalAssist", "keyPass", "Pases_Pct", "ballRecovery", "wonTackle", "wonContest", "possessionLostCtrl"]
        if tiene_xg_fecha:
            cols_med.insert(2, "expectedAssists")
        _tabla_top_posicion(
            df_med,
            cols_med,
            {
                "goals": "Goles", "goalAssist": "Asist.", "expectedAssists": "xA",
                "keyPass": "Pases Clave", "Pases_Pct": "Pases %", "ballRecovery": "Recup.",
                "wonTackle": "Quites", "wonContest": "Regates", "possessionLostCtrl": "Pérdidas",
            },
            ["xA"],
            ["Pases %"],
            key_prefix="lid_med_ficha",
        )

        st.markdown('<div class="section-header">⚽ Delanteros de la Fecha</div>', unsafe_allow_html=True)
        df_del = df_f_act[df_f_act["posicion_desc"].str.contains("delantero", case=False, na=False)]
        cols_del = ["goals", "goalAssist", "Tiros", "onTargetScoringAttempt", "keyPass", "wonContest"]
        if tiene_xg_fecha:
            cols_del.insert(1, "expectedGoals")
            cols_del.insert(2, "expectedGoalsOnTarget")
            cols_del.insert(4, "expectedAssists")
        _tabla_top_posicion(
            df_del,
            cols_del,
            {
                "goals": "Goles", "expectedGoals": "xG", "expectedGoalsOnTarget": "xGOT",
                "goalAssist": "Asist.", "expectedAssists": "xA",
                "onTargetScoringAttempt": "Al Arco", "keyPass": "Pases Clave", "wonContest": "Regates",
            },
            ["xG", "xGOT", "xA"],
            [],
            key_prefix="lid_del_ficha",
        )

    if sub_vista != "🧬 Jugadores Similares":
        _render_glosario_jugadores()
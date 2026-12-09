# ⚽ Enciclo LPF

Plataforma web de analítica avanzada, scouting y simulación probabilística para la **Liga Profesional de Fútbol (LPF) 2026** (Apertura, Clausura y Playoffs), desarrollada en Python y Streamlit.

🔗 **App en vivo:** [enciclolpf.streamlit.app](https://enciclolpf.streamlit.app)  
🐦 **Análisis y visualizaciones en X:** [@ChernoSebi](https://x.com/ChernoSebi)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Data-Pandas%20%7C%20Parquet-150458?style=flat&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/Modeling-SciPy%20%7C%20Dixon--Coles-8CAAE6?style=flat)

---

## 📸 Vista previa de la plataforma

> **Nota de configuración:** Guardá las 4 capturas seleccionadas dentro de la carpeta `assets/screenshots/` de tu repositorio con los nombres indicados abajo para que se rendericen automáticamente en GitHub.

### 1. Ficha de Club y Evolución de Rendimiento
![Ficha de Club](assets/screenshots/ficha_club.png)

### 2. Zonas de Peligro, Efectividad en Arco y Pelota Parada (ABP)
![Zonas de Peligro y ABP](assets/screenshots/zonas_abp.png)

### 3. Scouting y Jugadores Similares (Comparativa por Percentiles)
![Jugadores Similares y Radar](assets/screenshots/jugadores_similares.png)

### 4. Simulador Predictivo (Modelo Híbrido xG-Elo + Dixon-Coles)
![Simulador Predictivo](assets/screenshots/simulador.png)

---

## 📊 Módulos de la aplicación

### 1. 🏟️ Clubes, Pelota Parada y Estadísticas (`vistas/equipos.py`)
- **Tablas de rendimiento:** Vista general, de local y de visitante con métricas acumuladas o por partido (`PTS`, `xG`, `xGA`, posesión, ocasiones claras, precisión de pases y duelos).
- **Análisis de Pelota Parada (ABP) y Zonas de Peligro:** Desglose ofensivo y defensivo de acciones a balón parado, efectividad por zona del arco (goles y tasa de conversión), origen de remates y principales rematadores.
- **Explorador bidimensional:** Gráficos de dispersión (`Eje X vs Eje Y`) con líneas de promedio de la liga.
- **Ficha individual de club:** Evolución partido a partido (`xG`, goles y posesión), esquemas tácticos utilizados e historial completo de encuentros (Apertura, Clausura y cruces eliminatorios).
- **Comparador y Buscador de Partidos:** Cruce directo entre clubes y detalle encuentro por encuentro con planillas completas y resumen copiable para redes.

### 2. 🏃 Jugadores y Scouting (`vistas/jugadores.py`)
- **Rankings y filtros:** Segmentación por club, posición, bloque estadístico y normalización **Cada 90'**.
- **Ficha de jugador:** Indicadores adaptados al puesto (arqueros, defensores, mediocampistas y delanteros), evolución de calificación y perfil/mapa de remates.
- **Detalle partido a partido:** Registro individual por fecha y desglose tiro por tiro (`xG`, `xGOT`, zona del arco, parte del cuerpo y situación).
- **Comparador y Jugadores Similares:** Algoritmo de similitud por perfil estadístico, radar de percentiles por posición y líderes destacados de cada jornada.

### 3. 🔮 Simulador Predictivo (`vistas/simulador.py` + `modelo_predictivo.py`)
- **Motor híbrido xG-Elo + Dixon-Coles:** Combina fuerza ofensiva y defensiva basada en goles esperados (`xG`), rating Elo dinámico con ajuste de localía, decaimiento exponencial por forma reciente y corrección de marcadores bajos ($\rho$ estimado por máxima verosimilitud).
- **Armado y validación del 11 titular:** Permite personalizar la formación de cada equipo con detección automática de esquema y validación de equilibrio táctico por líneas (`1 ARQ`, `3–5 DEF`, `2–6 MED`, `1–4 DEL`), recalculando al instante $\lambda$, probabilidades y figuras.
- **Contexto y proyecciones:** Soporte para cancha neutral (Playoffs), penalización manual por bajas/rotación, peso configurable de forma reciente, matriz de resultados exactos, proyección individual de gol/asistencia y resumen listo para copiar.

---

## 🔗 Navegación directa por URL

La aplicación soporta parámetros en la URL para abrir directamente la ficha de un club o un jugador específico:

- **Ficha de club:** `https://enciclolpf.streamlit.app/?club=River%20Plate`
- **Ficha de jugador:** `https://enciclolpf.streamlit.app/?jugador=Nombre%20Apellido`

---

## 🗂️ Estructura del repositorio

```text
cherno559/enciclo_lpf/
├── app.py                     # Punto de entrada, filtros globales, routing y query params
├── modelo_predictivo.py       # Motor xG-Elo bivariado, Dixon-Coles y proyección de jugadores
├── tema_enciclo.py            # Identidad visual, estilos CSS, header y footer
├── escudos_helper.py          # Mapeo, caché en base64 y renderizado de escudos
├── preparar_datos.py          # Pipeline de limpieza, normalización y exportación a Parquet
├── requirements.txt           # Dependencias del proyecto
├── vistas/
│   ├── equipos.py             # Vistas de clubes, ABP, comparador e historial de partidos
│   ├── jugadores.py           # Vistas de scouting, similitud, radar y fichas individuales
│   └── simulador.py           # Interfaz del simulador y armado de alineaciones
├── datos/
│   ├── equipos.parquet        # Métricas agregadas por equipo y partido
│   ├── jugadores.parquet      # Rendimiento individual por partido
│   └── tiros.parquet          # Registro espacial y contextual de remates
└── assets/
    ├── escudos/               # Escudos de los clubes de la LPF (96x96 px)
    └── screenshots/           # Capturas de pantalla de la interfaz
```

---

## ⚙️ Datos, metodología e instalación local

Los registros partido a partido (Apertura, Clausura y Playoffs 2026) se procesan mediante un pipeline ETL propio (`preparar_datos.py`), excluyendo definiciones por penales de las métricas de tiempo regular, y se almacenan en formato **Parquet** dentro de `datos/` para optimizar los tiempos de lectura y memoria en Streamlit.

### Ejecución local

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/cherno559/enciclo_lpf.git
   cd enciclo_lpf
   ```

2. **Crear y activar el entorno virtual:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # En Windows: .venv\Scripts\activate
   ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Iniciar la aplicación:**
   ```bash
   streamlit run app.py
   ```

---

> **Aviso:** Enciclo LPF es un proyecto independiente, gratuito y sin fines de lucro con fines educativos y de divulgación estadística. No posee afiliación oficial con la Liga Profesional de Fútbol, la AFA ni los clubes participantes.

Desarrollado por **Sebastián Chernomoretz** ([@ChernoSebi](https://x.com/ChernoSebi)) — Estudiante de Gestión y Análisis de Datos en Organizaciones (FCE-UBA).
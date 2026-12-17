# -*- coding: utf-8 -*-
import datetime as dt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="Soil Temperature Estimator", page_icon="🌡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
.hero h1 {font-size: 2.0rem; margin: 0; letter-spacing: -0.5px;}
.hero p {color: #5b6672; margin: .2rem 0 1.0rem; font-size: 1.0rem;}
.rcard {border: 1px solid #e3e8ef; border-radius: 14px; padding: 14px 16px; background: #ffffff;}
.depth {border-radius: 12px; background: #f3f6fa; padding: 12px 14px; text-align: left;}
.depth .d {font-size: .80rem; color: #5b6672; margin: 0;}
.depth .v {font-size: 1.75rem; font-weight: 600; margin: .1rem 0 0; color: #16325c;}
.depth .e {font-size: .78rem; color: #7a8693; margin: 0;}
.tag {display: inline-block; font-size: .72rem; padding: 2px 9px; border-radius: 10px; background: #e6f1fb; color: #0c447c; margin-left: 8px; font-weight: 500;}
.tag.tx {background: #faeeda; color: #633806;}
.note {color: #7a8693; font-size: .80rem;}
div[data-testid="stForm"] {border: none; padding: 0;}
</style>""", unsafe_allow_html=True)

COLORS = {"ny": "#185FA5", "tx": "#C05621"}
st.markdown('<div class="hero"><h1>Soil temperature estimator</h1><p>Typical soil temperature at depth from the weather — for New York and Texas.</p></div>', unsafe_allow_html=True)
tab_est, tab_about = st.tabs(["Estimate", "About the models"])

with tab_est:
    left, right = st.columns([1, 1.65], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**1. Region**")
            region_choice = st.radio("Region", ["New York", "Texas", "Compare both"], horizontal=True, label_visibility="collapsed")
            st.markdown("**2. Units**")
            u1, u2 = st.columns(2)
            air_unit = u1.radio("Air temperature", ["°C", "°F"], horizontal=True)
            rain_unit = u2.radio("Rainfall", ["mm", "in"], horizontal=True)
            st.markdown("**3. Weather**")
            add_hist = st.toggle("Add recent weather for a more accurate estimate (optional)")
            period = st.radio("Recent period", ["Past 7 days", "Past 15 days"], horizontal=True) if add_hist else None
            cfg = "baseline" if not add_hist else ("7day" if period == "Past 7 days" else "15day")
            d_air = 59.0 if air_unit == "°F" else 15.0
            with st.form("inputs"):
                date = st.date_input("Date", value=dt.date.today())
                air = st.number_input(f"Air temperature today ({air_unit})", value=d_air, step=0.5, key=f"air_{air_unit}")
                rain = st.number_input(f"Rainfall today ({rain_unit})", min_value=0.0, value=0.0, step=0.5 if rain_unit == "mm" else 0.02, key=f"rain_{rain_unit}")
                h_air = h_rain = None
                if add_hist:
                    p = "7 days" if cfg == "7day" else "15 days"
                    h_air = st.number_input(f"Average air temperature, past {p} ({air_unit})", value=d_air, step=0.5, key=f"hair_{air_unit}_{cfg}")
                    h_rain = st.number_input(f"Total rainfall, past {p} ({rain_unit})", min_value=0.0, value=0.0, step=1.0 if rain_unit == "mm" else 0.05, key=f"hrain_{rain_unit}_{cfg}")
                submitted = st.form_submit_button("Estimate soil temperature", type="primary", use_container_width=True)
            st.caption(f"Day of year: {date.timetuple().tm_yday}")

    if submitted:
        doy = date.timetuple().tm_yday; air_c = core.to_celsius(air, air_unit); rain_mm = core.to_mm(rain, rain_unit)
        hc = core.to_celsius(h_air, air_unit) if add_hist else None; hm = core.to_mm(h_rain, rain_unit) if add_hist else None
        regs = {"New York": ["ny"], "Texas": ["tx"], "Compare both": ["ny", "tx"]}[region_choice]; res = []
        for r in regs:
            x = core.build_x(cfg, air_c, rain_mm, doy, hc, hm); y = core.predict(r, cfg, x)
            vals = dict(zip(core.REGIONS[r]["configs"][cfg]["features"], x[0]))
            res.append(dict(region=r, depths=core.depths(r), temp=[float(v) for v in y], err=core.typical_error(r, cfg), warnings=core.range_warnings(r, cfg, vals, air_unit, rain_unit)))
        st.session_state["result"] = dict(cfg=cfg, date=str(date), doy=doy, res=res, inputs=dict(air=air, air_unit=air_unit, rain=rain, rain_unit=rain_unit, h_air=h_air, h_rain=h_rain))

    with right:
        R = st.session_state.get("result")
        if not R:
            st.markdown('<div class="rcard"><b>Ready when you are.</b><p class="note" style="margin:.4rem 0 0">Pick a region, enter the date, air temperature and rainfall, then press Estimate. '
                        'You will get the typical soil temperature at each depth, a depth profile and the typical error of the model.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="note" style="margin:0 0 .4rem">{core.CONFIG_LABEL[R["cfg"]]} · {R["date"]} (day {R["doy"]})</p>', unsafe_allow_html=True)
            for r in R["res"]:
                info = core.REGIONS[r["region"]]
                st.markdown(f'<div style="margin:.2rem 0 .4rem"><b style="font-size:1.05rem">{info["name"]}</b><span class="tag {"tx" if r["region"] == "tx" else ""}">{info["model"]}</span></div>', unsafe_allow_html=True)
                cols = st.columns(len(r["depths"]))
                for c, d, t, e in zip(cols, r["depths"], r["temp"], r["err"]):
                    c.markdown(f'<div class="depth"><p class="d">{d:g} m depth</p><p class="v">{t:.1f} °C</p><p class="e">typical error ± {e:.1f} °C</p></div>', unsafe_allow_html=True)
                for w in r["warnings"]: st.warning(w, icon="⚠️")
            fig = go.Figure()
            for r in R["res"]:
                info = core.REGIONS[r["region"]]
                fig.add_trace(go.Scatter(x=r["temp"], y=r["depths"], mode="lines+markers", name=info["name"], line=dict(color=COLORS[r["region"]], width=2.5), marker=dict(size=9),
                                         error_x=dict(type="data", array=r["err"], color=COLORS[r["region"]], thickness=1.3, width=5), hovertemplate="%{y} m: %{x:.1f} °C<extra>" + info["name"] + "</extra>"))
            fig.update_yaxes(autorange="reversed", title="Depth (m)", tickvals=sorted({d for r in R["res"] for d in r["depths"]}), gridcolor="#eef1f5")
            fig.update_xaxes(title="Soil temperature (°C)", gridcolor="#eef1f5")
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", legend=dict(orientation="h", y=1.12), font=dict(family="sans-serif"))
            st.plotly_chart(fig, use_container_width=True)
            df = pd.DataFrame([{"Region": core.REGIONS[r["region"]]["name"], "Depth (m)": d, "Soil temperature (°C)": round(t, 2), "Typical error (±°C)": round(e, 2)} for r in R["res"] for d, t, e in zip(r["depths"], r["temp"], r["err"])])
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8"), file_name="soil_temperature_estimate.csv", mime="text/csv")
            st.markdown('<p class="note">A typical estimate for these conditions, not a forecast. "Typical error" is the root-mean-square error of that model at that depth in time-blocked cross-validation.</p>', unsafe_allow_html=True)

with tab_about:
    st.markdown("### How the estimates are made")
    st.write("Each region has its own model, trained on measured daily soil temperatures and weather at that region. The models take today's air temperature, rainfall and day of year. "
             "If recent weather is added, the 7-day or 15-day average air temperature and total rainfall are used as well, which makes the estimate more accurate.")
    rows = []
    for r in ("ny", "tx"):
        i = core.REGIONS[r]
        for c in ("baseline", "7day", "15day"):
            ci = i["configs"][c]; rows.append({"Region": i["name"], "Model": i["model"], "Inputs": core.CONFIG_LABEL[c], "Depths (m)": ", ".join(f"{d:g}" for d in i["depths"]),
                                               "Typical error by depth (±°C)": ", ".join(f"{e:.2f}" for e in ci["typical_error"]), "Combined validation RMSE (°C)": round(ci["cv_combined_rmse"], 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("### Good to know")
    st.markdown("- **Each model is for its own region.** Applying a model trained in one region to the other region gave large systematic errors in our tests, so the app never does that.\n"
                "- **Typical estimate, not a forecast.** The models describe typical soil temperature for given weather; they do not predict the future.\n"
                "- **Out-of-range inputs** (colder, hotter or wetter than the training data) trigger a warning, because these models cannot extrapolate reliably.\n"
                "- **No frost prediction.** The training data stay above about 0.3 °C, so sub-zero soil temperatures are not predicted.\n"
                "- **Units.** You can enter °C or °F and mm or inches; the models work in °C and mm.")
    st.caption("New York: Random Forest trained on New York Site 2 (depths 0.3, 0.6, 0.9, 1.2 m). Texas: neural network trained on borehole BH1 (depths 0.9 and 1.8 m). Typical errors come from time-blocked cross-validation.")

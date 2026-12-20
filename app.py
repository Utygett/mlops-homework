from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

BASE_PATH = Path("predictions/base.csv")
NEW_PATH = Path("predictions/new.csv")
BINS = [0, 50, 100, 150, 200, 300, 500, 1000, np.inf]
QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

st.set_page_config(page_title="Анализ предсказаний цены аренды", layout="wide")
st.title("Анализ предсказаний цены аренды")
st.caption(
    "Сравнение распределения прогнозов модели на базовой и новой выборках. "
    "Истинные цены не нужны: оценивается только сдвиг прогнозов."
)

st.sidebar.header("Данные")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"])
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type=["csv"])
st.sidebar.caption("Без загрузки используются predictions/base.csv и predictions/new.csv. Нужен столбец prediction.")


def load(uploaded, default_path, label):
    if uploaded is not None:
        uploaded.seek(0)
    try:
        df = pd.read_csv(uploaded if uploaded is not None else default_path)
    except FileNotFoundError:
        st.error(f"Нет файла {default_path}. Загрузите CSV в боковой панели или выполните python make_predictions.py")
        st.stop()
    if "prediction" not in df.columns:
        st.error(f"В файле «{label}» нет столбца prediction")
        st.stop()
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    missing = int(df["prediction"].isna().sum())
    if missing:
        st.warning(f"«{label}»: {missing} строк без числового прогноза исключены")
        df = df.dropna(subset=["prediction"])
    if df.empty:
        st.error(f"В файле «{label}» нет строк с прогнозами")
        st.stop()
    return df


def bin_labels(edges):
    labels = []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        labels.append(f"{i}. {low:g}+" if np.isinf(high) else f"{i}. {low:g}-{high:g}")
    return labels


base = load(base_file, BASE_PATH, "базовая выборка")
new = load(new_file, NEW_PATH, "новая выборка")
base_pred, new_pred = base["prediction"], new["prediction"]

st.subheader("Ключевые показатели")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Объектов в новой выборке", len(new), len(new) - len(base))
c2.metric("Средний прогноз", f"{new_pred.mean():.1f}", f"{new_pred.mean() - base_pred.mean():+.1f}")
c3.metric("Медианный прогноз", f"{new_pred.median():.1f}", f"{new_pred.median() - base_pred.median():+.1f}")
c4.metric("Объектов в базовой выборке", len(base))

st.subheader("Статистики прогнозов")
summary = pd.DataFrame({
    "Базовая": base_pred.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]),
    "Новая": new_pred.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]),
})
st.dataframe(summary.round(1))

st.subheader("Сдвиг распределения")
ks_stat, ks_p = ks_2samp(base_pred, new_pred)
k1, k2 = st.columns(2)
k1.metric("KS-статистика", f"{ks_stat:.3f}")
k2.metric("p-value", f"{ks_p:.3g}")
st.caption(
    "KS-статистика - максимальное расхождение функций распределения: 0 - выборки одинаковы, 1 - не пересекаются. "
    "На больших выборках p-value мало даже при небольшом сдвиге, поэтому смотрите и на саму статистику."
)

left, right = st.columns(2)
with left:
    st.subheader("Доля объектов по диапазонам прогноза")
    labels = bin_labels(BINS)
    hist = pd.DataFrame({
        "Базовая": pd.cut(base_pred.clip(lower=0), BINS, labels=labels, include_lowest=True).value_counts(normalize=True, sort=False),
        "Новая": pd.cut(new_pred.clip(lower=0), BINS, labels=labels, include_lowest=True).value_counts(normalize=True, sort=False),
    })
    hist.index = hist.index.astype(str)
    hist.index.name = "Диапазон прогноза"
    st.bar_chart(hist, stack=False)
with right:
    st.subheader("Квантили прогнозов")
    quantiles = pd.DataFrame({
        "Базовая": base_pred.quantile(QUANTILES).to_numpy(),
        "Новая": new_pred.quantile(QUANTILES).to_numpy(),
    }, index=[int(q * 100) for q in QUANTILES])
    quantiles.index.name = "Квантиль, %"
    st.line_chart(quantiles)

if "room_type" in base.columns and "room_type" in new.columns:
    st.subheader("Средний прогноз по типу жилья")
    by_room = pd.DataFrame({
        "Базовая": base.groupby("room_type")["prediction"].mean(),
        "Новая": new.groupby("room_type")["prediction"].mean(),
    })
    st.bar_chart(by_room, stack=False)

st.subheader("Первые 50 объектов новой выборки")
st.dataframe(new.head(50))

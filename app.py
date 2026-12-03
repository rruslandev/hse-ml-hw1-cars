"""Streamlit-приложение к ДЗ-1: оценка цены подержанного автомобиля.

Запуск: streamlit run app.py. Рядом должны лежать model.pickle и prep.py.
"""
import pickle
from pathlib import Path

import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

import prep

MODEL_PATH = Path(__file__).parent / "model.pickle"
LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "mileage": "Км на литре топлива",
    "engine": "Объём двигателя, CC",
    "max_power": "Мощность, bhp",
    "seats": "Число мест",
}


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def new_ax(width, height):
    # Figure без pyplot: графики не копятся в памяти при каждом перезапуске скрипта
    return Figure(figsize=(width, height)).subplots()


def predict(meta, raw):
    return meta["model"].predict(prep.clean_raw(raw, meta["medians"]))


def show_eda(train):
    left, right = st.columns(2)

    ax = new_ax(6, 4)
    sns.histplot(train[prep.TARGET], bins=50, ax=ax)
    ax.set(title="Распределение цены", xlabel="цена")
    left.pyplot(ax.figure)

    ax = new_ax(6, 4)
    sns.heatmap(train.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Корреляция Пирсона")
    right.pyplot(ax.figure)

    column = left.selectbox("Цена и числовой признак", prep.NUM_COLS, format_func=LABELS.get)
    ax = new_ax(6, 4)
    sns.scatterplot(data=train, x=column, y=prep.TARGET, alpha=0.3, s=10, ax=ax)
    ax.set(xlabel=LABELS[column], ylabel="цена")
    left.pyplot(ax.figure)

    column = right.selectbox("Цена по категории", prep.CAT_COLS, format_func=LABELS.get)
    ax = new_ax(6, 4)
    sns.boxplot(data=train, x=column, y=prep.TARGET, ax=ax, showfliers=False)  # без выбросов, как в ноутбуке
    ax.set(xlabel=LABELS[column], ylabel="цена")
    ax.tick_params(axis="x", rotation=25)
    right.pyplot(ax.figure)


def number_field(container, column, train):
    # границы по диапазону train: за его пределами линейная модель ненадёжна
    values = train[column]
    cast = int if pd.api.types.is_integer_dtype(values) else float
    return container.number_input(
        LABELS[column], cast(values.min()), cast(values.max()), cast(values.median())
    )


def predict_from_form(meta):
    train = meta["train_clean"]
    with st.form("car"):
        left, right = st.columns(2)
        # по умолчанию самое частое значение в train
        car = {
            column: left.selectbox(LABELS[column], options, index=options.index(train[column].mode()[0]))
            for column, options in meta["cat_options"].items()
        }
        car |= {column: number_field(right, column, train) for column in prep.NUM_COLS}
        submitted = st.form_submit_button("Оценить цену")
    if submitted:
        price = predict(meta, pd.DataFrame([car]))[0]
        st.success(f"Оценка цены: {price:,.0f}".replace(",", " "))


def predict_from_csv(meta):
    st.write(
        "CSV в формате исходного датасета. Нужны столбцы: " + ", ".join(prep.FEATURES) + ". "
        "Единицы вроде «23.4 kmpl», «1248 CC», «74 bhp» убираются сами, пропуски заполняются медианами train."
    )
    uploaded = st.file_uploader("CSV с машинами", type="csv")
    if uploaded is None:
        return
    try:
        raw = pd.read_csv(uploaded)
        missing = [column for column in prep.FEATURES if column not in raw.columns]
        if missing:
            st.error("В файле нет столбцов: " + ", ".join(missing))
            return
        prices = predict(meta, raw)
    except ValueError as error:  # битый файл или нечисловые значения: показываем причину вместо падения
        st.error(f"Не удалось обработать файл: {error}")
        return
    result = raw.assign(predicted_price=prices.round())
    st.dataframe(result)
    st.download_button("Скачать результат", result.to_csv(index=False), "predictions.csv")


def show_weights(meta):
    st.write(
        "Числовые признаки стандартизованы, поэтому их вес показывает изменение цены, "
        "если признак вырос на одно стандартное отклонение. "
        "Вес категории показывает, насколько цена отличается от базовой категории (первой в отсортированном списке, "
        "для seats это 2 места) при тех же остальных признаках."
    )
    coefs = pd.Series(meta["coefs"]).sort_values()
    ax = new_ax(8, 7)
    ax.barh(coefs.index, coefs.values, color=["tab:red" if w < 0 else "tab:blue" for w in coefs])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("вес (в единицах цены)")
    st.pyplot(ax.figure)

    scaler = meta["model"]["prep"].named_transformers_["scale"]
    st.write("Параметры стандартизации из train:")
    params = pd.DataFrame(
        {"среднее": scaler.mean_, "стандартное отклонение": scaler.scale_}, index=scaler.feature_names_in_
    )
    st.dataframe(params)


st.set_page_config(page_title="Цена автомобиля", layout="wide")
meta = load_model()

st.title("Оценка цены подержанного автомобиля")
st.caption(
    f"Ridge-регрессия. На тесте R² = {meta['metrics']['R2 test']:.3f}, "
    f"прогнозов в пределах ±10% от реальной цены: {meta['metrics']['business test']:.1%}."
)

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])
with tab_eda:
    show_eda(meta["train_clean"])
with tab_predict:
    if st.radio("Как задать машины", ["Форма", "CSV-файл"], horizontal=True) == "Форма":
        predict_from_form(meta)
    else:
        predict_from_csv(meta)
with tab_weights:
    show_weights(meta)

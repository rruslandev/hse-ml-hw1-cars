"""Очистка сырых данных об автомобилях: те же шаги, что в ноутбуке (Задания 3 и 4).

Приложение получает сырой csv или данные из формы и готовит их этой функцией,
чтобы модель видела признаки в том же виде, что и при обучении.
"""
import pandas as pd

TARGET = 'selling_price'
UNIT_COLS = ['mileage', 'engine', 'max_power']  # числа с единицами: '23.4 kmpl', '1248 CC', '74 bhp'
INT_COLS = ['engine', 'seats']
CAT_COLS = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']  # кодируются OneHot
NUM_COLS = ['year', 'km_driven', 'mileage', 'engine', 'max_power']  # масштабируются
FEATURES = ['year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner',
            'mileage', 'engine', 'max_power', 'seats']  # столбцы и порядок как в X_train_cat


def clean_raw(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """Из сырых данных делает признаки как в X_train_cat. medians: медианы train для пропусков."""
    df = df.copy()
    for col in UNIT_COLS:
        # astype(str): из формы могут прийти уже числа, а не строки с единицами
        df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)', expand=False).astype(float)
    df = df.fillna(medians)
    df[INT_COLS] = df[INT_COLS].astype(int)
    return df[FEATURES]  # name, torque и цена отбрасываются

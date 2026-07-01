"""Опрос «Влияние соцсетей на самооценку» — Streamlit-приложение.

Ответы сохраняются в Firebase Firestore. Ключ доступа к Firebase
берётся из st.secrets["firebase_key"] — это безопасно для продакшена
(Streamlit Cloud) и не требует хранения JSON-файла в репозитории.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import firebase_admin
import pandas as pd
import plotly.express as px
import streamlit as st
from firebase_admin import credentials, firestore
from streamlit.errors import StreamlitSecretNotFoundError

# Название коллекции в Firestore, куда сохраняются ответы
FIRESTORE_COLLECTION = "social_media_selfesteem_responses"

# Границы допустимого возраста респондента
AGE_MIN, AGE_MAX = 10, 100


class QuestionType(str, Enum):
    """Типы вопросов, поддерживаемые опросом."""

    RADIO = "radio"          # один вариант ответа
    MULTISELECT = "multiselect"  # несколько вариантов ответа
    TEXT = "text"             # свободный текстовый ответ


@dataclass(frozen=True)
class Question:
    """Описание одного вопроса опроса.

    Используется как единый источник правды — на основе этого списка
    строится и форма опроса, и дашборд статистики, без дублирования
    логики под каждый конкретный вопрос.
    """

    key: str                       # имя поля в документе Firestore
    label: str                     # текст вопроса
    type: QuestionType
    block: str                     # метрика: Сравнение / Фильтры / Психологический эффект
    options: list[str] | None = None  # варианты ответа для radio/multiselect


# Список вопросов опроса, сгруппированных по трём метрикам
SURVEY_QUESTIONS: list[Question] = [
    # --- Блок «Сравнение» ---
    Question(
        key="comparison_frequency",
        label="Как часто вы сравниваете свою жизнь/внешность с тем, что видите в соцсетях у других людей?",
        type=QuestionType.RADIO,
        block="Сравнение",
        options=["Никогда", "Редко", "Иногда", "Часто", "Постоянно"],
    ),
    Question(
        key="comparison_areas",
        label="В каких сферах вы чаще всего сравниваете себя с другими пользователями соцсетей?",
        type=QuestionType.MULTISELECT,
        block="Сравнение",
        options=[
            "Внешность",
            "Финансовое благополучие",
            "Карьера и успех",
            "Отношения",
            "Путешествия и досуг",
            "Тело и физическая форма",
        ],
    ),
    Question(
        key="comparison_feeling",
        label="После просмотра ленты вы чаще чувствуете себя хуже или лучше по сравнению с другими?",
        type=QuestionType.RADIO,
        block="Сравнение",
        options=["Значительно хуже", "Немного хуже", "Не влияет", "Немного лучше", "Значительно лучше"],
    ),
    Question(
        key="comparison_story",
        label="Опишите ситуацию, когда сравнение себя с кем-то в соцсетях особенно сильно повлияло на ваше настроение",
        type=QuestionType.TEXT,
        block="Сравнение",
    ),
    # --- Блок «Фильтры» ---
    Question(
        key="filter_usage_frequency",
        label="Как часто вы используете фильтры или ретушь перед публикацией фото?",
        type=QuestionType.RADIO,
        block="Фильтры",
        options=["Никогда", "Редко", "Иногда", "Часто", "Всегда"],
    ),
    Question(
        key="filter_usage_goals",
        label="Какие цели преследует использование фильтров/ретуши лично для вас?",
        type=QuestionType.MULTISELECT,
        block="Фильтры",
        options=[
            "Скрыть недостатки внешности",
            "Выглядеть привлекательнее",
            "Соответствовать трендам",
            "Получить больше лайков и внимания",
            "Творческое самовыражение",
            "Не использую фильтры",
        ],
    ),
    Question(
        key="others_content_perception",
        label="Насколько, по-вашему, приукрашен контент, который публикуют другие пользователи?",
        type=QuestionType.RADIO,
        block="Фильтры",
        options=["Совсем не приукрашен", "Немного", "Умеренно", "Сильно", "Практически весь нереалистичен"],
    ),
    Question(
        key="filter_reveal_reaction",
        label="Что бы вы почувствовали, узнав, что фото человека, на которого вы равняетесь, сильно отредактировано?",
        type=QuestionType.TEXT,
        block="Фильтры",
    ),
    # --- Блок «Психологический эффект» ---
    Question(
        key="mood_effect",
        label="Как использование соцсетей обычно влияет на ваше настроение?",
        type=QuestionType.RADIO,
        block="Психологический эффект",
        options=["Значительно ухудшает", "Немного ухудшает", "Не влияет", "Немного улучшает", "Значительно улучшает"],
    ),
    Question(
        key="anxiety_without_access",
        label="Испытываете ли вы тревожность, если долго не заходите в соцсети?",
        type=QuestionType.RADIO,
        block="Психологический эффект",
        options=["Никогда", "Редко", "Иногда", "Часто", "Всегда"],
    ),
    Question(
        key="emotions_after_use",
        label="Какие эмоции вы чаще всего испытываете во время или после использования соцсетей?",
        type=QuestionType.MULTISELECT,
        block="Психологический эффект",
        options=["Радость", "Вдохновение", "Зависть", "Тревога", "Одиночество", "Раздражение", "Спокойствие", "Неполноценность"],
    ),
    Question(
        key="self_esteem_year_impact",
        label="Опишите, как соцсети повлияли на вашу самооценку за последний год",
        type=QuestionType.TEXT,
        block="Психологический эффект",
    ),
]


@st.cache_resource
def init_firebase() -> firestore.Client:
    """Инициализирует подключение к Firebase и возвращает клиент Firestore.

    Ключ сервис-аккаунта берётся исключительно из st.secrets["firebase_key"] —
    это единый механизм и для локальной разработки (.streamlit/secrets.toml),
    и для продакшена на Streamlit Cloud (App settings → Secrets).
    """
    try:
        firebase_key = dict(st.secrets["firebase_key"])
    except (KeyError, StreamlitSecretNotFoundError):
        st.error(
            "Не найден секрет `firebase_key`. Добавьте секцию [firebase_key] "
            "в .streamlit/secrets.toml (локально) или в Secrets вашего приложения "
            "на Streamlit Cloud (см. .streamlit/secrets.toml.example)."
        )
        st.stop()

    # Firebase инициализируется один раз за жизнь процесса
    if not firebase_admin._apps:
        cred = credentials.Certificate(firebase_key)
        firebase_admin.initialize_app(cred)

    return firestore.client()


def render_demographics_section() -> dict:
    """Рендерит вводные демографические поля: ФИО и возраст."""
    st.subheader("О себе")
    full_name = st.text_input("Ваше ФИО")
    age = st.number_input(
        "Ваш возраст",
        min_value=AGE_MIN,
        max_value=AGE_MAX,
        value=None,
        step=1,
        placeholder="Введите возраст",
    )
    return {"full_name": full_name, "age": age}


def render_question(question: Question):
    """Рендерит один вопрос опроса согласно его типу и возвращает введённое значение."""
    if question.type == QuestionType.RADIO:
        return st.radio(question.label, question.options, index=None)
    if question.type == QuestionType.MULTISELECT:
        return st.multiselect(question.label, question.options)
    return st.text_area(question.label)


def validate_responses(demographics: dict, answers: dict) -> list[str]:
    """Проверяет, что все обязательные поля заполнены, и возвращает список ошибок."""
    errors = []

    if not demographics["full_name"].strip():
        errors.append("Укажите ваше ФИО.")
    if demographics["age"] is None:
        errors.append("Укажите ваш возраст.")

    for question in SURVEY_QUESTIONS:
        value = answers[question.key]
        if question.type == QuestionType.TEXT and not value.strip():
            errors.append(f"Заполните поле: «{question.label}»")
        elif question.type == QuestionType.RADIO and value is None:
            errors.append(f"Выберите вариант: «{question.label}»")
        elif question.type == QuestionType.MULTISELECT and not value:
            errors.append(f"Выберите хотя бы один вариант: «{question.label}»")

    return errors


def render_survey_form() -> dict | None:
    """Рендерит форму опроса целиком и возвращает собранные ответы после успешной отправки."""
    with st.form("survey_form"):
        demographics = render_demographics_section()

        answers: dict = {}
        current_block = None
        for question in SURVEY_QUESTIONS:
            if question.block != current_block:
                current_block = question.block
                st.subheader(current_block)
            answers[question.key] = render_question(question)

        submitted = st.form_submit_button("Отправить")

    if not submitted:
        return None

    errors = validate_responses(demographics, answers)
    if errors:
        st.warning("Пожалуйста, исправьте:\n\n" + "\n".join(f"- {error}" for error in errors))
        return None

    return {**demographics, **answers}


def save_response(db: firestore.Client, response: dict) -> None:
    """Сохраняет ответ респондента в Firestore."""
    record = {**response, "submitted_at": datetime.now(timezone.utc)}
    try:
        db.collection(FIRESTORE_COLLECTION).add(record)
        st.success("Спасибо! Ваш ответ сохранён.")
    except Exception as error:
        st.error(f"Не удалось сохранить ответ: {error}")


def load_responses(db: firestore.Client) -> pd.DataFrame:
    """Загружает все сохранённые ответы из Firestore в виде DataFrame."""
    docs = db.collection(FIRESTORE_COLLECTION).stream()
    return pd.DataFrame([doc.to_dict() for doc in docs])


def explode_multiselect_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Разворачивает столбец со списками (ответы multiselect) в частоты по вариантам."""
    exploded = df[column].explode().dropna()
    counts = exploded.value_counts().reset_index()
    counts.columns = ["Вариант", "Количество"]
    return counts


def render_question_chart(df: pd.DataFrame, question: Question) -> None:
    """Строит визуализацию статистики по одному вопросу в зависимости от его типа."""
    st.markdown(f"**{question.label}**")

    if question.type == QuestionType.RADIO:
        st.plotly_chart(
            px.histogram(df, x=question.key, category_orders={question.key: question.options}),
            width="stretch",
        )
    elif question.type == QuestionType.MULTISELECT:
        counts = explode_multiselect_column(df, question.key)
        if counts.empty:
            st.info("Нет данных для отображения.")
        else:
            st.plotly_chart(px.bar(counts, x="Вариант", y="Количество"), width="stretch")
    else:  # текстовый вопрос — графики не подходят, показываем сами ответы
        text_answers = df[["full_name", question.key]].dropna()
        text_answers = text_answers[text_answers[question.key].str.strip() != ""]
        st.dataframe(text_answers.rename(columns={"full_name": "Респондент", question.key: "Ответ"}), width="stretch")


def render_dashboard(db: firestore.Client) -> None:
    """Рендерит дашборд статистики по всем вопросам опроса."""
    if not st.checkbox("Показать аналитику"):
        return

    df = load_responses(db)
    if df.empty:
        st.info("Пока нет ни одного ответа.")
        return

    st.subheader("Возраст респондентов")
    st.plotly_chart(px.histogram(df, x="age", nbins=AGE_MAX - AGE_MIN), width="stretch")

    st.subheader("Статистика по вопросам опроса")
    for question in SURVEY_QUESTIONS:
        render_question_chart(df, question)

    st.subheader("Все ответы")
    st.dataframe(df, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Влияние соцсетей на самооценку", layout="wide")
    st.title("Опрос: влияние соцсетей на самооценку")
    st.markdown(
        "Опрос посвящён тому, как использование социальных сетей связано с "
        "самооценкой: социальным сравнением, восприятием отфильтрованного "
        "контента и общим психологическим эффектом. Ответы анонимны и "
        "используются только в исследовательских целях."
    )

    db = init_firebase()

    response = render_survey_form()
    if response is not None:
        save_response(db, response)

    render_dashboard(db)


if __name__ == "__main__":
    main()

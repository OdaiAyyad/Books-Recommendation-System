import pandas as pd
import streamlit as st

import recommender

st.set_page_config(page_title="Book recommendations", page_icon="📚")
st.title("Find your next book")

if not recommender.DATA_FILE.exists():
    st.error(f"Data file not found: {recommender.DATA_FILE}. See the README for where to get it.")
    st.stop()


@st.cache_resource(show_spinner="Loading the books (the first start takes several minutes)...")
def get_engine():
    return recommender.Recommender()


def show(results):
    for book in results.itertuples():
        with st.container(border=True):
            st.markdown(f"**{book.title}**")
            details = [book.authors.replace(";", ", "), book.categories,
                       "" if pd.isna(book.published_year) else str(int(book.published_year))]
            st.caption(" · ".join(d for d in details if d) + f" · similarity {book.similarity:.2f}")
            text = book.description
            st.write(text if len(text) <= 200 else text[:200].rsplit(" ", 1)[0] + "...")


engine = get_engine()
by_title, by_words = st.tabs(["Like a book I know", "Describe what you want"])

with by_title:
    query = st.text_input("A book you liked", placeholder="e.g. the hobbit")
    if query:
        matches = engine.find(query)
        if not matches:
            st.warning("No book with a title like that. Try describing it in the other tab.")
        else:
            label = lambda i: f"{engine.books.title[i]} ({engine.books.authors[i].replace(';', ', ') or 'unknown author'})"
            chosen = st.selectbox("Did you mean", matches, format_func=label)
            show(engine.recommend(chosen, k=5))

with by_words:
    wish = st.text_input("What are you in the mood for?", placeholder="e.g. a detective solving murders in Victorian London")
    if wish:
        show(engine.search(wish, k=5))

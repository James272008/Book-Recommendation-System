import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="centered"
)

# Load book dataset
books = pd.read_csv("books.csv")

# Convert genres into numerical values
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(books['Genre'])

# Calculate similarity
similarity = cosine_similarity(tfidf_matrix)

# Recommendation function
def recommend_books(book_name):
    matches = books[
        books['Title'].str.lower() == book_name.lower()
    ]

    if matches.empty:
        return []

    index = matches.index[0]
    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for i, score in scores:
        if i == index:
            continue

        recommendations.append(books.iloc[i]['Title'])

        if len(recommendations) == 5:
            break

    return recommendations

# Website interface
st.title("📚 Book Recommendation System")

st.write(
    "Discover books you might enjoy based on "
    "the genres of books you already like."
)

st.divider()

book_name = st.selectbox(
    "Select a book you like:",
    books['Title'].tolist()
)

if st.button("Recommend Books"):
    recommendations = recommend_books(book_name)

    st.subheader("Your Recommended Books")

    for number, book in enumerate(recommendations, start=1):
        st.write(f"{number}. 📖 {book}")

st.divider()

st.caption("Powered by Python, Pandas and Scikit-learn")
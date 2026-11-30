import pandas as pd

# Creating our book dataset

data = {
    'Title': [
        'Harry Potter',
        'Percy Jackson',
        'The Hobbit',
        'The Lord of the Rings',
        'The Chronicles of Narnia',
        'Rich Dad Poor Dad',
        'Atomic Habits',
        'Think and Grow Rich',
        'Sherlock Holmes',
        'Murder on the Orient Express'
    ],

    'Genre': [
        'Fantasy Adventure Magic',
        'Fantasy Adventure Mythology',
        'Fantasy Adventure Dragons',
        'Fantasy Adventure Magic',
        'Fantasy Adventure Magic',
        'Finance Business Money',
        'Self Help Productivity',
        'Business Success Motivation',
        'Mystery Detective Crime',
        'Mystery Detective Crime'
    ]
}

books = pd.DataFrame(data)

print(books)

from sklearn.feature_extraction.text import TfidfVectorizer

# Convert book genres into numerical values

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(books['Genre'])

print("Book information successfully converted into numbers!")

from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity between books

similarity = cosine_similarity(tfidf_matrix)

print("Similarity between books calculated successfully!")

# Function to recommend books

def recommend_books(book_name):

    book_name = book_name.lower()

    matches = books[
        books['Title'].str.lower() == book_name
    ]

    if matches.empty:
        print("Book not found!")
        return

    index = matches.index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRecommended Books:")

    count = 0

    for i, score in scores:

        if i == index:
            continue

        print(books.iloc[i]['Title'])

        count += 1

        if count == 5:
            break

        # Ask the user for a book title

print("\nWELCOME TO THE BOOK RECOMMENDATION SYSTEM")

user_book = input("Enter a book you like: ")

recommend_books(user_book)
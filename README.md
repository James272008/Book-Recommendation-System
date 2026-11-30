  *BOOK RECOMMENDATION SYSTEM*

   Project Description
The Book Recommendation System is a Python-based application that recommends books to users based on the genres of books they enjoy.

It uses machine learning techniques to identify similarities between books and suggest relevant recommendations.

   Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF Vectorization
- Cosine Similarity

   Features
- Displays a collection of 10 books.
- Allows users to select a book they like.
- Calculates similarity between books.
- Recommends up to five similar books.
- Provides a simple and interactive web interface.

   How It Works
1. The system loads book information from the dataset.
2. TF-IDF converts book genres into numerical representations.
3. Cosine Similarity calculates similarities between books.
4. The system displays five recommended books.

   How to Run the Project
1. Clone the repository.
2. Install the required packages using:
   pip install -r requirements.txt
3. Run the application using:
   python -m streamlit run app.py

   Dataset
The project uses a CSV dataset containing book titles and genres.

## Project Developer
Uwaje Ifeanyichukwu Daniel

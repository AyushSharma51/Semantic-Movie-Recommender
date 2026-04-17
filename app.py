# ==========================================
# STEP 5: STREAMLIT FRONTEND
# ==========================================

# Import required libraries
import streamlit as st
import pickle
import numpy as np
import faiss


# --------------------------------
# 1. Load saved data
# --------------------------------
# Load precomputed embeddings and movie dataset

movies = pickle.load(open('movies.pkl', 'rb'))
embeddings = pickle.load(open('embeddings.pkl', 'rb'))


# --------------------------------
# 2. Create FAISS index
# --------------------------------
# Rebuild index for similarity search

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))


# --------------------------------
# 3. Recommendation function
# --------------------------------

def recommend(movie):
    """
    Returns top 5 recommended movies based on similarity
    """

    # Get index of selected movie
    idx = movies[movies['title'] == movie].index[0]

    # Get embedding vector
    query_vector = embeddings[idx].reshape(1, -1)

    # Perform similarity search
    distances, indices = index.search(query_vector, 6)

    # Return recommended movie titles
    recommended = []
    for i in indices[0][1:]:
        recommended.append(movies.iloc[i].title)

    return recommended


# --------------------------------
# 4. Streamlit UI
# --------------------------------

# App title
st.title("🎬 Movie Recommender System")

# Dropdown (select movie)
movie_list = movies['title'].values
selected_movie = st.selectbox("Select a movie", movie_list)


# Button
if st.button("Recommend"):

    recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies:")

    for movie in recommendations:
        st.write(movie)
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
movies = pd.read_csv("movies.csv")
# extracts limited content from the entire dataset
movies = movies[['title','genres','keywords','cast','director','overview']] 
movies.dropna(inplace=True) #removes empty spaces
movies['tags']= movies['genres'] + movies['keywords'] + movies['overview'] # combines things together for ai

cv = CountVectorizer(max_features=5000, stop_words='english')# letters to numbers
vectors = cv.fit_transform(movies['tags']).toarray()
similarity = cosine_similarity(vectors)# check similarty with input
def recommend(movie):
    index = movies[movies['title'].str.lower() == movie.lower()].index[0] # finds this movies
    scores = similarity[index] # finds all the similar movies
    sorted_movies = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)#sorting
    for i in sorted_movies[1:6]: #gives top 5 recommendations
        print(movies.iloc[i[0]]['title'])

movie_name = input("Enter a movie name: ")
recommend(movie_name)




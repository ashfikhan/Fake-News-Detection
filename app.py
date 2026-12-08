import streamlit as st
import joblib 

vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

st.title("Fake news detection")
st.write("Enter a news article below to check if the news is real or fake.")

news_input = st.text_area("News Article:", "")

if st.button("Check News"):
    if news_input.strip():
          transform_input = vectorizer.transform([news_input])
          prediction = model.predict(transform_input)


          if prediction[0] == 1:
               st.success("The news is real!")
          else:
               st.error("The news is fake!")

    else:
         st.warning("Please enter text to analyze.")
    
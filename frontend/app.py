import streamlit as st
import requests

st.title("GNN Recommendation System")

user_id = st.number_input("Enter User ID", min_value=0)

if st.button("Get Recommendations"):
    res = requests.get(f"http://localhost:8000/recommend?user_id={user_id}")
    data = res.json()

    for rec in data["recommendations"]:
        st.write(f"Item: {rec['item']}, Score: {rec['score']}")
        st.write(f"Reason: {rec['reason']}")
        st.write("---")
import streamlit as st
import requests

st.title("GNN Recommendation System")

user_id = st.number_input("Enter User ID", min_value=0)

if st.button("Get Recommendations"):
    res = requests.get(f"http://localhost:8000/recommend?user_id={user_id}")
    data = res.json()

    if "error" in data:
        st.error(data["error"])
    else:
        for rec in data.get("recommendations", []):
            st.write(
                f"**{rec.get('title', 'Unknown')}** (item_id={rec.get('item_id')}) — score: {rec.get('score')}"
            )
            st.write("---")
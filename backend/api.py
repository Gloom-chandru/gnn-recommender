from fastapi import FastAPI
from backend.inference import get_recommendations
import traceback

app = FastAPI()


@app.get("/")
def home():
    return {"message": "API running 🚀"}


@app.get("/recommend")
def recommend(user_id: int):
    try:
        recs = get_recommendations(user_id)

        return {
            "user_id": user_id,
            "recommendations": [
                {"item_id": i, "title": t, "score": s}
                for i, t, s in recs
            ]
        }

    except Exception as e:
        return {
            "error": str(e),
            "trace": traceback.format_exc()
        }
"""
FastAPI service wrapping the trained house classifier.
Loads the model/scaler once at startup, exposes POST /sort for the
frontend to call instead of running computeHouseScores() client-side.
"""

import joblib
import numpy as np
import json
from fastapi import FastAPI
from pydantic import BaseModel
from constants import TRAITS
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Sorting Ceremony API")

# Load once at startup, not per-request — these are small files but
# there's no reason to hit disk on every single API call.
model = joblib.load('house_classifier.joblib')
scaler = joblib.load('scaler.joblib')

with open('model_metadata.json') as f:
    metadata = json.load(f)
house_labels = metadata['house_labels']


class PersonalityVector(BaseModel):
    courage: float = 0
    curiosity: float = 0
    ambition: float = 0
    loyalty: float = 0
    wisdom: float = 0
    empathy: float = 0

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for local dev; tighten this before deploying publicly
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "Sorting Ceremony API is running"}


@app.post("/sort")
def sort(vector: PersonalityVector):
    x = np.array([[getattr(vector, t) for t in TRAITS]])
    x_s = scaler.transform(x)
    probs = model.predict_proba(x_s)[0]
    return dict(zip(house_labels, probs.round(4).tolist()))


from fastapi import APIRouter
from pydantic import BaseModel

from backend.ml_training.predictor import predict_email

router = APIRouter()

class EmailRequest(BaseModel):
    email:str

@router.post("/predict")
def predict(requset:EmailRequest):
    result = predict_email(requset.email)
    return {
        "email":requset.email,
        "data":result
    }

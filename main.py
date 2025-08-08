import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np

# Load model
data = joblib.load("C:\\Users\\taman\\OneDrive\\Desktop\\covid\\ml_source\\covid_diag.pkl")

# Define input model
class inp_data(BaseModel):
    age: int = Field(..., alias="Age")
    gender: int = Field(..., alias="Gender")
    fever: int = Field(..., alias="Fever")
    cough: int = Field(..., alias="Cough")
    fatigue: int = Field(..., alias="Fatigue")
    breathlessness: int = Field(..., alias="Breathlessness")
    comorbidity: int = Field(..., alias="Comorbidity")
    stage: int = Field(..., alias="Stage")
    type: int = Field(..., alias="Type")
    tumor_size: float = Field(..., alias="Tumor_Size")

    class Config:
        validate_by_name = True
 # allows using lowercase field names in the request

# Create FastAPI app
app = FastAPI()

@app.get("/")
def root_msg():
    return {"Message": "Welcome to karikalan magic show"}

@app.post("/predict")
def prediction(Data: inp_data):
    # Convert input to NumPy array
    inp = np.array([[Data.age, Data.gender, Data.fever, Data.cough, Data.fatigue,
                     Data.breathlessness, Data.comorbidity, Data.stage, Data.type, Data.tumor_size]])
    
    # Make prediction
    prdd = data.predict(inp)[0]
    return {"prediction": int(prdd)}
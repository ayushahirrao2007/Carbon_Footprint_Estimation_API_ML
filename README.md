# Carbon Footprint Estimation API for Supply Chain

A REST API built with **FastAPI** and **Scikit-learn** that estimates carbon dioxide equivalent emissions (`kgCO₂e`) for supply chain shipments based on vehicle type, route type, traffic conditions, distance, and package weight.

---

## Features

- **Unified ML Pipeline:** Combines `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) and the trained `RandomForestRegressor` into a single `carbon_model.joblib` file so preprocessing happens automatically during prediction.
- **Input Validation:** Uses Pydantic v2 with `Literal` type constraints to enforce valid categories and positive numeric values, returning clear `422` validation errors for invalid inputs.
- **Interactive API Docs:** Includes Swagger UI (`/docs`) and ReDoc (`/redoc`) out of the box.
- **Accurate Predictions:** Achieves an **R² score of 0.9958** and a **Mean Absolute Error (MAE) of 3.46 kgCO₂e** with minimal overfitting (`0.0036` train–test gap).

---

## Project Structure

```text
Carbon Footprint Estimation API for Supply Chain/
├── data/
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_test.csv
│       └── preprocessor.joblib
├── models/
│   └── carbon_model.joblib
├── notebooks/
│   ├── 02_preprocessing.ipynb
│   └── 03_training.ipynb
├── main.py
├── requirements.txt
└── README.md
Model Performance Comparison
All models were trained on the same preprocessed split (12,000 total records) and evaluated on unseen test data:

Model	MAE (kgCO₂e)	Train R²	Test R²	R² Gap
Random Forest (Selected)	3.4571	0.9994	0.9958	0.0036
Gradient Boosting	3.5820	0.9993	0.9959	0.0035
XGBoost	3.6040	0.9989	0.9953	0.0036
Decision Tree	4.3470	1.0000	0.9935	0.0065
Linear Regression	27.3586	0.9474	0.9473	0.0001
Random Forest was selected because it achieved the lowest error (MAE: 3.46 kgCO₂e) with no significant overfitting.

Quick Start
1. Clone the repository
Bash
git clone [https://github.com/ayushahirrao2007/](https://github.com/ayushahirrao2007/)<your-repo-name>.git
cd "Carbon Footprint Estimation API for Supply Chain"
2. Create a virtual environment & install dependencies
Bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
3. Run the FastAPI server
Bash
uvicorn main:app --reload
The API will be available at:

Base URL: http://127.0.0.1:8000

Swagger UI: http://127.0.0.1:8000/docs

ReDoc: http://127.0.0.1:8000/redoc

Note: If you move the project to another machine, update MODEL_PATH in main.py from your local Windows path to a relative path:

Python
MODEL_PATH = "models/carbon_model.joblib"
API Reference
GET /
Health check endpoint confirming the API is running.

Response (200 OK):

JSON

Tree

Code
{
  "status": "online",
  "message": "Carbon Footprint Estimation API is running.",
  "docs_url": "/docs"
}
POST /predict
Estimates carbon emissions (kgCO₂e) for a single shipment.

Accepted Input Values:

Vehicle_Type: Cargo Bicycle, Diesel Van (Euro 4), Diesel Van (Euro 6), Drone Delivery, Electric Van (EV), Heavy Truck, Motorcycle (Courier)

Route_Type: Inter-City, Inter-District, Mixed Route, Urban Last Mile

Traffic_Conditions: Low, Normal, High, Severe Congestion

Distance_KM: float (> 0)

Package_Weight_KG: float (> 0)

Example Request:

JSON

Tree

Code
{
  "Vehicle_Type": "Heavy Truck",
  "Route_Type": "Inter-City",
  "Traffic_Conditions": "Normal",
  "Distance_KM": 156.5,
  "Package_Weight_KG": 1792.6
}
Example Response (200 OK):

JSON

Tree

Code
{
  "carbon_emission_kgCO2e": 130.048,
  "input_received": {
    "Vehicle_Type": "Heavy Truck",
    "Route_Type": "Inter-City",
    "Traffic_Conditions": "Normal",
    "Distance_KM": 156.5,
    "Package_Weight_KG": 1792.6
  }
}
cURL Example:

Bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -H "Content-Type: application/json" \
  -d '{
    "Vehicle_Type": "Heavy Truck",
    "Route_Type": "Inter-City",
    "Traffic_Conditions": "Normal",
    "Distance_KM": 156.5,
    "Package_Weight_KG": 1792.6
  }'
Tech Stack
Backend: FastAPI, Uvicorn, Pydantic v2

Machine Learning: Scikit-learn (Pipeline, ColumnTransformer, RandomForestRegressor), Joblib

Data Processing: Pandas, NumPy

Author
Ayush Ahirrao

GitHub: @ayushahirrao2007
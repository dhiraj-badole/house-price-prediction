# 🏠 Bengaluru House Price Prediction App

An end-to-end Machine Learning web application that predicts real estate prices in Bengaluru (in ₹ Lakhs and Crores) based on location, BHK and total square feet, plus a premium for the selected society amenities.

## 🚀 Features
- **Society Amenities:** Swimming pool, garden, gym and more raise the estimate by a set percentage. These percentages are assumed, not learned from the dataset (edit `AMENITY_PREMIUMS` in `app.py`).
- **Real-World Data Cleaning:** Handles missing values, extracts BHK counts from text strings (e.g., `"2 BHK"`), converts square-foot ranges (`"1200 - 1500"`) into averages, and groups rare locations.
- **Machine Learning Pipeline:** Uses `ColumnTransformer` with `OneHotEncoder` for location encoding paired with a `RandomForestRegressor` model.
- **Interactive Web UI:** Built with **Streamlit** so users can select property details and get instant price estimates.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Web Framework:** Streamlit

## 📂 Project Structure
```text
├── app.py                     # Main Streamlit web application
├── Bangalore house data.csv   # Bengaluru housing dataset
├── requirements.txt           # Project dependencies
├── .gitignore                 # Files ignored by Git
└── README.md                  # Project documentation
```

## ⚙️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd house-price-prediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

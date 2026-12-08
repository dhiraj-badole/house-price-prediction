import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

# 1. Page Setup
st.set_page_config(page_title="Bengaluru House Price Predictor", page_icon="🏠")
st.title("🏠 Bengaluru Real Estate Price Predictor (₹)")
st.write(
    "Enter property details in the sidebar to predict market price using real"
    " housing data."
)


# 2. Helper Function to Clean Square Feet Ranges
def clean_sqft(val):
  tokens = str(val).split("-")
  if len(tokens) == 2:
    return (float(tokens[0]) + float(tokens[1])) / 2
  try:
    return float(val)
  except:
    return None


# 3. Load, Clean, and Train Model
@st.cache_resource
def load_and_train():
  # Read CSV from the same folder
  df = pd.read_csv("Bangalore  house data.csv")


  # Keep the 5 columns we need and remove rows with missing values
  df = df[["location", "size", "total_sqft", "bath", "price"]].dropna()

  # Extract the number from strings like "2 BHK" or "4 Bedroom"
  df["bhk"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]))

  # Clean square feet values and drop rows that couldn't be converted
  df["total_sqft"] = df["total_sqft"].apply(clean_sqft)
  df = df.dropna()

  # Group locations with 10 or fewer listings into "Other"
  df["location"] = df["location"].str.strip()
  loc_counts = df["location"].value_counts()
  rare_locs = loc_counts[loc_counts <= 10].index
  df["location"] = df["location"].apply(
      lambda x: "Other" if x in rare_locs else x
  )

  # Separate Features (X) and Target Price (y)
  X = df[["location", "bhk", "total_sqft", "bath"]]
  y = df["price"]

  # Convert text locations into numbers + train Random Forest
  preprocessor = ColumnTransformer(
      transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["location"])],
      remainder="passthrough",
  )

  model = Pipeline([
      ("prep", preprocessor),
      ("rf", RandomForestRegressor(n_estimators=100, random_state=42)),
  ])
  model.fit(X, y)

  locations = sorted(df["location"].unique().tolist())
  return model, locations


model, locations = load_and_train()

# 4. Sidebar Inputs for the User
st.sidebar.header("Property Details")
location = st.sidebar.selectbox("Location", locations)
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5], index=1)
sqft = st.sidebar.slider("Total Area (Sq. Ft.)", 400, 4000, 1100, step=25)
bath = st.sidebar.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)

# 5. Predict and Display Price
input_df = pd.DataFrame(
    [[location, bhk, sqft, bath]],
    columns=["location", "bhk", "total_sqft", "bath"],
)

pred_lakhs = model.predict(input_df)[0]

st.subheader("Estimated Property Value:")
if pred_lakhs >= 100:
  st.success(f"₹ {pred_lakhs / 100:.2f} Crores  (₹ {pred_lakhs:,.2f} Lakhs)")
else:
  st.success(f"₹ {pred_lakhs:,.2f} Lakhs")

with st.expander("View Selected Inputs"):
  st.dataframe(input_df)

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

# Extra % added to the model's price for each society amenity.
# These are assumed values (the dataset has no amenity data), so adjust them.
AMENITY_PREMIUMS = {
    "Swimming pool": 5.0,
    "Clubhouse": 3.0,
    "Gym": 2.5,
    "Garden / park": 2.0,
    "24x7 security": 2.0,
    "Covered parking": 2.0,
    "Power backup": 1.5,
    "Children's play area": 1.0,
}

# Realistic area range for each bedroom (assumed values).
MIN_SQFT_PER_BHK = 300
MAX_SQFT_PER_BHK = 1200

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


  # Keep the 4 columns we need and remove rows with missing values
  df = df[["location", "size", "total_sqft", "price"]].dropna()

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
  X = df[["location", "bhk", "total_sqft"]]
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

st.sidebar.subheader("Society Amenities")
selected = [name for name in AMENITY_PREMIUMS if st.sidebar.checkbox(name)]

# 5. Predict and Display Price
def format_price(lakhs):
  if lakhs >= 100:
    return f"₹ {lakhs / 100:.2f} Crores  (₹ {lakhs:,.2f} Lakhs)"
  return f"₹ {lakhs:,.2f} Lakhs"


# Error handling: stop if the area is unrealistic for the chosen BHK
min_sqft = bhk * MIN_SQFT_PER_BHK
max_sqft = bhk * MAX_SQFT_PER_BHK
if sqft < min_sqft:
  st.error(
      f"{sqft:,} sq. ft. is too small for a {bhk} BHK home. Please enter at "
      f"least {min_sqft:,} sq. ft. or choose a smaller BHK."
  )
  st.stop()
if sqft > max_sqft:
  st.error(
      f"{sqft:,} sq. ft. is too large for a {bhk} BHK home. Please enter at "
      f"most {max_sqft:,} sq. ft. or choose a larger BHK."
  )
  st.stop()

input_df = pd.DataFrame(
    [[location, bhk, sqft]],
    columns=["location", "bhk", "total_sqft"],
)

base_lakhs = model.predict(input_df)[0]
premium_pct = sum(AMENITY_PREMIUMS[name] for name in selected)
total_lakhs = base_lakhs * (1 + premium_pct / 100)

st.subheader("Estimated Property Value:")
st.success(format_price(total_lakhs))
st.write(f"Base price from the model: {format_price(base_lakhs)}")

if selected:
  breakdown = pd.DataFrame({
      "Amenity": selected,
      "Premium (%)": [AMENITY_PREMIUMS[n] for n in selected],
      "Adds (₹ Lakhs)": [
          round(base_lakhs * AMENITY_PREMIUMS[n] / 100, 2) for n in selected
      ],
  })
  st.dataframe(breakdown, hide_index=True)

st.caption(
    "Amenity premiums are assumed values, not learned from the housing data."
)

with st.expander("View Selected Inputs"):
  st.dataframe(input_df)

"""
generate_car_data.py — Generate Synthetic CarDekho-Style Dataset
================================================================
Creates a realistic used car dataset similar to Kaggle CarDekho data
with an additional 'condition_score' column derived from car attributes.

Columns: name, year, selling_price, kms_driven, fuel_type,
         transmission, owner, condition_score
"""

import os
import sys
import numpy as np
import pandas as pd

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CAR_DATA_CSV, CAR_BRANDS, FUEL_TYPES, TRANSMISSIONS, OWNERS,
    CONDITION_SCORE_MAP
)

# ─── Seed for reproducibility ───────────────────────────────────
np.random.seed(42)

# ─── Number of records to generate ──────────────────────────────
N_SAMPLES = 6000

# ─── Brand-model mapping with base prices (in lakhs) ────────────
# Note: Narrowed ranges so that our modeled features (year, kms, condition,
# fuel, transmission, owner) drive most of the price variance.
BRAND_MODELS = {
    "Maruti": {"models": ["Swift", "Alto", "Baleno", "WagonR", "Dzire", "Ertiga", "Vitara Brezza"], "base": (4, 10)},
    "Hyundai": {"models": ["i20", "Creta", "Venue", "Verna", "Grand i10", "Tucson"], "base": (5, 12)},
    "Honda": {"models": ["City", "Amaze", "WR-V", "Jazz", "CR-V"], "base": (5, 13)},
    "Toyota": {"models": ["Fortuner", "Innova Crysta", "Glanza", "Yaris", "Camry"], "base": (7, 18)},
    "Tata": {"models": ["Nexon", "Harrier", "Tiago", "Tigor", "Altroz", "Safari"], "base": (4, 12)},
    "Mahindra": {"models": ["XUV500", "Scorpio", "Bolero", "Thar", "XUV300"], "base": (5, 13)},
    "Ford": {"models": ["EcoSport", "Figo", "Endeavour", "Aspire"], "base": (5, 14)},
    "Volkswagen": {"models": ["Polo", "Vento", "Tiguan", "Ameo"], "base": (5, 12)},
    "Kia": {"models": ["Seltos", "Sonet", "Carnival"], "base": (7, 16)},
    "Renault": {"models": ["Kwid", "Triber", "Duster", "Kiger"], "base": (4, 9)},
    "BMW": {"models": ["3 Series", "5 Series", "X1", "X3"], "base": (10, 22)},
    "Mercedes": {"models": ["C-Class", "E-Class", "GLC", "A-Class"], "base": (12, 24)},
    "Audi": {"models": ["A4", "A6", "Q3", "Q5"], "base": (10, 20)},
    "Skoda": {"models": ["Rapid", "Superb", "Octavia", "Kushaq"], "base": (6, 14)},
    "MG": {"models": ["Hector", "ZS EV", "Astor", "Gloster"], "base": (8, 16)},
}


def generate_condition_score(year, kms_driven, owner):
    """
    Generate a realistic condition score (0.0-1.0) based on car attributes.
    
    Logic:
    - Newer cars with fewer kms and first owners tend to have better condition.
    - Random noise is added to simulate real-world variance.
    
    Args:
        year: Year of manufacture
        kms_driven: Kilometers driven
        owner: Owner type string
        
    Returns:
        float: Condition score between 0.1 and 1.0
    """
    car_age = 2025 - year
    
    # ─── Age factor: newer = better condition ────────────────────
    age_score = max(0.1, 1.0 - (car_age * 0.05))
    
    # ─── KMs factor: less driven = better condition ──────────────
    km_score = max(0.1, 1.0 - (kms_driven / 300000))
    
    # ─── Owner factor ────────────────────────────────────────────
    owner_scores = {
        "First Owner": 0.95,
        "Second Owner": 0.75,
        "Third Owner": 0.55,
        "Fourth & Above": 0.35
    }
    owner_score = owner_scores.get(owner, 0.5)
    
    # ─── Weighted combination with random noise ──────────────────
    base_score = (age_score * 0.35 + km_score * 0.35 + owner_score * 0.30)
    noise = np.random.normal(0, 0.05)
    final_score = np.clip(base_score + noise, 0.1, 1.0)
    
    return round(final_score, 3)


def calculate_selling_price(base_low, base_high, year, kms_driven, 
                             fuel_type, transmission, owner, condition_score):
    """
    Calculate a realistic selling price based on multiple factors.
    
    The price model considers:
    - Base price range of the brand
    - Age-based depreciation (6-10% per year)
    - Fuel type multiplier
    - Transmission premium
    - Owner history depreciation
    - Condition score multiplier
    - Random market variance
    
    Returns:
        int: Selling price in Indian Rupees
    """
    # ─── Base price in lakhs ─────────────────────────────────────
    base_price = np.random.uniform(base_low, base_high)
    
    # ─── Age depreciation ────────────────────────────────────────
    car_age = 2025 - year
    depreciation_rate = np.random.uniform(0.06, 0.10)
    depreciation = max(0.15, 1 - (car_age * depreciation_rate))
    
    # ─── Fuel type multiplier ────────────────────────────────────
    fuel_multiplier = {
        "Petrol": 1.0,
        "Diesel": 1.10,
        "CNG": 0.92,
        "Electric": 1.20
    }.get(fuel_type, 1.0)
    
    # ─── Transmission premium ────────────────────────────────────
    trans_multiplier = 1.15 if transmission == "Automatic" else 1.0
    
    # ─── Owner depreciation ──────────────────────────────────────
    owner_multiplier = {
        "First Owner": 1.0,
        "Second Owner": 0.87,
        "Third Owner": 0.73,
        "Fourth & Above": 0.60
    }.get(owner, 0.7)
    
    # ─── Condition multiplier (key image feature) ────────────────
    condition_multiplier = 0.6 + (condition_score * 0.5)
    
    # ─── High KM penalty ────────────────────────────────────────
    km_penalty = 1.0
    if kms_driven > 100000:
        km_penalty = 0.90
    if kms_driven > 150000:
        km_penalty *= 0.88
    
    # ─── Final price calculation ─────────────────────────────────
    price = (base_price * depreciation * fuel_multiplier * trans_multiplier 
             * owner_multiplier * condition_multiplier * km_penalty)
    
    # ─── Add market noise ────────────────────────────────────────
    noise = np.random.normal(0, price * 0.04)
    price = max(0.5, price + noise)
    
    return round(price * 100000)  # Convert lakhs to rupees


def generate_dataset():
    """
    Generate the complete synthetic dataset.
    
    Returns:
        pd.DataFrame: Generated car dataset with all features
    """
    print("=" * 60)
    print("  GENERATING SYNTHETIC CAR DATASET")
    print("=" * 60)
    
    records = []
    
    for _ in range(N_SAMPLES):
        # ─── Random brand and model selection ────────────────────
        brand = np.random.choice(list(BRAND_MODELS.keys()))
        info = BRAND_MODELS[brand]
        model = np.random.choice(info["models"])
        name = f"{brand} {model}"
        
        # ─── Year: weighted towards recent years ─────────────────
        year = int(np.random.choice(
            range(2005, 2025),
            p=np.array([max(0.01, 0.05 + 0.005 * (y - 2005)) for y in range(2005, 2025)]) /
              sum([max(0.01, 0.05 + 0.005 * (y - 2005)) for y in range(2005, 2025)])
        ))
        
        # ─── Fuel type selection ─────────────────────────────────
        fuel_type = np.random.choice(
            FUEL_TYPES, 
            p=[0.45, 0.35, 0.12, 0.08]
        )
        
        # ─── Transmission selection ──────────────────────────────
        transmission = np.random.choice(
            TRANSMISSIONS, 
            p=[0.62, 0.38]
        )
        
        # ─── Owner type selection ────────────────────────────────
        owner = np.random.choice(
            OWNERS, 
            p=[0.45, 0.30, 0.15, 0.10]
        )
        
        # ─── KMs driven: correlated with car age ─────────────────
        car_age = 2025 - year
        avg_km_per_year = np.random.uniform(8000, 16000)
        kms_driven = max(500, int(np.random.normal(
            car_age * avg_km_per_year, 
            car_age * avg_km_per_year * 0.2
        )))
        
        # ─── Generate condition score ────────────────────────────
        condition_score = generate_condition_score(year, kms_driven, owner)
        
        # ─── Calculate selling price ─────────────────────────────
        base_low, base_high = info["base"]
        selling_price = calculate_selling_price(
            base_low, base_high, year, kms_driven,
            fuel_type, transmission, owner, condition_score
        )
        
        records.append({
            "name": name,
            "year": year,
            "selling_price": selling_price,
            "kms_driven": kms_driven,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner": owner,
            "condition_score": condition_score
        })
    
    # ─── Create DataFrame ────────────────────────────────────────
    df = pd.DataFrame(records)
    
    # ─── Introduce ~2% missing values for realism ────────────────
    for col in ["kms_driven", "condition_score"]:
        mask = np.random.random(N_SAMPLES) < 0.02
        df.loc[mask, col] = np.nan
    
    # ─── Save to CSV ─────────────────────────────────────────────
    df.to_csv(CAR_DATA_CSV, index=False)
    
    # ─── Print dataset statistics ────────────────────────────────
    print(f"\n  Dataset saved to: {CAR_DATA_CSV}")
    print(f"  Shape: {df.shape}")
    print(f"\n  Price Statistics:")
    print(f"    Min:  Rs.{df['selling_price'].min():,.0f}")
    print(f"    Mean: Rs.{df['selling_price'].mean():,.0f}")
    print(f"    Max:  Rs.{df['selling_price'].max():,.0f}")
    print(f"\n  Missing Values: {df.isnull().sum().sum()}")
    print(f"\n  Sample Rows:")
    print(df.head().to_string(index=False))
    
    return df


# ─── Main execution ─────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_dataset()
    print("\n  Dataset generation complete!")

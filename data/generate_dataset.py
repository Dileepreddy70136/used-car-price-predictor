"""
Generate a realistic synthetic dataset for Used Car Price Prediction.
This creates a CSV file with ~5000 car listings mimicking Indian used car market data.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

N = 5000

# --- Realistic Indian car market data ---
brands_models = {
    'Maruti': ['Swift', 'Alto', 'Baleno', 'Dzire', 'WagonR', 'Vitara Brezza', 'Ertiga', 'Ciaz', 'Celerio', 'Ignis'],
    'Hyundai': ['i20', 'Creta', 'Venue', 'Verna', 'Grand i10', 'Santro', 'Tucson', 'Aura', 'i10', 'Xcent'],
    'Honda': ['City', 'Amaze', 'WR-V', 'Jazz', 'CR-V', 'Civic', 'BR-V'],
    'Toyota': ['Fortuner', 'Innova', 'Glanza', 'Yaris', 'Etios', 'Camry', 'Corolla'],
    'Tata': ['Nexon', 'Harrier', 'Tiago', 'Tigor', 'Altroz', 'Safari', 'Hexa'],
    'Mahindra': ['XUV500', 'Scorpio', 'Bolero', 'Thar', 'XUV300', 'Marazzo', 'KUV100'],
    'Ford': ['EcoSport', 'Figo', 'Endeavour', 'Aspire', 'Freestyle'],
    'Volkswagen': ['Polo', 'Vento', 'Tiguan', 'T-Roc', 'Ameo'],
    'Kia': ['Seltos', 'Sonet', 'Carnival'],
    'Renault': ['Kwid', 'Triber', 'Duster', 'Kiger'],
    'BMW': ['3 Series', '5 Series', 'X1', 'X3', 'X5'],
    'Mercedes': ['C-Class', 'E-Class', 'GLC', 'GLA', 'A-Class'],
    'Audi': ['A4', 'A6', 'Q3', 'Q5', 'Q7'],
    'Skoda': ['Rapid', 'Superb', 'Octavia', 'Kushaq'],
    'Nissan': ['Magnite', 'Kicks', 'Sunny'],
    'MG': ['Hector', 'ZS EV', 'Gloster', 'Astor'],
}

# Price range (in lakhs) for each brand (base for new car)
brand_price_range = {
    'Maruti': (4, 12), 'Hyundai': (5, 18), 'Honda': (6, 20),
    'Toyota': (7, 35), 'Tata': (5, 22), 'Mahindra': (6, 20),
    'Ford': (5, 30), 'Volkswagen': (6, 25), 'Kia': (7, 30),
    'Renault': (4, 12), 'BMW': (30, 65), 'Mercedes': (35, 75),
    'Audi': (30, 60), 'Skoda': (8, 25), 'Nissan': (5, 12),
    'MG': (10, 35),
}

# Engine capacity ranges (cc) per brand type
brand_engine = {
    'Maruti': (800, 1500), 'Hyundai': (1000, 2000), 'Honda': (1200, 2000),
    'Toyota': (1200, 2800), 'Tata': (1000, 2200), 'Mahindra': (1200, 2500),
    'Ford': (1000, 2200), 'Volkswagen': (1000, 2000), 'Kia': (1200, 2000),
    'Renault': (800, 1500), 'BMW': (1500, 3000), 'Mercedes': (1500, 3500),
    'Audi': (1400, 3000), 'Skoda': (1000, 2000), 'Nissan': (1000, 1500),
    'MG': (1400, 2000),
}

locations = [
    'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Kolkata',
    'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Chandigarh', 'Kochi',
    'Coimbatore', 'Indore', 'Nagpur', 'Bhopal', 'Visakhapatnam',
    'Thiruvananthapuram', 'Surat', 'Vadodara'
]

fuel_types = ['Petrol', 'Diesel', 'CNG', 'Electric', 'LPG']
fuel_weights = [0.45, 0.35, 0.10, 0.05, 0.05]
transmissions = ['Manual', 'Automatic']
transmission_weights = [0.65, 0.35]
owner_types = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above']
owner_weights = [0.45, 0.30, 0.15, 0.10]
seats_options = [2, 4, 5, 6, 7, 8]
seats_weights = [0.02, 0.05, 0.55, 0.08, 0.20, 0.10]

records = []

for _ in range(N):
    brand = np.random.choice(list(brands_models.keys()))
    model = np.random.choice(brands_models[brand])
    year = np.random.randint(2005, 2025)
    fuel = np.random.choice(fuel_types, p=fuel_weights)
    transmission = np.random.choice(transmissions, p=transmission_weights)
    owner = np.random.choice(owner_types, p=owner_weights)
    location = np.random.choice(locations)
    seats = np.random.choice(seats_options, p=seats_weights)

    # Engine capacity
    eng_low, eng_high = brand_engine[brand]
    engine = int(np.random.uniform(eng_low, eng_high))

    # Mileage (km/l) - inversely related to engine size
    if fuel == 'Electric':
        mileage = round(np.random.uniform(15, 25), 1)  # km/kWh
    elif fuel == 'Diesel':
        mileage = round(np.random.uniform(14, 28) - (engine - 1000) * 0.003, 1)
    else:
        mileage = round(np.random.uniform(12, 25) - (engine - 1000) * 0.004, 1)
    mileage = max(5.0, mileage)

    # Kilometers driven - correlated with age
    car_age = 2025 - year
    km_mean = car_age * np.random.uniform(8000, 18000)
    km_driven = max(500, int(np.random.normal(km_mean, km_mean * 0.2)))

    # Power (bhp)
    power = round(engine * np.random.uniform(0.05, 0.09) + np.random.normal(0, 5), 1)
    power = max(40, power)

    # Calculate price (in lakhs)
    base_low, base_high = brand_price_range[brand]
    base_price = np.random.uniform(base_low, base_high)

    # Depreciation based on age
    depreciation = 1 - (car_age * np.random.uniform(0.06, 0.10))
    depreciation = max(0.15, depreciation)

    # Adjustments
    if transmission == 'Automatic':
        base_price *= 1.15
    if fuel == 'Diesel':
        base_price *= 1.08
    elif fuel == 'CNG':
        base_price *= 0.95
    elif fuel == 'Electric':
        base_price *= 1.25

    # Owner depreciation
    owner_dep = {'First Owner': 1.0, 'Second Owner': 0.88, 'Third Owner': 0.75, 'Fourth & Above': 0.62}
    base_price *= owner_dep[owner]

    # High km penalty
    if km_driven > 100000:
        base_price *= 0.90
    if km_driven > 150000:
        base_price *= 0.85

    # Location premium
    metro_cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Kolkata', 'Pune']
    if location in metro_cities:
        base_price *= np.random.uniform(1.02, 1.08)

    price = base_price * depreciation
    price = round(max(0.5, price + np.random.normal(0, price * 0.05)), 2)

    # Convert to actual price (lakhs to rupees)
    price_inr = round(price * 100000)

    records.append({
        'Brand': brand,
        'Model': model,
        'Year': year,
        'Fuel_Type': fuel,
        'Transmission': transmission,
        'Owner_Type': owner,
        'Kilometers_Driven': km_driven,
        'Engine_CC': engine,
        'Power_BHP': power,
        'Mileage_kmpl': mileage,
        'Seats': seats,
        'Location': location,
        'Price': price_inr
    })

df = pd.DataFrame(records)

# Introduce ~3% missing values in some columns
for col in ['Engine_CC', 'Power_BHP', 'Mileage_kmpl', 'Seats']:
    mask = np.random.random(N) < 0.03
    df.loc[mask, col] = np.nan

output_path = os.path.join(os.path.dirname(__file__), 'used_cars.csv')
df.to_csv(output_path, index=False)
print(f"Dataset generated: {output_path}")
print(f"Shape: {df.shape}")
print(f"\nSample:\n{df.head()}")
print(f"\nPrice Statistics:\n{df['Price'].describe()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

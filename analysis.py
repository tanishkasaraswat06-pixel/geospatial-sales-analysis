
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

# Load the sales dataset
sales = pd.read_csv("data/store_sales_india.csv")

# Load the city coordinates
coordinates = pd.read_csv("data/city_coordinates.csv")

# Display basic information
print("SALES DATASET")
print("-----------------------")

print("Total Records:", len(sales))

print("\nDataset Columns:")
print(sales.columns.tolist())

print("\nFirst Five Records:")
print(sales.head())

print("\nMissing Values:")
print(sales.isnull().sum())

print("\nCity Coordinates:")
print(coordinates.head())

print("\nDataset loaded successfully!")

# STEP 4: STATE-WISE SALES ANALYSIS

# Group data by state
state_analysis = sales.groupby("state").agg(
    Total_Sales=("sales_inr", "sum"),
    Total_Profit=("profit_inr", "sum"),
    Total_Orders=("order_id", "nunique"),
    Total_Customers=("customer_id", "nunique")
).reset_index()

# Sort states by total sales
state_analysis = state_analysis.sort_values(
    by="Total_Sales", ascending=False
)

# Display results
print("\nSTATE-WISE SALES ANALYSIS")
print("=" * 60)
print(state_analysis.to_string(index=False))

# Calculate overall business performance
print("\nOVERALL BUSINESS SUMMARY")
print("=" * 60)
print("Total Sales: ₹", round(sales["sales_inr"].sum(), 2))
print("Total Profit: ₹", round(sales["profit_inr"].sum(), 2))
print("Total Orders:", sales["order_id"].nunique())
print("Total Customers:", sales["customer_id"].nunique())

# Save state-wise analysis
state_analysis.to_csv(
    "outputs/state_wise_analysis.csv", index=False
)

print("\nState-wise analysis saved successfully!")

# STEP 5: YEAR-WISE SALES GROWTH ANALYSIS

# Convert order_date into date format
sales["order_date"] = pd.to_datetime(sales["order_date"])

# Extract year
sales["Year"] = sales["order_date"].dt.year

# Calculate state-wise sales for each year
yearly_sales = sales.pivot_table(
    index="state",
    columns="Year",
    values="sales_inr",
    aggfunc="sum",
    fill_value=0
).reset_index()

# Calculate sales growth from 2024 to 2025
if 2024 in yearly_sales.columns and 2025 in yearly_sales.columns:

    yearly_sales["Growth_Percentage"] = np.where(
        yearly_sales[2024] != 0,
        ((yearly_sales[2025] - yearly_sales[2024])
         / yearly_sales[2024]) * 100,
        np.nan
    )

# Sort by growth percentage
yearly_sales = yearly_sales.sort_values(
    by="Growth_Percentage",
    ascending=False
)

# Display results
print("\nYEAR-WISE STATE SALES GROWTH")
print("=" * 60)
print(yearly_sales.to_string(index=False))

# Save results
yearly_sales.to_csv(
    "outputs/yearly_sales_growth.csv",
    index=False
)

print("\nYear-wise sales growth saved successfully!")

# STEP 6: SALES AND PROFIT VISUALIZATIONS

# Chart 1: Top 10 States by Sales
top_sales = state_analysis.nlargest(10, "Total_Sales")

plt.figure(figsize=(12, 6))
plt.bar(top_sales["state"], top_sales["Total_Sales"])
plt.title("Top 10 States by Total Sales")
plt.xlabel("States")
plt.ylabel("Total Sales (INR)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("visualizations/top_10_states_sales.png")
plt.show()
plt.close()


# Chart 2: Top 10 States by Profit
top_profit = state_analysis.nlargest(10, "Total_Profit")

plt.figure(figsize=(12, 6))
plt.bar(top_profit["state"], top_profit["Total_Profit"])
plt.title("Top 10 States by Total Profit")
plt.xlabel("States")
plt.ylabel("Total Profit (INR)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("visualizations/top_10_states_profit.png")
plt.show()
plt.close()

print("\nBoth visualization charts created successfully!")

# STEP 7: INTERACTIVE INDIA SALES MAP

# Calculate total sales city-wise
city_sales = sales.groupby(
    ["city", "state"], as_index=False
).agg(
    Total_Sales=("sales_inr", "sum"),
    Total_Profit=("profit_inr", "sum"),
    Total_Orders=("order_id", "nunique")
)

# Merge sales data with city coordinates
city_map_data = city_sales.merge(
    coordinates,
    on=["city", "state"],
    how="inner"
)

# Create interactive map
fig = px.scatter_geo(
    city_map_data,
    lat="latitude",
    lon="longitude",
    size="Total_Sales",
    color="Total_Sales",
    hover_name="city",
    hover_data={
        "state": True,
        "Total_Sales": ":,.2f",
        "Total_Profit": ":,.2f",
        "Total_Orders": True,
        "latitude": False,
        "longitude": False
    },
    scope="asia",
    title="India Sales Distribution by City (2024–2025)",
    color_continuous_scale="Viridis"
)

fig.update_geos(
    fitbounds="locations",
    showcountries=True,
    showland=True
)

fig.update_layout(
    title_x=0.5,
    height=700
)

# Save interactive map
fig.write_html("visualizations/india_sales_map.html")

print("\nInteractive India sales map created successfully!")

# Open map in browser
fig.show()

# STEP 8: DEMAND AND MARKET PRESENCE ANALYSIS

# Calculate sales per customer
state_analysis["Sales_Per_Customer"] = (
    state_analysis["Total_Sales"] /
    state_analysis["Total_Customers"]
)

# Calculate median demand and presence
median_demand = state_analysis["Sales_Per_Customer"].median()
median_presence = state_analysis["Total_Customers"].median()

# Classify each state
state_analysis["Market_Category"] = np.where(
    (state_analysis["Sales_Per_Customer"] >= median_demand) &
    (state_analysis["Total_Customers"] < median_presence),
    "High Demand - Low Presence",
    np.where(
        (state_analysis["Sales_Per_Customer"] >= median_demand) &
        (state_analysis["Total_Customers"] >= median_presence),
        "High Demand - High Presence",
        np.where(
            state_analysis["Total_Customers"] < median_presence,
            "Low Demand - Low Presence",
            "Low Demand - High Presence"
        )
    )
)

# Display high-demand, low-presence states
expansion_candidates = state_analysis[
    state_analysis["Market_Category"] ==
    "High Demand - Low Presence"
].sort_values("Sales_Per_Customer", ascending=False)

print("\nHIGH-DEMAND, LOW-PRESENCE STATES")
print("=" * 60)
print(expansion_candidates.to_string(index=False))

# Identify states with negative profit
avoid_candidates = state_analysis[
    state_analysis["Total_Profit"] < 0
].sort_values("Total_Profit")

print("\nSTATES REQUIRING CAUTION")
print("=" * 60)
print(avoid_candidates.to_string(index=False))

# Save complete market analysis
state_analysis.to_csv(
    "outputs/market_demand_presence.csv",
    index=False
)

print("\nDemand and presence analysis saved successfully!")

# STEP 9: FINAL EXPANSION RECOMMENDATIONS

# Select 3 expansion states based on growth
top_3_expansion = expansion_candidates.sort_values(
    by="Growth_Percentage",
    ascending=False
).head(3)

# Select 2 states to avoid based on lowest profit
top_2_avoid = avoid_candidates.sort_values(
    by="Total_Profit",
    ascending=True
).head(2)

print("\nTOP 3 EXPANSION RECOMMENDATIONS")
print("=" * 60)
print(top_3_expansion[
    ["state", "Total_Sales", "Total_Profit",
     "Total_Customers", "Sales_Per_Customer",
     "Growth_Percentage"]
].to_string(index=False))

print("\nTOP 2 STATES TO AVOID")
print("=" * 60)
print(top_2_avoid[
    ["state", "Total_Sales", "Total_Profit",
     "Growth_Percentage"]
].to_string(index=False))

# Save recommendations
top_3_expansion.to_csv(
    "outputs/expansion_recommendations.csv",
    index=False
)

top_2_avoid.to_csv(
    "outputs/states_to_avoid.csv",
    index=False
)

print("\nFinal recommendations saved successfully!")

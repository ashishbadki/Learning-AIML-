# Challenge 1: Temperature Expert System
# Easy

# Create a Python system that classifies temperature.
# Requirements:
# - Temperature above 35 → Hot.
# - Temperature 25–35 → Warm.
# - Temperature 15–24 → Pleasant.
# - Temperature below 15 → Cold.
# - Take temperature from the user.

def classify_temperature(temp):
    if temp > 35:
        return "Hot"
    elif 25 <= temp <= 35:
        return "Warm"
    elif 15 <= temp < 25:
        return "Pleasant"
    else:
        return "Cold"

temperature = float(input("Enter the temperature in Celsius: "))
print(f"The temperature is {classify_temperature(temperature)}.")
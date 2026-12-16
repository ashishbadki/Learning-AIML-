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
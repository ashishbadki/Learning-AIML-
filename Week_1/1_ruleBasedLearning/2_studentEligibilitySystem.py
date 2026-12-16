# Challenge 2: Student Eligibility System
# Intermediate

# Build a rule-based college eligibility checker.

# Rules:
# - Attendance must be at least 75%.
# - Marks must be at least 40%.
# - Both conditions satisfied → Eligible.
# - Otherwise → Not Eligible.
# Bonus: Display the exact reason for rejection.

def check_eligibility(attendance, marks):
    if attendance < 75 and marks < 40:
        return "Not Eligible: Attendance is below 75% and Marks are below 40%."
    elif attendance < 75 and marks > 40:
        return "Not Eligible: Attendance is below 75%."
    elif attendance > 75 and marks < 40:
        return "Not Eligible: Marks are below 40%."
    else:
        return "Eligible"

attendance = float(input("Enter attendance percentage: "))
marks = float(input("Enter marks percentage: "))
result = check_eligibility(attendance, marks)
print(result)
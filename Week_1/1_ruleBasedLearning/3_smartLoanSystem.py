# Challenge 3: Smart Loan Eligibility System
# Advanced

# Build a rule-based loan screening system.

# Rules:
# - Age must be at least 21.
# - Monthly income must be at least ₹25,000.
# - Credit score must be at least 650.
# - If all conditions pass → Eligible for further review.
# - Otherwise → Not Eligible.
# Bonus:
# - Display failed conditions.
# - Generate a final decision report.
# - Handle invalid user inputs.

def check_loan_eligibility(age, monthly_income, creditscore):
    reasons = []
    if age < 21:
        reasons.append("Age is below 21.")
    if monthly_income < 25000:
        reasons.append("Monthly income is below ₹25,000.")
    if creditscore < 650:
        reasons.append("Credit score is below 650.")

    if not reasons:
        return "Eligible for further review."
    else:
        return "Not Eligible: " + " ".join(reasons)



age = int(input("Enter age: "))
monthly_income = float(input("Enter monthly income (in ₹): "))
creditscore = int(input("Enter credit score: "))

#Final decision report
result = check_loan_eligibility(age, monthly_income, creditscore)
print(result)
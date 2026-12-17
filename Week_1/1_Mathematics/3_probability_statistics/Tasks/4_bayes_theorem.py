p_disease = 0.01

p_positive_given_disease = 0.99

p_positive_given_no_disease = 0.05

p_no_disease = 1 - p_disease

p_positive = (
    p_positive_given_disease * p_disease
    +
    p_positive_given_no_disease * p_no_disease
)

p_disease_given_positive = (
    p_positive_given_disease * p_disease
) / p_positive

print(
    "Probability of disease given positive test:",
    p_disease_given_positive
)
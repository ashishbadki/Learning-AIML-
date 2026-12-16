import pandas as pd
import numpy as np

np.random.seed(42)

#np.random.seed(42) is used to set the seed for NumPy's random number generator. This ensures that the random numbers generated are reproducible, meaning that every time you run the code, you will get the same random numbers. This is useful for debugging and testing purposes, as it allows you to have consistent results across different runs of the code.

students = 40

study_hours = np.random.randint(1, 11, students)

#np.random.randint(1, 11, students) generates an array of random integers between 1 and 10 (inclusive) for the number of students specified. In this case, it generates random study hours for 40 students.

sleep_hours = np.random.randint(5, 11, students)

#np.random.randint(5, 11, students) generates an array of random integers between 5 and 10 (inclusive) for the number of students specified. In this case, it generates random sleep hours for 40 students.

marks = study_hours * 10 + sleep_hours * 5 + np.random.randint(-5, 6, students)

#np.random.randint(-5, 6, students) generates an array of random integers between -5 and 5 (inclusive) for the number of students specified. This is used to introduce some randomness or noise into the marks calculation.

marks = np.clip(marks, 0, 100)

df = pd.DataFrame({
    'Study Hours': study_hours.round(1),
    'Sleep Hours': sleep_hours.round(1),
    'Marks': marks.round(1)
})

df.to_csv('student_data.csv', index=False)

print(df)
print("Total number of students:", len(df))


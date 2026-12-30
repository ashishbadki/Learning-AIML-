# 🚀 AI/ML Engineering Journey

**My journey from learning Python and Machine Learning fundamentals to becoming a professional AI/ML Engineer.**

This repository documents my learning journey in Artificial Intelligence and Machine Learning. It contains topic-based exercises, practical implementations, mini-projects, and notes.

My goal is not just to complete courses but to develop strong engineering fundamentals and the ability to build, deploy, and maintain real-world AI/ML systems.

---

## 🎯 My Goal

To become a skilled **AI/ML Engineer / AI Engineer**, capable of designing and building production-ready intelligent systems and targeting opportunities with **₹50 LPA+ compensation in India and international markets.**

### My Learning Philosophy

- Learn concepts from fundamentals.
- Understand the mathematics behind algorithms.
- Implement concepts using Python.
- Solve practical coding challenges.
- Build real-world projects.
- Write clean, readable, maintainable code.
- Track progress consistently.
- Focus on engineering skills, not just theoretical knowledge.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Mathematics | Linear Algebra, Statistics, Probability, Calculus |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| NLP | Transformers, Hugging Face |
| Generative AI | LLMs, RAG, Fine-tuning |
| Backend | FastAPI |
| Databases | SQL, MongoDB, Vector Databases |
| Tools | Git, GitHub, VS Code, Jupyter |
| Deployment | Docker, Cloud, CI/CD |

---

## 📚 Learning Roadmap

My learning journey is divided into multiple levels.

- [ ] **Level 0:** Software Engineering Fundamentals
  - Python Programming
  - Data Structures and Algorithms
  - Object-Oriented Programming
  - Type Hints and Pydantic
  - File Handling and Serialization
  - Async Programming
  - Git and GitHub
  - Testing and Debugging

- [ ] **Level 1:** Mathematics for AI/ML
  - Linear Algebra
  - Probability
  - Statistics
  - Calculus
  - Optimization

- [ ] **Level 2:** Machine Learning
  - Supervised Learning
  - Unsupervised Learning
  - Regression and Classification
  - Decision Trees and Ensemble Learning
  - Feature Engineering
  - Model Evaluation
  - Model Optimization

- [ ] **Level 3:** Deep Learning
  - Neural Networks
  - Backpropagation
  - CNNs
  - RNNs and LSTMs
  - Transformers
  - PyTorch

- [ ] **Level 4:** NLP and Generative AI
  - NLP Fundamentals
  - Embeddings
  - Attention Mechanism
  - LLM Architecture
  - Prompt Engineering
  - Fine-tuning
  - RAG Systems

- [ ] **Level 5:** AI Engineering
  - FastAPI
  - Vector Databases
  - AI Agents
  - MCP
  - Model Serving
  - Docker
  - MLOps
  - Monitoring and Evaluation

- [ ] **Level 6:** Production-Ready AI Projects
  - End-to-end ML Applications
  - AI-powered Applications
  - Scalable AI Systems
  - Deployment and Monitoring

---

## 📅 Daily Progress Tracker

Work is grouped by learning week and topic rather than by day.

Every day will contain:
- Concepts studied
- Coding exercises
- Practical implementations
- Challenges completed
- Important learnings
- Mistakes and improvements

### Daily Progress

| Day | Topics | Practical Work | Status |
|---|---|---|---|
| Day 01 | AI Fundamentals | Practical implementations | In Progress |
| Day 02 | Rule-Based AI | Python Rule System | In Progress |
| Day 03 | Introduction to ML | ML Fundamentals | Pending |

*This table will be updated regularly as I progress.*

---

## 📂 Repository Structure

```text
Learning-AIML/
├── Week_0_Mathematical_Foundations/
│   ├── 01_Linear_Algebra/
│   ├── 02_Calculus/
│   ├── 03_Probability_Statistics/
│   └── 04_Information_Theory/
├── Week_1_ML_Foundations/
│   ├── 01_Tokenization/
│   ├── 02_Transformer_Architecture/
│   │   ├── numpy_implementation/
│   │   └── pytorch_implementation/
│   ├── 03_Word_Embeddings/
│   │   ├── scripts/
│   │   ├── src/
│   │   └── tests/
│   └── 04_Classical_ML/
│       └── 01_Linear_Regression/
├── Week_2_Neural_Networks/
│   ├── 01_Artificial_Neuron/
│   ├── 02_Multiple_Neurons/
│   ├── 03_Activation_Functions/
│   └── 04_Dense_Layers/
├── projects/
│   ├── calculus_explorer/
│   └── house_price_prediction_lab/
└── README.md
```

Only weeks and topics with existing work are present. New learning areas will be added when they have content to organize.

---

## 📈 Progress Tracking

I believe consistency matters more than simply completing a course.

I will measure my progress based on:

- Concepts understood
- Coding problems solved
- Practical implementations completed
- Projects developed
- Technical skills acquired
- Ability to explain concepts independently

---

## 💡 My Commitment

1. Code every day.
2. Understand before moving to the next topic.
3. Implement what I learn instead of only watching lectures.
4. Push completed work to GitHub regularly.
5. Write meaningful commit messages.
6. Revisit difficult concepts.
7. Build projects that solve real-world problems.

**This repository is more than a collection of Python files. It is a record of my growth as an engineer.**

---

## 🔗 Connect With Me

- **GitHub:** [@ashishbadki](https://github.com/ashishbadki)
- **LeetCode:** [@ashishbadki03](https://leetcode.com/u/ashishbadki03/)

---

⭐ If you find this learning journey useful, feel free to explore the repository and follow along!

**One day at a time. One concept at a time. Building towards becoming an AI/ML Engineer.** 🚀

## Running Projects and Tests

Use the project's own `requirements.txt` when it lists dependencies. Some existing exercises do not have a dependency file, and two project requirement files are currently empty, so check the imports in an exercise before running it.

Run the word-embedding explorer from its project directory:

```bash
cd Week_1_ML_Foundations/03_Word_Embeddings
python -m pip install -r requirements.txt
python main.py
```

Run the house-price experiment from its project directory. The California Housing dataset is fetched by scikit-learn when needed:

```bash
cd projects/house_price_prediction_lab
python -m pip install -r requirements.txt
python src/train.py
```

Run tests from each project's directory so the existing local imports resolve:

```bash
cd Week_1_ML_Foundations/01_Tokenization
python -m pytest -q

cd ../03_Word_Embeddings
python -m pytest -q tests

cd ../../Week_2_Neural_Networks/01_Artificial_Neuron
python -m pytest -q

cd ../04_Dense_Layers
python -m pytest -q
```

For Transformer tests, run these commands from the repository root:

```bash
cd Week_1_ML_Foundations/02_Transformer_Architecture
python -m pytest -q numpy_implementation
python -m pytest -q pytorch_implementation
```

The PyTorch tests require PyTorch to be installed in the active Python environment.

🩺 AI-Powered Medical Image Analysis System

An AI-based web application that analyzes chest X-ray images and predicts whether the lungs are Normal or show signs of Pneumonia using Deep Learning.

---

🚀 Features

- Upload chest X-ray images
- AI-based disease prediction
- Confidence score display
- Clean Streamlit UI
- Training accuracy & loss visualization
- Confusion matrix evaluation

---

🧠 Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

---

📁 Project Structure

AI-Medical-Image-Analysis/
│
├── app.py
├── models/
│   └── my_model.keras
├── src/
│   └── train.py
├── outputs/
│   ├── training_results.png
│   └── confusion_matrix.png
├── requirements.txt
└── README.md

---

⚙️ Installation

Create virtual environment

python -m venv venv
venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

---

🏋️ Train the Model

python src/train.py

This will:

- Train the CNN model
- Save model in "models/"
- Generate graphs in "outputs/"

---

🌐 Run the App

streamlit run app.py

---

📊 Model Performance

- High training and validation accuracy
- Low loss after training
- Confusion matrix used for evaluation

---

🖼️ Output

- Prediction: Normal / Pneumonia
- Confidence score
- Diagnosis message

---

⭐ Support

If you like this project, give it a star on GitHub.
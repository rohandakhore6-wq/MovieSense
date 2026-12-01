import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

# Load your TF-IDF vectorizer and trained model
with open("vectorizer.pkl", "rb") as f:
  vectorizer = pickle.load(f)

with open("model.pkl", "rb") as f:
  model = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
  prediction = None
  input_text = ""

  if request.method == "POST":
    input_text = request.form.get("text_input", "")
    if input_text.strip():
      # Transform text using your TF-IDF vectorizer
      features = vectorizer.transform([input_text])
      # Predict using your model
      result = model.predict(features)[0]
      prediction = str(result)

  return render_template(
      "index.html", prediction=prediction, input_text=input_text
  )


if __name__ == "__main__":
  app.run(debug=True)

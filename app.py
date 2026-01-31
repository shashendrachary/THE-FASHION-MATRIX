from flask import Flask, render_template, request
import os, cv2, numpy as np, re
from dotenv import load_dotenv
from groq import Groq

load_dotenv(".env")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_human_present(path):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    return len(faces) > 0


def detect_skin_tone(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    b = np.mean(img)
    if b > 170:
        return "Light"
    elif b > 110:
        return "Medium"
    return "Dark"


def predict_gender(path):
    return "Male"  # internal only, not displayed


def get_style_recommendation(skin_tone, gender):
    prompt = f"""
Give exactly 5 short styling recommendations for a {gender} with {skin_tone} skin tone.
Numbered points only. No paragraphs.
"""
    r = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return r.choices[0].message.content


def get_product_recommendations(skin_tone):
    return [
        {"name": "Black T-Shirt", "link": "https://www.myntra.com/search?q=black+tshirt"},
        {"name": "Dark Blue Jeans", "link": "https://www.myntra.com/search?q=dark+blue+jeans"},
        {"name": "White Sneakers", "link": "https://www.myntra.com/search?q=white+sneakers"},
        {"name": "Bold Hoodie", "link": "https://www.myntra.com/search?q=hoodie"}
    ]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("image")

    if not file or file.filename == "":
        return render_template("index.html", error="Please upload an image")

    if allowed_file(file.filename):
        path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(path)

        if not is_human_present(path):
            return render_template("index.html", error="No person detected in image")

        skin_tone = detect_skin_tone(path)
        gender = predict_gender(path)

        text = get_style_recommendation(skin_tone, gender)
        styles = [s.strip() for s in re.split(r"\d+\.\s*", text) if s.strip()]
        products = get_product_recommendations(skin_tone)

        return render_template(
            "index.html",
            skin_tone=skin_tone,
            styles=styles,
            products=products
        )

    return render_template("index.html", error="Invalid file format")


if __name__ == "__main__":
    app.run(debug=True)

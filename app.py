import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# --------------------------
# Paths
# --------------------------
UPLOAD_FOLDER = r"skin project\static\uploads"
OUTPUT_FOLDER = r"skin project\static\outputs"

# Load your trained model
model = load_model(r"skin project\skin_canser_segmentation.keras")

IMG_SIZE = 256

# --------------------------
# Segmentation + Circle Function
# --------------------------
def segment_and_draw_circle(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return None, None

    orig = img.copy()
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0
    img_input = np.expand_dims(img_norm, axis=0)

    pred = model.predict(img_input)[0]
    pred = (pred > 0.5).astype(np.uint8)
    pred = cv2.resize(pred, (w, h))

    mask = (pred * 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        (x, y), r = cv2.minEnclosingCircle(c)
        cv2.circle(orig, (int(x), int(y)), int(r), (0, 0, 255), 3)

    return orig, mask

# --------------------------
# Routes
# --------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]

        if file:
            # --------------------------
            # Upload path (no os)
            # --------------------------
            upload_path = f"{UPLOAD_FOLDER}/{file.filename}"
            file.save(upload_path)

            circled_img, mask_img = segment_and_draw_circle(upload_path)

            # --------------------------
            # Output paths (no os)
            # --------------------------
            output_img_path = f"{OUTPUT_FOLDER}/circle_{file.filename}"
            output_mask_path = f"{OUTPUT_FOLDER}/mask_{file.filename}"

            cv2.imwrite(output_img_path, circled_img)
            cv2.imwrite(output_mask_path, mask_img)

            # --------------------------
            # Pass paths to template
            # --------------------------
            return render_template(
                "index.html",
                orig_image=f"uploads/{file.filename}",
                output_image=f"outputs/circle_{file.filename}",
                mask_image=f"outputs/mask_{file.filename}"
            )

    return render_template("index.html")

# --------------------------
if __name__ == "__main__":
    app.run(debug=True)

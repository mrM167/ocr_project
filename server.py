from flask import Flask, request, jsonify
from flask_cors import CORS
from ocr_pipeline import TripleOCRPipeline
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # allows the HTML file to call the API

pipeline = TripleOCRPipeline()  # loads once on startup

@app.route('/ocr', methods=['POST'])
def ocr():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    img  = Image.open(io.BytesIO(file.read())).convert('RGB')
    arr  = np.array(img)

    # Run EasyOCR
    easy_results = pipeline.easy_reader.readtext(arr, detail=1, paragraph=False)

    regions = []
    full_lines = []
    for (bbox, text, conf) in easy_results:
        regions.append({
            'text':       text,
            'confidence': round(float(conf), 4),
            'engine':     'EasyOCR'
        })
        full_lines.append(text)

    return jsonify({
        'regions':   regions,
        'full_text': '\n'.join(full_lines)
    })

if __name__ == '__main__':
    app.run(port=5000, debug=False)
import os
import time
import threading
import traceback
import webbrowser
from flask import Flask, request, jsonify, render_template

from core.pipeline import inspect_pcb

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB per upload

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/inspect", methods=["POST"])
def inspect():
    """
    POST /inspect
    Form fields: template (file), test (file)
    """
    try:
        template_file = request.files.get("template")
        test_file     = request.files.get("test")

        if not template_file or not test_file:
            return jsonify({"error": "Both 'template' and 'test' image files are required."}), 400

        result = inspect_pcb(template_file.read(), test_file.read())
        return jsonify(result)

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    url  = f"http://localhost:{port}"

    def _open_browser():
        time.sleep(1.3)
        webbrowser.open(url)

    threading.Thread(target=_open_browser, daemon=True).start()

    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │  PCB Inspector running at {url}  │")
    print(f"  │  Press Ctrl+C to stop               │")
    print(f"  └─────────────────────────────────────┘\n")

    app.run(debug=False, host="0.0.0.0", port=port)

import os
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

# Create Azure OpenAI client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),   
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")   
)

# Deployment name (from Azure portal)
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/grok/invoke", methods=["POST"])
def invoke_grok():
    data = request.get_json()
    prompt = data.get("prompt")
    if not prompt:
        return jsonify({"error": "Missing prompt"}), 400

    try:
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),   # Azure deployment name, not model ID
            messages=[{"role": "user", "content": prompt}]
        )
        return jsonify({"response": response.choices[0].message.content})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

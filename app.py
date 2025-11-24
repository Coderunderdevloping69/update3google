import os
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import stock_engine
import razorpay
import random
import time

# Explicit template folder
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))
app = Flask(__name__, template_folder=template_dir)
CORS(app)

# --- RAZORPAY CONFIGURATION ---
RAZORPAY_KEY_ID = "rzp_test_Rja5PdjnHlP9sV"
RAZORPAY_KEY_SECRET = "UIIQbKCEt5t17XFZgkEV3z9b"

# ==========================================
#              PAGE ROUTES
# ==========================================

@app.route('/')
def home(): return render_template('index.html')

@app.route('/dashboard')
def dashboard(): return render_template('dashboard.html')

@app.route('/learn')
def learn(): return render_template('learn.html')

@app.route('/news')
def news(): return render_template('news.html')

@app.route('/ipo')
def ipo(): return render_template('ipo.html')

@app.route('/pricing')
def pricing(): return render_template('pricing.html')

@app.route('/profile')
def profile(): return render_template('profile.html')

@app.route('/login')
def login(): return render_template('login.html')

@app.route('/signup')
def signup(): return render_template('signup.html')

# --- NEW: PAYMENT STATUS PAGES ---
@app.route('/payment_success')
def payment_success():
    return render_template('success.html')

@app.route('/payment_failure')
def payment_failure():
    return render_template('failure.html')
# ---------------------------------

@app.route('/module/<module_id>')
def module_page(module_id):
    content = stock_engine.get_module_content(module_id)
    if content: return render_template('module.html', data=content)
    return "Module not found", 404

@app.route('/health', methods=['GET'])
def health(): return jsonify({"status": "alive"})

# ==========================================
#               API ROUTES
# ==========================================

@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        ticker = data.get('ticker', 'TCS')
        result = stock_engine.analyze_ticker(ticker)
        if result: return jsonify(result)
        return jsonify({"error": "Ticker not found"}), 404
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route('/api/market_status', methods=['GET'])
def market_status():
    try:
        result = stock_engine.analyze_ticker('^NSEI')
        if result:
            result['ticker'] = "NIFTY 50"
            return jsonify(result)
        return jsonify({"error": "Data unavailable"}), 500
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        user_msg = request.json.get('message', '')
        response = stock_engine.get_chat_response(user_msg)
        return jsonify({"response": response})
    except: return jsonify({"response": "Connection error."})

@app.route('/api/news_analysis', methods=['GET'])
def get_news():
    try: return jsonify(stock_engine.get_ai_news())
    except Exception as e: return jsonify({"error": str(e)}), 500

@app.route('/api/ticker_data', methods=['GET'])
def get_ticker_data():
    try: return jsonify(stock_engine.get_nifty_ticker_data())
    except: return jsonify([])

@app.route('/api/ipo_data', methods=['GET'])
def get_ipo_data():
    try: return jsonify(stock_engine.get_ipo_data())
    except: return jsonify([])

@app.route('/api/send_otp', methods=['POST'])
def send_otp():
    return jsonify({"status": "success", "message": "OTP Sent"})

# --- PAYMENT API ---
@app.route('/api/create_order', methods=['POST'])
def create_order():
    try:
        # Lazy load client
        client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))
        
        data = request.json
        amount = data.get('amount')
        if not amount: return jsonify({"error": "Amount missing"}), 400

        order_data = {
            "amount": amount, "currency": "INR",
            "receipt": f"rcpt_{int(time.time())}", "payment_capture": 1
        }
        order = client.order.create(data=order_data)
        
        return jsonify({
            "id": order['id'], "amount": order['amount'], "key": RAZORPAY_KEY_ID
        })
    except Exception as e:
        print(f"Razorpay Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/verify_payment', methods=['POST'])
def verify_payment():
    try:
        client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))
        data = request.json
        client.utility.verify_payment_signature({
            'razorpay_order_id': data.get('razorpay_order_id'),
            'razorpay_payment_id': data.get('razorpay_payment_id'),
            'razorpay_signature': data.get('razorpay_signature')
        })
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "failed", "error": str(e)}), 400

if __name__ == '__main__':
    print("\n--- AlphaFlow Server Started ---")
    print("✅ Server running on: http://0.0.0.0:5001")
    app.run(debug=True, host='0.0.0.0', port=5001)

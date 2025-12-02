from flask import Flask, render_template, request
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# Load and preprocess data

data = pd.read_csv('mp/traffic_volume_data.csv')
data = data.sort_values(by=['date_time'], ascending=True).reset_index(drop=True)

# Add date-time features
data['date_time'] = pd.to_datetime(data['date_time'])
data.loc[data['is_holiday'] != 'None', 'is_holiday'] = 1
data.loc[data['is_holiday'] == 'None', 'is_holiday'] = 0
data['is_holiday'] = data['is_holiday'].astype(int)
data['hour'] = data['date_time'].dt.hour
data['month_day'] = data['date_time'].dt.day
data['weekday'] = data['date_time'].dt.weekday + 1
data['month'] = data['date_time'].dt.month
data['year'] = data['date_time'].dt.year

# Select numeric columns
numeric_columns = ['is_holiday', 'temperature', 'weekday', 'hour', 'month_day', 'year', 'month']
X = data[numeric_columns]
y = data['traffic_volume']

# Scale data
x_scaler = MinMaxScaler()
X_scaled = x_scaler.fit_transform(X)
y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()

# Train model
regr = MLPRegressor(random_state=1, max_iter=500)
regr.fit(X_scaled, y_scaled)

print("✅ Model trained successfully!")

# -------------------------
# Flask App Setup
# -------------------------
app = Flask(__name__, static_url_path='')


@app.route('/')
def root():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Input values from HTML form
        is_holiday = 1 if request.form['isholiday'] == 'yes' else 0
        temperature = float(request.form['temperature'])
        D = request.form['date']
        hour = int(request.form['time'][:2])
        month_day = int(D[8:])
        year = int(D[:4])
        month = int(D[5:7])
        weekday = 0  # Optional (can be computed later if needed)

        # Prepare final input
        final = [[is_holiday, temperature, weekday, hour, month_day, year, month]]

        # Scale and predict
        final_scaled = x_scaler.transform(final)
        output_scaled = regr.predict(final_scaled)[0]
        output = y_scaler.inverse_transform([[output_scaled]])[0][0]

        # Determine traffic category
        if output <= 2000:
            traffic_status = "🟢 Clean / Low Traffic"
        elif output <= 4500:
            traffic_status = "🟡 Moderate Traffic"
        else:
            traffic_status = "🔴 Heavy Traffic"

        # Show result
        return render_template(
            'output.html',
            prediction_text=f"Predicted Traffic Volume: {output:.2f}",
            traffic_status=traffic_status
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == '__main__':
    app.run(debug=True)

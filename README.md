##🌞 Solar Energy Forecasting using LSTM---------

This project forecasts solar power generation in Delhi using NASA POWER weather data and a Long Short-Term Memory (LSTM) neural network.
It automatically fetches the last 10 years of weather data (temperature, wind speed, solar radiation), cleans it, trains a deep learning model, and predicts future solar radiation for up to 30 days.

##🚀 Features---------------

📡 Automatic Data Fetching → Uses NASA POWER API to download daily weather data (last 10 years).

🧹 Data Cleaning → Removes raw metadata, converts dates, and selects only useful features.

🤖 Deep Learning Model (LSTM) → Trained to forecast solar radiation based on past weather patterns.

📊 Evaluation Metrics → MAE, RMSE, and loss curves to check model accuracy.

🔮 Future Forecasting → Predicts solar radiation for the next 30 days beyond the dataset.

🌍 Deployment Ready → Can be hosted on Streamlit Cloud for easy demo and sharing.

##🛠️ Tech Stack---------

Python

Pandas, NumPy → Data handling

Matplotlib → Visualization

scikit-learn → Scaling & preprocessing

TensorFlow / Keras → LSTM model

Requests → NASA API integration

Streamlit → Deployment & UI

##📈 Outputs----------------

✅ Actual vs Predicted solar radiation plots

✅ Training vs Validation loss curves

✅ 30-day future solar forecast

##🌐 Deployment
-- Deploy on Streamlit Cloud

##💡 Motivation & Applications

With the world moving towards clean and renewable energy, solar power plays a vital role in reducing carbon emissions. However, solar energy is highly weather-dependent, which makes accurate forecasting essential.

Why Forecast Solar Energy?

⚡ Grid Stability → Helps balance supply and demand in power grids.

☀️ Solar Plant Operation → Optimizes scheduling and reduces downtime.

💰 Energy Trading → Supports better planning in electricity markets.

🌍 Sustainability → Encourages higher adoption of renewable energy sources.

This project demonstrates how AI + weather data can be combined to make renewable energy more reliable and efficient.

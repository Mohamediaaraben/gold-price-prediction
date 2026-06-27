# 📈 Gold Price Prediction & Decision-Support System

A decision-support system that forecasts gold prices using **time-series modeling** on a 60-day look-back window, enriched with **NLP sentiment analysis** of financial news. Built as my Master's thesis project in Data Science for Economics & Finance, with an **interactive web dashboard** to explore the data and predictions.

🔗 **[View the live interactive dashboard »](https://mohamediaaraben.github.io/gold-price-prediction/dashboard.html)**

> **Tools:** Python · Pandas · NumPy · Scikit-learn · TensorFlow/Keras (LSTM) · ARIMA · NLP (FinBERT) · Streamlit · Plotly · Power BI · Git
> **Skills shown:** data collection & cleaning · exploratory data analysis · time-series modeling · sentiment analysis · KPI tracking · dashboarding · communicating insights for decision-making

---

## 🎯 Project Goal

Gold is a key indicator in financial markets and plays a central role in economic decision-making, which makes forecasting its price highly valuable. This project builds a decision-support system that analyzes historical price data **and** financial news to deliver clear insights and recommendations.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **MAPE** (mean abs. % error) | **0.71%** |
| **MAE** (mean absolute error) | $15.89 |
| **RMSE** | $19.63 |
| Training points | 1,413 |
| Test points | 354 |

The model tracks the actual gold price closely on the held-out test set, demonstrating that the look-back approach captures the trend well.

---

## 🗂️ Data

- **Asset:** Gold futures (ticker `GC=F`).
- **Period:** 2018 – 2024, daily closing price.
- **Note:** the dataset in this repo is reconstructed on realistic historical price levels for portfolio/demo purposes; the pipeline works identically on live Yahoo Finance data via `yfinance`.

---

## ⚙️ Method

1. **Data preparation** — clean prices with Pandas, scale to 0–1 with `MinMaxScaler`, build 60-day look-back sequences.
2. **Modeling** — LSTM neural network (thesis) with an ARIMA baseline; this repo ships a lightweight reproducible model so anyone can run it instantly.
3. **News sentiment (NLP)** — FinBERT scores financial headlines to add a market-sentiment signal.
4. **Visualization** — interactive dashboard (this repo), plus Streamlit and Power BI versions.

---

## 📁 Repository Structure

| File | Description |
|------|-------------|
| `dashboard.html` | Interactive web dashboard (charts + KPIs + method) |
| `analysis.py` | Full pipeline: load to scale to model to evaluate to export |
| `gold_prices.csv` | Historical gold price dataset |
| `predictions.csv` | Model predictions vs actual on the test set |
| `metrics.json` | Saved evaluation metrics |

---

## ▶️ How to Run

```bash
pip install pandas numpy scikit-learn
python analysis.py          # prints metrics and writes predictions.csv
# then open dashboard.html in any browser
```

---

## 👤 Author

**Mohamed Iaaraben** — Data Analyst (Columbus, OH)
M.S. Data Science for Economics & Finance · SQL · Python · Power BI
📫 mohamediaaraben.contact@gmail.com · [LinkedIn](https://www.linkedin.com/in/mohamed-iaaraben-6a0997274/) · [GitHub](https://github.com/Mohamediaaraben)

# Project Documentation: Jet Engine Health Monitoring System

## Project Overview

This project is a predictive maintenance system for jet engines, consisting of two main components:

1. **Flask Backend (flask_app)**: A Python Flask API that uses machine learning to predict the Remaining Useful Life (RUL) and health percentage of jet engines based on sensor data from the NASA C-MAPSS dataset (FD001 subset).

2. **React Frontend (react_app)**: A web dashboard built with React and Vite that visualizes engine health data fetched from the Flask API, displaying trends in a line chart with color-coded health indicators.

The system allows users to select an engine and view its health degradation over time, with predictions for maintenance needs.

## Flask Backend

The Flask backend handles data processing, machine learning model training, and API endpoints for serving predictions.

### Key Files

#### app.py

This is the main Flask application file that sets up the API server, loads the trained model, and defines endpoints.

**Functionality:**
- Initializes a Flask app with CORS enabled for cross-origin requests from the React frontend.
- Loads a pre-trained RandomForestRegressor model, MinMaxScaler, and feature list from the `model.py` module.
- Loads test data from `test_FD001.txt` (NASA C-MAPSS dataset) into a Pandas DataFrame.
- Defines two API endpoints: `/engines` and `/engine/<int:eid>`.

**Code Explanation:**

```python
from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
from model import train_model

app = Flask(__name__)
CORS(app)

model, scaler, features = train_model()
```

- Imports necessary libraries: Flask for the web framework, CORS for handling cross-origin requests, Pandas for data manipulation, and the custom `train_model` function.
- Creates a Flask app instance and enables CORS.
- Calls `train_model()` to get the trained model, scaler, and feature names.

```python
cols = ["engine_id","cycle"] + [f"op_{i}" for i in range(1,4)] + [f"s_{i}" for i in range(1,22)]
test = pd.read_csv(
    "test_FD001.txt",
    sep=r"\s+",
    header=None
).iloc[:, :len(cols)]

test.columns = cols
```

- Defines column names for the dataset: engine_id, cycle, 3 operational settings (op_1 to op_3), and 21 sensor readings (s_1 to s_21).
- Loads the test data using Pandas, handling space-separated values without headers.
- Assigns the defined column names to the DataFrame.

```python
@app.route("/engine/<int:eid>")
def engine_data(eid):
    df = test[test.engine_id == eid]
    X = scaler.transform(df[features])
    df["RUL"] = model.predict(X)

    max_rul = df["RUL"].max()
    df["health"] = (df["RUL"] / max_rul) * 100

    return jsonify(df[["cycle","health","RUL"]].to_dict(orient="records"))
```

- Endpoint to get data for a specific engine by ID.
- Filters the test data for the requested engine.
- Scales the features using the trained scaler.
- Predicts RUL for each cycle using the RandomForest model.
- Calculates health percentage as (RUL / max_RUL) * 100.
- Returns JSON data with cycle, health, and RUL for each data point.

```python
@app.route("/engines")
def engines():
    return jsonify(sorted(test.engine_id.unique().tolist()))
```

- Endpoint to get a list of all unique engine IDs in the test dataset.
- Returns a sorted JSON array of engine IDs.

```python
if __name__ == "__main__":
    app.run(debug=True)
```

- Runs the Flask app in debug mode when the script is executed directly.

#### model.py

This file contains the machine learning model training logic using the training dataset.

**Functionality:**
- Loads and preprocesses the training data from `train_FD001.txt`.
- Calculates Remaining Useful Life (RUL) for each engine cycle.
- Trains a RandomForestRegressor model to predict RUL based on sensor data.
- Returns the trained model, scaler, and feature list for use in the main app.

**Code Explanation:**

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

def train_model():
```

- Imports required libraries: Pandas and NumPy for data handling, scikit-learn for ML.
- Defines the `train_model` function.

```python
    cols = ["engine_id","cycle"] + [f"op_{i}" for i in range(1,4)] + [f"s_{i}" for i in range(1,22)]
    train = pd.read_csv(
        "train_FD001.txt",
        sep=r"\s+",
        header=None
    ).iloc[:, :len(cols)]

    train.columns = cols
```

- Same data loading logic as in app.py, but for the training dataset.

```python
    rul = train.groupby("engine_id")["cycle"].max().reset_index()
    rul.columns = ["engine_id","max"]
    train = train.merge(rul, on="engine_id")
    train["RUL"] = train["max"] - train["cycle"]
    train.drop("max", axis=1, inplace=True)
```

- Calculates the maximum cycle for each engine (end of life).
- Merges this back to create RUL = max_cycle - current_cycle for each row.
- Drops the temporary "max" column.

```python
    features = [c for c in train.columns if c not in ["engine_id","cycle","RUL"]]

    scaler = MinMaxScaler()
    X = scaler.fit_transform(train[features])
    y = train["RUL"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    return model, scaler, features
```

- Defines features as all columns except engine_id, cycle, and RUL.
- Fits a MinMaxScaler on the features and transforms the training data.
- Trains a RandomForestRegressor with 100 trees and fixed random state.
- Returns the model, scaler, and feature list.

### Data Handling

The system uses the NASA C-MAPSS FD001 dataset:
- **train_FD001.txt**: Training data with complete engine lifecycles.
- **test_FD001.txt**: Test data for prediction (engines at various health states).

Each row represents one cycle of an engine with:
- engine_id: Unique identifier for each engine
- cycle: Current cycle number
- op_1, op_2, op_3: Operational settings
- s_1 to s_21: Sensor measurements

### API Endpoints

1. **GET /engines**
   - Returns: JSON array of all engine IDs
   - Purpose: Populate the engine selection dropdown in the frontend

2. **GET /engine/<int:eid>**
   - Parameters: eid (engine ID)
   - Returns: JSON array of objects with cycle, health, RUL for each cycle
   - Purpose: Get health prediction data for a specific engine

## React Frontend

The React frontend provides a user interface for visualizing engine health data.

### Key Files

#### App.jsx

The main App component that renders the Dashboard.

**Functionality:**
- Simple wrapper component that renders the Dashboard component.

**Code Explanation:**

```jsx
import Dashboard from "./Dashboard";

function App() {
  return <Dashboard />;
}

export default App;
```

- Imports and renders the Dashboard component as the entire app.

#### Dashboard.jsx

The main dashboard component that handles data fetching, state management, and rendering.

**Functionality:**
- Fetches list of engines from Flask API on component mount.
- Fetches health data for selected engine and updates state.
- Renders a sidebar with engine selection and current health stats.
- Displays a line chart showing health percentage over engine cycles.
- Color-codes health indicators based on health percentage (green >70%, yellow 40-70%, red <40%).

**Code Explanation:**

```jsx
import { useEffect, useState } from "react";
import axios from "axios";
import { Line } from "react-chartjs-2";

import {
  Chart as ChartJS,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend
} from "chart.js";

ChartJS.register(
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend
);
```

- Imports React hooks, Axios for HTTP requests, Chart.js components for visualization.

```jsx
function Dashboard() {
  const [engines, setEngines] = useState([]);
  const [engine, setEngine] = useState("");
  const [data, setData] = useState([]);
```

- Defines state for engines list, selected engine, and health data.

```jsx
  useEffect(() => {
    axios.get("http://127.0.0.1:5000/engines")
      .then(res => setEngines(res.data));
  }, []);

  useEffect(() => {
    if (engine)
      axios.get(`http://127.0.0.1:5000/engine/${engine}`)
        .then(res => setData(res.data));
  }, [engine]);
```

- First useEffect fetches engines list on mount.
- Second useEffect fetches data when engine selection changes.

```jsx
  const latest = data[data.length - 1];

  let healthColor = "#22c55e";
  if (latest) {
    if (latest.health < 40) healthColor = "#ef4444";
    else if (latest.health < 70) healthColor = "#f59e0b";
  }
```

- Gets the latest data point for current health display.
- Sets color based on health percentage thresholds.

```jsx
  return (
    <div style={styles.app}>
      <header style={styles.header}>
        <h2>Jet Engine Health Monitoring Dashboard</h2>
        <h3>Predictive Maintenance System</h3>
      </header>

      <div style={styles.body}>
        <aside style={styles.sidebar}>
          <label style={styles.label}>Engine Selection</label>
          <select
            style={styles.select}
            onChange={e => setEngine(e.target.value)}
          >
            <option value="">Select Engine Year</option>
            {engines.map(e => (
              <option key={e} value={e}>{e}</option>
            ))}
          </select>

          {latest && (
            <div style={styles.stats}>
              <div style={styles.statBox}>
                <p>RUL</p>
                <h3>{latest.RUL.toFixed(0)}</h3>
              </div>

              <div style={{ ...styles.statBox, borderColor: healthColor }}>
                <p>Health</p>
                <h3 style={{ color: healthColor }}>
                  {latest.health.toFixed(2)}%
                </h3>
              </div>
            </div>
          )}
        </aside>

        <main style={styles.main}>
          <Line
            data={{
              labels: data.map(d => d.cycle),
              datasets: [{
                label: "Health %",
                data: data.map(d => d.health),
                borderColor: healthColor,
                backgroundColor: "rgba(34,197,94,0.08)",
                tension: 0.35
              }]
            }}
            options={{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {
                legend: { display: false }
              }
            }}
          />
        </main>
      </div>
    </div>
  );
}
```

- Renders the dashboard with header, sidebar, and main chart area.
- Sidebar contains engine selector and current RUL/health stats.
- Main area displays Line chart with health data over cycles.

```jsx
const styles = {
  // ... inline styles for layout and appearance
};
```

- Defines inline CSS styles for the component.

#### main.jsx

The entry point for the React application.

**Functionality:**
- Renders the App component into the DOM using React 18's createRoot API.

**Code Explanation:**

```jsx
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
```

- Imports React components and CSS.
- Creates a root and renders the App in StrictMode.

#### index.html

The HTML template for the React app.

**Functionality:**
- Basic HTML5 document with a div for React to mount into.

**Code Explanation:**

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <link rel="icon" type="image/svg+xml" href="/vite.svg" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>react_app</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
```

- Standard Vite/React HTML template with root div and script import.

#### vite.config.js

Vite configuration file.

**Functionality:**
- Configures Vite to use the React plugin.

**Code Explanation:**

```js
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
})
```

- Basic Vite config with React plugin enabled.

## Dependencies and Setup

### Flask Backend Dependencies

The Flask app requires the following Python packages (typically listed in requirements.txt):
- flask
- flask-cors
- pandas
- scikit-learn

To set up:
1. Navigate to flask_app directory
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `python app.py`

### React Frontend Dependencies

From package.json:
- **Dependencies:**
  - axios: For HTTP requests to Flask API
  - chart.js & react-chartjs-2: For data visualization
  - react & react-dom: Core React libraries

- **Dev Dependencies:**
  - vite: Build tool
  - eslint: Linting
  - @vitejs/plugin-react: Vite React plugin

To set up:
1. Navigate to react_app directory
2. Install dependencies: `npm install`
3. Run development server: `npm run dev`

## Data Flow

1. Flask app loads and trains ML model on startup using training data.
2. React app fetches list of engines from `/engines` endpoint.
3. User selects an engine from dropdown.
4. React app fetches health data for selected engine from `/engine/<id>` endpoint.
5. Data is visualized in line chart with color-coded health indicators.
6. Current RUL and health percentage are displayed in sidebar.

## Machine Learning Model

- **Algorithm:** RandomForestRegressor with 100 estimators
- **Features:** 3 operational settings + 21 sensor measurements (24 total)
- **Target:** Remaining Useful Life (RUL) in cycles
- **Preprocessing:** MinMax scaling of features
- **Training Data:** Complete engine lifecycles from NASA C-MAPSS FD001

The model predicts RUL for each cycle, and health percentage is calculated as (predicted_RUL / max_predicted_RUL) * 100 for that engine.

This system provides a complete predictive maintenance solution for jet engines, allowing operators to monitor health degradation and plan maintenance proactively.

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    cols_to_drop = ['Unnamed: 0', 'sensor_15'] 
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True) # Dropping useless columns
    
    df.ffill(inplace=True) 
    df.bfill(inplace=True)

    return df

def train_anomaly_detector(df):    
    sensor_cols = [col for col in df.columns if 'sensor' in col]
    X = df[sensor_cols]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    
    df['anomaly_score'] = model.fit_predict(X_scaled)
    
    df['is_anomaly'] = df['anomaly_score'] == -1
    
    num_anomalies = df['is_anomaly'].sum()
    print(f"Flagged {num_anomalies} anomalous data points.")
    
    return df

def visualize_early_warnings(df, sensor_name='sensor_04'):
    plt.figure(figsize=(16, 7))
    
    # The raw sensor data (blue line)
    plt.plot(df['timestamp'], df[sensor_name], color='tab:blue', alpha=0.6, label=f'Raw Telemetry ({sensor_name})')
    
    # The breakdowns (red lines)
    broken_records = df[df['machine_status'] == 'BROKEN']
    for idx, row in broken_records.iterrows():
        plt.axvline(x=row['timestamp'], color='red', linestyle='-', linewidth=2)
    
    # Early warning flags (orange dots)
    warnings_only = df[(df['is_anomaly'] == True) & (df['machine_status'] == 'NORMAL')]
    
    plt.scatter(warnings_only['timestamp'], warnings_only[sensor_name], color='darkorange', s=20, zorder=5, label='Anomaly Flag')

    # Formatting
    plt.title("AI-Driven Early Warning System", fontsize=16, fontweight='bold')
    plt.xlabel("Timeline", fontsize=12)
    plt.ylabel(f"Sensor Reading", fontsize=12)
    
    start_date = pd.to_datetime("2018-04-01")
    end_date = pd.to_datetime("2018-06-01")
    plt.xlim(start_date, end_date)
    
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    
    print("Showing interactive plot. Close the window to finish.")
    plt.show()

if __name__ == "__main__":
    DATA_PATH = "sensor.csv"    
    try:
        df = load_and_clean_data(DATA_PATH) 
        df_analyzed = train_anomaly_detector(df)
        visualize_early_warnings(df_analyzed, sensor_name='sensor_21')
        
    except FileNotFoundError:
        print(f"\n[ERROR] File '{DATA_PATH}' not found. Please download it from Kaggle.")
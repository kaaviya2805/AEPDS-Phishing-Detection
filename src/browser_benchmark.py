import requests
import psutil
import time
import pandas as pd

API_URL = "http://127.0.0.1:5000/predict"

TEST_URLS = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://www.github.com",
    "https://www.microsoft.com",
    "https://www.openai.com"
]

REPEAT = 5

print("Searching for Chrome processes...")

chrome_processes = []

for p in psutil.process_iter(['pid', 'name']):
    try:
        if p.info['name'] and "chrome" in p.info['name'].lower():
            proc = psutil.Process(p.info['pid'])
            proc.cpu_percent(interval=None)   # initialize CPU counter
            chrome_processes.append(proc)
    except:
        pass

if len(chrome_processes) == 0:
    print("Chrome is not running!")
    exit()

print(f"Found {len(chrome_processes)} Chrome processes.\n")

results = []

for url in TEST_URLS:

    print(f"Testing: {url}")

    for run in range(REPEAT):

        start = time.perf_counter()

        response = requests.post(
            API_URL,
            json={"url": url}
        )

        end = time.perf_counter()

        latency = end - start

        total_cpu = 0
        total_memory = 0

        for proc in chrome_processes:
            try:
                total_cpu += proc.cpu_percent(interval=0.1)
                total_memory += proc.memory_info().rss
            except:
                pass

        total_memory = total_memory / (1024 * 1024)

        prediction = ""

        if response.status_code == 200:
            prediction = response.json().get("prediction", "")

        results.append({
            "Website": url,
            "Prediction": prediction,
            "Latency(s)": latency,
            "CPU(%)": total_cpu,
            "Memory(MB)": total_memory
        })

        print(
            f"Run {run+1}: "
            f"{latency:.2f}s | "
            f"CPU {total_cpu:.2f}% | "
            f"Memory {total_memory:.2f} MB"
        )

df = pd.DataFrame(results)

print("\n==============================")
print(df)
print("==============================")

print("\nFINAL RESULTS")
print("---------------------------")
print(f"Average Response Latency : {df['Latency(s)'].mean():.3f} sec")

throughput = len(df) / df["Latency(s)"].sum()

print(f"API Throughput           : {throughput:.2f} requests/sec")

print(f"Average CPU Usage        : {df['CPU(%)'].mean():.2f}%")

print(f"Average Memory Usage     : {df['Memory(MB)'].mean():.2f} MB")

df.to_csv("browser_benchmark_results.csv", index=False)

print("\nResults saved to browser_benchmark_results.csv")
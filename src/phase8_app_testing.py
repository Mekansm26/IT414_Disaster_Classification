"""
PHASE 8 - FORMAL APPLICATION TESTING
IT414 Final Project: Disaster Tweet Classification Using NLP and Machine Learning

Runs every test automatically and records the ACTUAL results.
Nothing is retrained or modified.

Test groups
  API  - real HTTP requests to the running Flask server (requests library)
  ML   - machine-learning integration checks (Flask test client, in-process)
  FUN  - functional tests of the web page in a real browser (headless Microsoft Edge)
  UI   - layout, error messages, loading state, result styles (headless Edge)
  PERF - startup time, response times, consecutive and concurrent requests

How the browser tests work: Microsoft Edge (installed with Windows 11) is started in
headless mode and controlled through its DevTools protocol using the 'websocket-client'
package (already included with Anaconda). No extra installation is needed.

Outputs (results/phase8/):
  test_cases.csv, api_test_results.csv, performance_results.csv, test_results.md,
  testing_summary.png, screenshots/*.png, server_log.txt

Run from the project root folder (close other Edge test windows first):
    python src/phase8_app_testing.py
"""

import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import websocket

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

OUT_DIR = ROOT / "results" / "phase8"
SHOT_DIR = OUT_DIR / "screenshots"
SHOT_DIR.mkdir(parents=True, exist_ok=True)

PORT = 5055                       # test port (the normal app uses 5000)
BASE = f"http://127.0.0.1:{PORT}"
CDP_PORT = 9333
EDGE_PATHS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

DISASTER_TWEET = "Train derailed near the station this morning, several passengers injured and taken to hospital"
SAFE_TWEET = "Going to the beach this weekend with friends, can't wait!"

results = []       # every test case
api_rows = []      # API details


def heading(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def record(test_id, category, description, expected, actual, passed):
    results.append({"Test ID": test_id, "Category": category, "Description": description,
                    "Expected Result": expected, "Actual Result": str(actual),
                    "Status": "PASS" if passed else "FAIL"})
    print(f"[{'PASS' if passed else 'FAIL'}] {test_id} {description}  ->  {actual}")


# ===========================================================================
# Start the Flask server and measure startup time
# ===========================================================================
heading("STARTING FLASK SERVER (python app/app.py)")
try:
    requests.get(f"{BASE}/api/health", timeout=1)
    sys.exit(f"Port {PORT} is already in use - stop the other server first.")
except requests.RequestException:
    pass

log_file = open(OUT_DIR / "server_log.txt", "w", encoding="utf-8")
env = {**os.environ, "PORT": str(PORT), "PYTHONIOENCODING": "utf-8"}
t_start = time.perf_counter()
server = subprocess.Popen([sys.executable, str(ROOT / "app" / "app.py")], cwd=ROOT, env=env,
                          stdout=log_file, stderr=subprocess.STDOUT)
startup_time = None
while time.perf_counter() - t_start < 60:
    try:
        if requests.get(f"{BASE}/api/health", timeout=1).status_code == 200:
            startup_time = time.perf_counter() - t_start
            break
    except requests.RequestException:
        time.sleep(0.05)
if startup_time is None:
    server.kill()
    sys.exit("Server did not start within 60 seconds - see results/phase8/server_log.txt")
print(f"Server ready after {startup_time:.2f} s (process start -> first successful /api/health)")

edge = None
edge_profile = None
try:
    # =======================================================================
    # 1. API TESTS (real HTTP)
    # =======================================================================
    heading("1. API TESTS (real HTTP requests)")

    def api_test(test_id, description, method, path, expected_status, body=None, raw=None,
                 content_type=None, check=None, expected_text=""):
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        kwargs = {"timeout": 10, "headers": headers}
        if body is not None:
            kwargs["json"] = body
        if raw is not None:
            kwargs["data"] = raw
        t0 = time.perf_counter()
        r = requests.request(method, BASE + path, **kwargs)
        ms = (time.perf_counter() - t0) * 1000
        is_json = r.headers.get("Content-Type", "").startswith("application/json")
        data = r.json() if is_json else None
        ok = r.status_code == expected_status and (check(r, data) if check else True)
        summary = (json.dumps(data, ensure_ascii=False)[:160] if data is not None
                   else f"{r.headers.get('Content-Type')} ({len(r.content)} bytes)")
        api_rows.append({"Test ID": test_id, "Description": description, "Method": method,
                         "Endpoint": path,
                         "Request body": (json.dumps(body, ensure_ascii=False)[:80] if body is not None
                                          else (raw[:80] if isinstance(raw, str) else
                                                (f"<{len(raw)} bytes>" if raw else ""))),
                         "Expected status": expected_status, "Actual status": r.status_code,
                         "Response (first 160 chars)": summary, "Time (ms)": round(ms, 1),
                         "Status": "PASS" if ok else "FAIL"})
        record(test_id, "API", description,
               f"HTTP {expected_status}" + (f"; {expected_text}" if expected_text else ""),
               f"HTTP {r.status_code}; {summary[:110]}", ok)
        return data

    def err_is(data, fragment):
        return isinstance(data, dict) and data.get("success") is False and fragment in data.get("error", "")

    api_test("API-01", "GET / returns the web page", "GET", "/", 200,
             check=lambda r, d: "text/html" in r.headers["Content-Type"] and "Disaster Tweet Classifier" in r.text,
             expected_text="HTML page with title")
    api_test("API-02", "GET /api/health reports the loaded model", "GET", "/api/health", 200,
             check=lambda r, d: d["status"] == "ok" and "LinearSVC" in d["model"] and d["features"] == 13221,
             expected_text="status ok, LinearSVC, 13,221 features")
    api_test("API-03", "POST /api/predict with a disaster tweet", "POST", "/api/predict", 200,
             body={"text": DISASTER_TWEET},
             check=lambda r, d: d["success"] and d["label"] == 1 and d["label_name"] == "Disaster",
             expected_text="label 1 'Disaster'")
    api_test("API-04", "POST /api/predict with a non-disaster tweet", "POST", "/api/predict", 200,
             body={"text": SAFE_TWEET},
             check=lambda r, d: d["success"] and d["label"] == 0 and d["label_name"] == "Not Disaster",
             expected_text="label 0 'Not Disaster'")
    api_test("API-05", "Empty text", "POST", "/api/predict", 400, body={"text": ""},
             check=lambda r, d: err_is(d, "Please enter a tweet"), expected_text="error message")
    api_test("API-06", "Whitespace-only text", "POST", "/api/predict", 400, body={"text": "   \n\t "},
             check=lambda r, d: err_is(d, "Please enter a tweet"), expected_text="error message")
    api_test("API-07", "Missing 'text' field", "POST", "/api/predict", 400, body={"tweet": "flood"},
             check=lambda r, d: err_is(d, "Send JSON like"), expected_text="error explaining format")
    api_test("API-08", "Malformed JSON body", "POST", "/api/predict", 400,
             raw='{"text": "flood warning', content_type="application/json",
             check=lambda r, d: err_is(d, "Send JSON like"), expected_text="JSON error, no crash")
    api_test("API-09", "Body is not JSON (text/plain)", "POST", "/api/predict", 400,
             raw="flood warning", content_type="text/plain",
             check=lambda r, d: err_is(d, "Send JSON like"), expected_text="JSON error")
    api_test("API-10", "JSON array instead of object", "POST", "/api/predict", 400, body=["flood"],
             check=lambda r, d: err_is(d, "Send JSON like"), expected_text="JSON error")
    api_test("API-11", "Non-string input (number)", "POST", "/api/predict", 400, body={"text": 12345},
             check=lambda r, d: err_is(d, "must be text"), expected_text="'must be text'")
    api_test("API-12", "Non-string input (list)", "POST", "/api/predict", 400, body={"text": ["flood"]},
             check=lambda r, d: err_is(d, "must be text"), expected_text="'must be text'")
    api_test("API-13", "Non-string input (null)", "POST", "/api/predict", 400, body={"text": None},
             check=lambda r, d: err_is(d, "Please enter a tweet"), expected_text="error message")
    api_test("API-14", "Input of 1,001 characters", "POST", "/api/predict", 400,
             body={"text": ("flood " * 200)[:1001]},
             check=lambda r, d: err_is(d, "too long"), expected_text="'too long'")
    api_test("API-15", "Input of exactly 1,000 characters (boundary, allowed)", "POST", "/api/predict", 200,
             body={"text": ("flood " * 200)[:1000]},
             check=lambda r, d: d["success"] is True, expected_text="accepted")
    api_test("API-16", "Only a link and emojis (nothing left after cleaning)", "POST", "/api/predict", 400,
             body={"text": "https://t.co/abc123 \U0001F602\U0001F525"},
             check=lambda r, d: err_is(d, "no meaningful words"), expected_text="'no meaningful words'")
    api_test("API-17", "Request body larger than 16 KB", "POST", "/api/predict", 413,
             raw="x" * 20000, content_type="application/json",
             check=lambda r, d: err_is(d, "too large"), expected_text="'too large'")
    for i, m in enumerate(["GET", "PUT", "DELETE", "PATCH"], start=18):
        api_test(f"API-{i}", f"Invalid method {m} /api/predict", m, "/api/predict", 405,
                 check=lambda r, d: err_is(d, "Method not allowed"), expected_text="JSON 405 error")
    api_test("API-22", "Invalid method POST /api/health", "POST", "/api/health", 405,
             check=lambda r, d: err_is(d, "Method not allowed"), expected_text="JSON 405 error")
    api_test("API-23", "Unknown API endpoint", "GET", "/api/unknown", 404,
             check=lambda r, d: err_is(d, "not found"), expected_text="JSON 404 error")
    api_test("API-24", "Unknown page", "GET", "/does-not-exist", 404, expected_text="404 page")

    heading("1b. DIFFERENT TWEET FORMATS (all must be accepted and classified)")
    formats = [
        ("FMT-01", "ALL CAPS", "HUGE EXPLOSION AT THE CHEMICAL PLANT, PEOPLE INJURED"),
        ("FMT-02", "Hashtags and mentions", "@CityNews #Flood #Emergency roads closed after flooding"),
        ("FMT-03", "URL inside text", "Earthquake hits the region https://t.co/abc123 more soon"),
        ("FMT-04", "Emojis with text", "\U0001F525\U0001F525 Wildfire spreading near our town \U0001F630"),
        ("FMT-05", "Curly apostrophes / contractions", "It\u2019s not safe, the bridge collapsed and we can\u2019t cross"),
        ("FMT-06", "Multi-line text", "Storm update:\nPower lines down\nStay indoors"),
        ("FMT-07", "HTML entity", "Fire &amp; smoke reported downtown"),
        ("FMT-08", "Very short (one word)", "earthquake"),
        ("FMT-09", "Repeated punctuation", "Help!!!!! Flooding everywhere??!!"),
        ("FMT-10", "Non-English (Filipino)", "Malakas na lindol sa Batangas, maraming bahay ang nasira"),
    ]
    for fid, name, text in formats:
        r = requests.post(f"{BASE}/api/predict", json={"text": text}, timeout=10)
        d = r.json()
        ok = r.status_code == 200 and d.get("success") and d["label_name"] in ("Disaster", "Not Disaster")
        actual = (f"HTTP {r.status_code}; {d.get('label_name')} ({d.get('decision_score')}); "
                  f"cleaned '{d.get('clean_text')}'") if r.status_code == 200 else f"HTTP {r.status_code}; {d}"
        api_rows.append({"Test ID": fid, "Description": f"Format: {name}", "Method": "POST",
                         "Endpoint": "/api/predict", "Request body": json.dumps({"text": text}, ensure_ascii=False)[:80],
                         "Expected status": 200, "Actual status": r.status_code,
                         "Response (first 160 chars)": json.dumps(d, ensure_ascii=False)[:160],
                         "Time (ms)": None, "Status": "PASS" if ok else "FAIL"})
        record(fid, "API", f"Tweet format: {name}", "HTTP 200 and a valid label", actual, ok)

    # =======================================================================
    # 2. MACHINE LEARNING INTEGRATION TESTS
    # =======================================================================
    heading("2. MACHINE LEARNING INTEGRATION TESTS")
    import logging
    import app as app_module          # the actual Flask application module
    import predictor as predictor_module
    import preprocessing
    logging.getLogger("disaster-app").setLevel(logging.WARNING)   # keep test output readable

    flask_app = app_module.app
    client = flask_app.test_client()
    p = app_module.predictor
    saved_model = joblib.load(ROOT / "models" / "best_model.pkl")
    saved_vec = joblib.load(ROOT / "models" / "tfidf_vectorizer.pkl")

    record("ML-01", "ML", "App uses the saved LinearSVC model (best_model.pkl)",
           "LinearSVC with identical coefficients and intercept",
           f"{type(p.model).__name__}, coef equal = {np.array_equal(p.model.coef_, saved_model.coef_)}, "
           f"intercept equal = {np.array_equal(p.model.intercept_, saved_model.intercept_)}",
           type(p.model).__name__ == "LinearSVC" and np.array_equal(p.model.coef_, saved_model.coef_)
           and np.array_equal(p.model.intercept_, saved_model.intercept_))
    record("ML-02", "ML", "App uses the saved TF-IDF vectorizer (tfidf_vectorizer.pkl)",
           "Same vocabulary (13,221 terms), same IDF weights, ngram (1, 2)",
           f"vocab {len(p.vectorizer.vocabulary_):,}, same vocab = {p.vectorizer.vocabulary_ == saved_vec.vocabulary_}, "
           f"same idf = {np.array_equal(p.vectorizer.idf_, saved_vec.idf_)}, ngram {p.vectorizer.ngram_range}",
           p.vectorizer.vocabulary_ == saved_vec.vocabulary_ and np.array_equal(p.vectorizer.idf_, saved_vec.idf_)
           and p.vectorizer.ngram_range == (1, 2))
    same_fn = predictor_module.clean_text is preprocessing.clean_text
    record("ML-03", "ML", "App uses the same preprocessing function as training",
           "predictor.clean_text IS src/preprocessing.clean_text",
           f"same function object = {same_fn}; module file = {Path(preprocessing.__file__).relative_to(ROOT)}",
           same_fn and Path(preprocessing.__file__).resolve() == (ROOT / "src" / "preprocessing.py").resolve())

    # Every test tweet through the real API endpoint vs the Phase 5 predictions
    feat = joblib.load(ROOT / "models" / "tfidf_features.joblib")
    processed = pd.read_csv(ROOT / "dataset" / "processed_tweets.csv", encoding="utf-8-sig",
                            keep_default_na=False).set_index("id")
    test_text = processed.loc[feat["id_test"], "text"].tolist()
    p5 = pd.read_csv(ROOT / "results" / "phase5" / "test_predictions_linear_svc.csv", encoding="utf-8-sig")
    api_labels, api_scores = [], []
    for t in test_text:
        d = client.post("/api/predict", json={"text": t}).get_json()
        api_labels.append(d["label"])
        api_scores.append(d["decision_score"])
    api_labels, api_scores = np.array(api_labels), np.array(api_scores)
    n_same = int((api_labels == p5["predicted"].to_numpy()).sum())
    record("ML-04", "ML", "API predictions for all 2,156 test tweets match the evaluated model (Phase 5)",
           "2,156 / 2,156 identical labels", f"{n_same:,} / {len(test_text):,} identical labels; "
           f"API accuracy {(api_labels == feat['y_test']).mean():.4f}", n_same == len(test_text))
    record("ML-05", "ML", "Predictions are generated dynamically (scores differ between tweets)",
           "Many different decision scores", f"{len(np.unique(api_scores)):,} distinct scores out of {len(api_scores):,}",
           len(np.unique(api_scores)) > 1000)

    # Swap the model for a wrapper that flips the score: if the API output flips, the API
    # really depends on the model object (and not on any hidden rule).
    class FlippedModel:
        def __init__(self, m):
            self.m = m
            self.n_features_in_ = m.n_features_in_

        def decision_function(self, X):
            return -self.m.decision_function(X)

        def predict(self, X):
            return (self.decision_function(X) > 0).astype(int)

    original = p.model
    before = [client.post("/api/predict", json={"text": t}).get_json()["label"] for t in (DISASTER_TWEET, SAFE_TWEET)]
    p.model = FlippedModel(original)
    after = [client.post("/api/predict", json={"text": t}).get_json()["label"] for t in (DISASTER_TWEET, SAFE_TWEET)]
    p.model = original
    restored = [client.post("/api/predict", json={"text": t}).get_json()["label"] for t in (DISASTER_TWEET, SAFE_TWEET)]
    record("ML-06", "ML", "Output changes when the model object is replaced (no hidden rules)",
           "labels flip with a flipped model, then return to normal",
           f"normal {before} -> flipped model {after} -> restored {restored}",
           before == [1, 0] and after == [0, 1] and restored == before)

    # Look for disaster VOCABULARY that would indicate keyword rules (whole words only).
    # Label names / field names such as "Disaster" or "is_disaster" are expected and not rules.
    import re
    hard_words = ["earthquake", "flood", "fire", "wildfire", "derail", "explosion", "hurricane",
                  "typhoon", "tsunami", "bomb", "crash", "evacuate", "storm", "volcano", "kill"]
    pattern = re.compile(r"\b(" + "|".join(hard_words) + r")\b", re.IGNORECASE)
    found = {}
    for f in [ROOT / "app" / "app.py", ROOT / "app" / "static" / "script.js", ROOT / "src" / "predictor.py"]:
        hits = sorted(set(m.lower() for m in pattern.findall(f.read_text(encoding="utf-8"))))
        if hits:
            found[f.name] = hits
    record("ML-07", "ML", "No hardcoded disaster keywords in app.py, script.js, predictor.py",
           f"none of {len(hard_words)} disaster words appear in the code",
           found if found else "none found", not found)

    labels_ok = True
    for t in test_text[:300]:
        d = client.post("/api/predict", json={"text": t}).get_json()
        sign_ok = (d["label"] == 1) == (d["decision_score"] > 0) or abs(d["decision_score"]) < 1e-4
        labels_ok &= (d["label_name"] == p.labels[d["label"]] and d["is_disaster"] == (d["label"] == 1)
                      and sign_ok)
    record("ML-08", "ML", "Correct labels: 1 = 'Disaster', 0 = 'Not Disaster', label = sign of score (300 tweets)",
           "all consistent", "all consistent" if labels_ok else "inconsistency found", labels_ok)

    # =======================================================================
    # 3. BROWSER TESTS (headless Microsoft Edge via DevTools protocol)
    # =======================================================================
    heading("3. FUNCTIONAL AND UI TESTS (headless Microsoft Edge)")
    edge_path = next((x for x in EDGE_PATHS if Path(x).exists()), None)
    if edge_path is None:
        raise RuntimeError("Microsoft Edge not found - browser tests cannot run.")
    edge_profile = tempfile.mkdtemp(prefix="it414_edge_")
    edge = subprocess.Popen([edge_path, "--headless=new", f"--remote-debugging-port={CDP_PORT}",
                             "--remote-allow-origins=*", f"--user-data-dir={edge_profile}",
                             "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                             "--window-size=1280,900", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = None
    for _ in range(100):
        try:
            targets = requests.get(f"http://127.0.0.1:{CDP_PORT}/json", timeout=1).json()
            pages = [t for t in targets if t.get("type") == "page"]
            if pages:
                ws_url = pages[0]["webSocketDebuggerUrl"]
                break
        except requests.RequestException:
            pass
        time.sleep(0.1)
    if ws_url is None:
        raise RuntimeError("Could not connect to headless Edge.")

    class Browser:
        def __init__(self, url):
            self.ws = websocket.create_connection(url, timeout=30)
            self.n = 0

        def send(self, method, **params):
            self.n += 1
            self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
            while True:
                msg = json.loads(self.ws.recv())
                if msg.get("id") == self.n:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']}")
                    return msg.get("result", {})

        def js(self, expression):
            r = self.send("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
            if "exceptionDetails" in r:
                raise RuntimeError(f"JS error: {r['exceptionDetails']}")
            return r["result"].get("value")

        def wait_for(self, expression, timeout=10):
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < timeout:
                if self.js(expression):
                    return True
                time.sleep(0.05)
            return False

        def viewport(self, width, height, mobile=False):
            self.send("Emulation.setDeviceMetricsOverride", width=width, height=height,
                      deviceScaleFactor=1, mobile=mobile)

        def open(self, url):
            self.send("Page.navigate", url=url)
            time.sleep(0.2)
            return self.wait_for("document.readyState === 'complete' && !!document.getElementById('tweet')")

        def screenshot(self, path, full_page=True):
            params = {"format": "png"}
            if full_page:
                m = self.send("Page.getLayoutMetrics")["cssContentSize"]
                params.update(captureBeyondViewport=True,
                              clip={"x": 0, "y": 0, "width": m["width"], "height": m["height"], "scale": 1})
            data = self.send("Page.captureScreenshot", **params)["data"]
            Path(path).write_bytes(base64.b64decode(data))

        def type_tweet(self, text):
            self.js(f"""(() => {{ const t = document.getElementById('tweet'); t.focus();
                        t.value = {json.dumps(text)}; t.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")

        def click(self, selector):
            self.js(f"document.querySelector({json.dumps(selector)}).click()")

    b = Browser(ws_url)
    b.send("Page.enable")
    b.send("Runtime.enable")
    b.viewport(1280, 900)
    RESULT_SHOWN = "!document.getElementById('result').hidden && !document.getElementById('classify-btn').disabled"
    ANIMATION_WAIT = 0.6   # the result fades in (0.25 s) and the marker slides (0.35 s); wait before measuring
    MARKER_POS = """(() => { const m = document.getElementById('meter-marker').getBoundingClientRect();
                             const bar = document.querySelector('.meter').getBoundingClientRect();
                             return (m.left + m.width / 2 - bar.left) / bar.width; })()"""

    # ---- Functional tests ----
    t0 = time.perf_counter()
    loaded = b.open(BASE + "/")
    page_ms = (time.perf_counter() - t0) * 1000
    title = b.js("document.title")
    elements = b.js("['tweet','classify-btn','clear-btn','char-count','result'].every(id => !!document.getElementById(id))")
    record("FUN-01", "Functional", "Homepage loads with all main elements",
           "title 'Disaster Tweet Classifier'; text area, buttons, counter present",
           f"loaded={loaded}, title='{title}', elements present={elements}, load {page_ms:.0f} ms",
           loaded and title == "Disaster Tweet Classifier" and elements)

    b.type_tweet("hello")
    c1 = b.js("document.getElementById('char-count').textContent")
    b.type_tweet("x" * 300)
    c2 = b.js("document.getElementById('char-count').textContent")
    over = b.js("document.getElementById('char-count').classList.contains('over')")
    record("FUN-02", "Functional", "Character counter updates while typing and warns above 280",
           "'5 / 280 ...' then '300 / 280 ...' highlighted", f"'{c1}' | '{c2}' | warning style={over}",
           c1.startswith("5 / 280") and c2.startswith("300 / 280") and over)

    b.click(".chip[data-example]")
    chip_text = b.js("document.getElementById('tweet').value")
    record("FUN-03", "Functional", "Example button fills the text area",
           "text area contains the example tweet", f"'{chip_text[:60]}...'", chip_text.startswith("BREAKING: 6.8"))

    api_dis = requests.post(f"{BASE}/api/predict", json={"text": DISASTER_TWEET}).json()
    b.type_tweet(DISASTER_TWEET)
    b.click("#classify-btn")
    shown = b.wait_for(RESULT_SHOWN)
    ui = b.js("""({label: document.getElementById('result-label').textContent,
                  score: document.getElementById('score-value').textContent,
                  cls: document.getElementById('result').className,
                  clean: document.getElementById('detail-clean').textContent,
                  terms: document.getElementById('detail-term-count').textContent,
                  sentence: document.getElementById('result-sentence').textContent})""")
    record("FUN-04", "Functional", "Submitting a disaster tweet shows 'Disaster'",
           f"label 'Disaster', score {api_dis['decision_score']:+.4f} (same as API)",
           f"shown={shown}, label='{ui['label']}', score={ui['score']}",
           shown and ui["label"] == "Disaster" and float(ui["score"]) == api_dis["decision_score"])
    record("FUN-05", "Functional", "Result display shows sentence, score, cleaned text and recognised terms",
           "all fields filled and equal to the API response",
           f"'{ui['sentence'][:45]}...', clean='{ui['clean'][:40]}...', terms={ui['terms']}",
           ui["clean"] == api_dis["clean_text"] and int(ui["terms"]) == len(api_dis["known_terms"])
           and "real disaster" in ui["sentence"])
    time.sleep(ANIMATION_WAIT)
    marker_checks = [(api_dis["decision_score"], b.js(MARKER_POS))]
    b.screenshot(SHOT_DIR / "desktop_disaster_result.png")

    api_safe = requests.post(f"{BASE}/api/predict", json={"text": SAFE_TWEET}).json()
    b.type_tweet(SAFE_TWEET)
    b.js("document.getElementById('tweet').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', ctrlKey: true, bubbles: true}))")
    b.wait_for(RESULT_SHOWN + " && document.getElementById('result-label').textContent === 'Not Disaster'")
    ui2 = b.js("""({label: document.getElementById('result-label').textContent,
                   score: document.getElementById('score-value').textContent,
                   cls: document.getElementById('result').className})""")
    record("FUN-06", "Functional", "Submitting a non-disaster tweet (with Ctrl+Enter) shows 'Not Disaster'",
           f"label 'Not Disaster', score {api_safe['decision_score']:+.4f}",
           f"label='{ui2['label']}', score={ui2['score']}",
           ui2["label"] == "Not Disaster" and float(ui2["score"]) == api_safe["decision_score"])
    b.js("document.querySelector('.details').open = true")
    time.sleep(ANIMATION_WAIT)
    marker_checks.append((api_safe["decision_score"], b.js(MARKER_POS)))
    b.screenshot(SHOT_DIR / "desktop_not_disaster_result.png")
    expected_pos = [(max(-2, min(2, s)) + 2) / 4 for s, _ in marker_checks]
    record("FUN-10", "Functional", "Score meter marker is drawn at the position of the decision score",
           ", ".join(f"score {s:+.4f} -> {e:.0%} along the bar" for (s, _), e in zip(marker_checks, expected_pos)),
           ", ".join(f"{pos:.1%}" for _, pos in marker_checks),
           all(abs(pos - e) < 0.02 for (_, pos), e in zip(marker_checks, expected_pos)))

    b.click("#clear-btn")
    cleared = b.js("""({value: document.getElementById('tweet').value,
                       hidden: document.getElementById('result').hidden,
                       count: document.getElementById('char-count').textContent,
                       errHidden: document.getElementById('form-error').hidden})""")
    record("FUN-07", "Functional", "Clear button empties the text area and hides the result",
           "empty text, result hidden, counter '0 / 280'", cleared,
           cleared["value"] == "" and cleared["hidden"] and cleared["count"].startswith("0 / 280"))

    steps = b.js("[...document.querySelectorAll('.pipeline li strong')].map(e => e.textContent)")
    expected_steps = ["User interface", "API request", "Preprocessing", "ML model", "Output"]
    record("FUN-08", "Functional", "'How it works' panel shows the 5 system stages",
           " -> ".join(expected_steps), " -> ".join(steps), steps == expected_steps)

    metrics_shown = b.js("[...document.querySelectorAll('.stat-value')].map(e => e.textContent)")
    info = json.loads((ROOT / "models" / "best_model_info.json").read_text(encoding="utf-8"))
    expected_metrics = [f"{info['test_metrics'][k] * 100:.1f}%" for k in ["F1-score", "Recall", "Precision", "Accuracy"]]
    record("FUN-09", "Functional", "Performance panel shows the real Phase 4 test metrics",
           ", ".join(expected_metrics), ", ".join(metrics_shown), metrics_shown == expected_metrics)

    # ---- UI tests ----
    b.open(BASE + "/")
    desk = b.js("""({overflow: document.documentElement.scrollWidth > window.innerWidth,
                    cols: getComputedStyle(document.querySelector('.pipeline')).gridTemplateColumns.split(' ').length,
                    statCols: getComputedStyle(document.querySelector('.stats')).gridTemplateColumns.split(' ').length,
                    width: window.innerWidth})""")
    b.screenshot(SHOT_DIR / "desktop_home.png")
    record("UI-01", "UI", "Desktop layout (1280 px wide)",
           "no horizontal scroll; 5-column 'How it works'; 4 metric tiles in a row",
           f"width {desk['width']}px, horizontal overflow={desk['overflow']}, pipeline columns={desk['cols']}, "
           f"metric columns={desk['statCols']}",
           not desk["overflow"] and desk["cols"] == 5 and desk["statCols"] == 4)

    b.click("#classify-btn")
    err = b.js("""({hidden: document.getElementById('form-error').hidden,
                   text: document.getElementById('form-error').textContent,
                   red: document.getElementById('tweet').classList.contains('invalid'),
                   result: document.getElementById('result').hidden})""")
    record("UI-02", "UI", "Error message for empty input (client-side validation)",
           "red message 'Please enter a tweet before classifying.' and highlighted box",
           f"visible={not err['hidden']}, text='{err['text']}', highlighted={err['red']}",
           not err["hidden"] and "Please enter a tweet" in err["text"] and err["red"] and err["result"])
    b.screenshot(SHOT_DIR / "desktop_error_empty.png", full_page=False)

    b.type_tweet("https://t.co/abc123 \U0001F602\U0001F602\U0001F525")
    b.click("#classify-btn")
    b.wait_for("!document.getElementById('form-error').hidden && !document.getElementById('classify-btn').disabled")
    err2 = b.js("document.getElementById('form-error').textContent")
    record("UI-03", "UI", "Server-side error message is shown on the page (link + emojis only)",
           "message from the API: '...no meaningful words after cleaning...'", f"'{err2}'",
           "no meaningful words" in err2)
    b.screenshot(SHOT_DIR / "desktop_error_server.png", full_page=False)

    # Network failure: make fetch fail once
    b.js("window.__fetch = window.fetch; window.fetch = () => Promise.reject(new TypeError('Failed to fetch'));")
    b.type_tweet(DISASTER_TWEET)
    b.click("#classify-btn")
    b.wait_for("!document.getElementById('form-error').hidden && !document.getElementById('classify-btn').disabled")
    err3 = b.js("document.getElementById('form-error').textContent")
    b.js("window.fetch = window.__fetch;")
    record("UI-04", "UI", "Error message when the server cannot be reached",
           "'Could not reach the server...'", f"'{err3}'", "Could not reach the server" in err3)

    # Loading state: delay the real request by 800 ms and inspect the button during the wait
    b.js("""window.__fetch = window.fetch;
            window.fetch = (...a) => new Promise(r => setTimeout(r, 800)).then(() => window.__fetch(...a));""")
    b.type_tweet(DISASTER_TWEET)
    b.click("#classify-btn")
    time.sleep(0.15)
    during = b.js("""({disabled: document.getElementById('classify-btn').disabled,
                      text: document.querySelector('#classify-btn .btn-label').textContent,
                      spinner: getComputedStyle(document.querySelector('#classify-btn .spinner')).display})""")
    b.screenshot(SHOT_DIR / "desktop_loading_state.png", full_page=False)
    b.wait_for(RESULT_SHOWN)
    after_load = b.js("""({disabled: document.getElementById('classify-btn').disabled,
                          text: document.querySelector('#classify-btn .btn-label').textContent})""")
    b.js("window.fetch = window.__fetch;")
    record("UI-05", "UI", "Loading state while waiting for the API",
           "button disabled, 'Classifying...', spinner visible; restored afterwards",
           f"during: {during}; after: {after_load}",
           during["disabled"] and during["text"] == "Classifying..." and during["spinner"] != "none"
           and not after_load["disabled"] and after_load["text"] == "Classify Tweet")

    dis_style = b.js("""({border: getComputedStyle(document.getElementById('result')).borderColor,
                         label: document.getElementById('result-label').textContent,
                         icon: document.getElementById('result-icon').textContent})""")
    b.type_tweet(SAFE_TWEET)
    b.click("#classify-btn")
    b.wait_for(RESULT_SHOWN + " && document.getElementById('result-label').textContent === 'Not Disaster'")
    safe_style = b.js("""({border: getComputedStyle(document.getElementById('result')).borderColor,
                          label: document.getElementById('result-label').textContent,
                          icon: document.getElementById('result-icon').textContent})""")
    record("UI-06", "UI", "Both result types are visually distinct",
           "Disaster = red border + '!'; Not Disaster = green border + check mark",
           f"Disaster: {dis_style}; Not Disaster: {safe_style}",
           dis_style["border"] == "rgb(217, 58, 50)" and dis_style["icon"] == "!"
           and safe_style["border"] == "rgb(31, 138, 84)" and safe_style["icon"] == "\u2713")

    b.viewport(375, 812, mobile=True)
    b.open(BASE + "/")
    mob = b.js("""({overflow: document.documentElement.scrollWidth > window.innerWidth,
                   cols: getComputedStyle(document.querySelector('.pipeline')).gridTemplateColumns.split(' ').length,
                   statCols: getComputedStyle(document.querySelector('.stats')).gridTemplateColumns.split(' ').length,
                   width: window.innerWidth,
                   btnVisible: document.getElementById('classify-btn').getBoundingClientRect().right <= window.innerWidth})""")
    b.screenshot(SHOT_DIR / "mobile_home.png")
    record("UI-07", "UI", "Mobile layout (375 px wide)",
           "no horizontal scroll; 'How it works' stacked (1 column); metrics 2 per row",
           f"width {mob['width']}px, horizontal overflow={mob['overflow']}, pipeline columns={mob['cols']}, "
           f"metric columns={mob['statCols']}, button inside screen={mob['btnVisible']}",
           not mob["overflow"] and mob["cols"] == 1 and mob["statCols"] == 2 and mob["btnVisible"])
    b.type_tweet(DISASTER_TWEET)
    b.click("#classify-btn")
    ok_m = b.wait_for(RESULT_SHOWN)
    mob_label = b.js("document.getElementById('result-label').textContent")
    mob_over = b.js("document.documentElement.scrollWidth > window.innerWidth")
    time.sleep(ANIMATION_WAIT)
    b.screenshot(SHOT_DIR / "mobile_result.png")
    record("UI-08", "UI", "Prediction works and fits the screen on mobile",
           "'Disaster' shown, no horizontal scroll", f"label='{mob_label}', horizontal overflow={mob_over}",
           ok_m and mob_label == "Disaster" and not mob_over)
    b.ws.close()

    # =======================================================================
    # 4. PERFORMANCE TESTS
    # =======================================================================
    heading("4. PERFORMANCE TESTS (real HTTP to the running server)")
    record("PERF-01", "Performance", "Application startup time (process start -> /api/health OK)",
           "< 30 s", f"{startup_time:.2f} s", startup_time < 30)

    perf_texts = test_text[:200]
    session = requests.Session()
    for t in perf_texts[:5]:                                   # warm-up (not measured)
        session.post(f"{BASE}/api/predict", json={"text": t}, timeout=10)
    times, errors = [], 0
    for t in perf_texts:
        t0 = time.perf_counter()
        r = session.post(f"{BASE}/api/predict", json={"text": t}, timeout=10)
        times.append((time.perf_counter() - t0) * 1000)
        if r.status_code != 200 or not r.json().get("success"):
            errors += 1
    seq = {"requests": len(times), "mean_ms": statistics.mean(times), "median_ms": statistics.median(times),
           "p95_ms": float(np.percentile(times, 95)), "min_ms": min(times), "max_ms": max(times),
           "errors": errors, "throughput_per_s": len(times) / (sum(times) / 1000)}
    record("PERF-02", "Performance", f"{len(times)} consecutive prediction requests - average response time",
           "average < 200 ms", f"mean {seq['mean_ms']:.1f} ms, median {seq['median_ms']:.1f} ms, "
           f"95th percentile {seq['p95_ms']:.1f} ms, max {seq['max_ms']:.1f} ms", seq["mean_ms"] < 200)
    record("PERF-03", "Performance", f"{len(times)} consecutive requests - failures", "0 errors",
           f"{errors} errors", errors == 0)

    def one(t):
        t0 = time.perf_counter()
        r = requests.post(f"{BASE}/api/predict", json={"text": t}, timeout=20)
        return (time.perf_counter() - t0) * 1000, r.status_code == 200 and r.json().get("success")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        conc = list(pool.map(one, perf_texts[:100]))
    wall = time.perf_counter() - t0
    c_times = [c[0] for c in conc]
    c_err = sum(1 for c in conc if not c[1])
    conc_stats = {"requests": len(conc), "mean_ms": statistics.mean(c_times), "p95_ms": float(np.percentile(c_times, 95)),
                  "max_ms": max(c_times), "errors": c_err, "wall_s": wall, "throughput_per_s": len(conc) / wall}
    record("PERF-04", "Performance", "100 requests sent by 10 users at the same time",
           "0 errors", f"{c_err} errors; total {wall:.2f} s ({conc_stats['throughput_per_s']:.1f} requests/s), "
           f"mean {conc_stats['mean_ms']:.1f} ms, max {conc_stats['max_ms']:.1f} ms", c_err == 0)
    alive = requests.get(f"{BASE}/api/health", timeout=5).status_code == 200
    record("PERF-05", "Performance", "Server still healthy after all tests", "GET /api/health = 200",
           f"HTTP {'200' if alive else 'not 200'}", alive)

    perf_df = pd.DataFrame([{"test": "consecutive", **seq}, {"test": "concurrent (10 users)", **conc_stats}])
    perf_df.round(2).to_csv(OUT_DIR / "performance_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"request": range(1, len(times) + 1), "response_ms": np.round(times, 2)}).to_csv(
        OUT_DIR / "response_times.csv", index=False)

finally:
    if edge is not None:
        subprocess.run(["taskkill", "/PID", str(edge.pid), "/T", "/F"], capture_output=True)
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
    log_file.close()
    if edge_profile:
        time.sleep(0.5)
        shutil.rmtree(edge_profile, ignore_errors=True)

# ===========================================================================
# 5. Documentation
# ===========================================================================
heading("5. WRITING TEST DOCUMENTATION")
df = pd.DataFrame(results)
df.to_csv(OUT_DIR / "test_cases.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(api_rows).to_csv(OUT_DIR / "api_test_results.csv", index=False, encoding="utf-8-sig")
summary = df.groupby("Category")["Status"].value_counts().unstack(fill_value=0)
for col in ["PASS", "FAIL"]:
    if col not in summary:
        summary[col] = 0
order = [c for c in ["Functional", "API", "ML", "UI", "Performance"] if c in summary.index]
summary = summary.loc[order, ["PASS", "FAIL"]]
total_pass, total = int((df["Status"] == "PASS").sum()), len(df)
print(summary.to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
ax.barh(summary.index[::-1], summary["PASS"][::-1], color="#55A868", label="PASS")
ax.barh(summary.index[::-1], summary["FAIL"][::-1], left=summary["PASS"][::-1], color="#C44E52", label="FAIL")
for i, (pas, fail) in enumerate(zip(summary["PASS"][::-1], summary["FAIL"][::-1])):
    ax.text(pas + fail + 0.3, i, f"{pas}/{pas + fail}", va="center")
ax.set_xlim(0, summary.sum(axis=1).max() * 1.2)
ax.set_xlabel("Number of test cases")
ax.set_title(f"Test Results by Category - {total_pass}/{total} passed")
ax.legend(loc="lower right")
ax = axes[1]
ax.hist(times, bins=30, color="#4C72B0")
ax.axvline(seq["mean_ms"], color="black", ls="--", label=f"mean {seq['mean_ms']:.1f} ms")
ax.axvline(seq["p95_ms"], color="#C44E52", ls=":", label=f"95th pct {seq['p95_ms']:.1f} ms")
ax.set_xlabel("Response time of POST /api/predict (ms)")
ax.set_ylabel("Requests")
ax.set_title(f"{len(times)} Consecutive Requests (startup {startup_time:.2f} s)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "testing_summary.png", dpi=150)
plt.close(fig)

failed = df[df["Status"] == "FAIL"]
md = [
    "# Phase 8 - Formal Application Testing Results", "",
    "All results were produced automatically by `src/phase8_app_testing.py` on "
    f"{time.strftime('%Y-%m-%d %H:%M')} (Windows, local machine). Nothing was edited by hand.", "",
    f"**Result: {total_pass} / {total} test cases passed.**", "",
    "![Testing summary](testing_summary.png)", "",
    "## Test environment",
    f"- Flask app started with `python app/app.py` on port {PORT} (separate test port)",
    "- API and performance tests: real HTTP requests with the `requests` library",
    "- ML integration tests: Flask test client on the same `app` module",
    "- Browser tests: headless Microsoft Edge controlled through the DevTools protocol",
    "- Model: saved LinearSVC (`models/best_model.pkl`), TF-IDF `models/tfidf_vectorizer.pkl`, "
    "preprocessing `src/preprocessing.py` - none were retrained or modified", "",
    "## Summary by category", "", summary.assign(Total=summary.sum(axis=1)).to_markdown(), "",
]
for cat, title in [("Functional", "1. Functional tests"), ("API", "2. API tests"),
                   ("ML", "3. Machine learning integration tests"), ("UI", "4. User interface tests"),
                   ("Performance", "5. Performance tests")]:
    sub = df[df["Category"] == cat][["Test ID", "Description", "Expected Result", "Actual Result", "Status"]]
    sub = sub.assign(**{"Actual Result": sub["Actual Result"].str.replace("|", "/", regex=False).str.slice(0, 220)})
    md += [f"## {title}", "", sub.to_markdown(index=False), ""]
md += [
    "## Performance details", "", perf_df.round(2).to_markdown(index=False), "",
    "Thresholds (startup < 30 s, average response < 200 ms, 0 errors) were set before running the tests "
    "as reasonable targets for an interactive local web app.", "",
    "## Screenshots (generated by the tests)", "",
    "| File | Shows |", "|---|---|",
    "| `screenshots/desktop_home.png` | Home page, desktop |",
    "| `screenshots/desktop_disaster_result.png` | Disaster prediction |",
    "| `screenshots/desktop_not_disaster_result.png` | Not Disaster prediction with processing details |",
    "| `screenshots/desktop_loading_state.png` | Loading state |",
    "| `screenshots/desktop_error_empty.png` | Empty input error |",
    "| `screenshots/desktop_error_server.png` | Server-side validation error |",
    "| `screenshots/mobile_home.png` | Home page, mobile |",
    "| `screenshots/mobile_result.png` | Prediction on mobile |", "",
    "## Failed tests", "",
    "None." if failed.empty else failed[["Test ID", "Description", "Actual Result"]].to_markdown(index=False), "",
]
(OUT_DIR / "test_results.md").write_text("\n".join(md), encoding="utf-8")
for f in sorted(OUT_DIR.rglob("*")):
    if f.is_file():
        print(f"Saved: {f.relative_to(ROOT)}")
print(f"\n{total_pass} / {total} test cases passed.")
print("Phase 8 complete." if failed.empty else "Phase 8 has FAILED tests - see test_results.md.")

# Phase 8 - Formal Application Testing Results

All results were produced automatically by `src/phase8_app_testing.py` on 2026-12-13 22:57 (Windows, local machine). Nothing was edited by hand.

**Result: 65 / 65 test cases passed.**

![Testing summary](testing_summary.png)

## Test environment
- Flask app started with `python app/app.py` on port 5055 (separate test port)
- API and performance tests: real HTTP requests with the `requests` library
- ML integration tests: Flask test client on the same `app` module
- Browser tests: headless Microsoft Edge controlled through the DevTools protocol
- Model: saved LinearSVC (`models/best_model.pkl`), TF-IDF `models/tfidf_vectorizer.pkl`, preprocessing `src/preprocessing.py` - none were retrained or modified

## Summary by category

| Category    |   PASS |   FAIL |   Total |
|:------------|-------:|-------:|--------:|
| Functional  |     10 |      0 |      10 |
| API         |     34 |      0 |      34 |
| ML          |      8 |      0 |       8 |
| UI          |      8 |      0 |       8 |
| Performance |      5 |      0 |       5 |

## 1. Functional tests

| Test ID   | Description                                                             | Expected Result                                                         | Actual Result                                                                                                     | Status   |
|:----------|:------------------------------------------------------------------------|:------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|:---------|
| FUN-01    | Homepage loads with all main elements                                   | title 'Disaster Tweet Classifier'; text area, buttons, counter present  | loaded=True, title='Disaster Tweet Classifier', elements present=True, load 661 ms                                | PASS     |
| FUN-02    | Character counter updates while typing and warns above 280              | '5 / 280 ...' then '300 / 280 ...' highlighted                          | '5 / 280 characters (tweet length)' / '300 / 280 characters (tweet length)' / warning style=True                  | PASS     |
| FUN-03    | Example button fills the text area                                      | text area contains the example tweet                                    | 'BREAKING: 6.8 magnitude earthquake strikes off the coast, bu...'                                                 | PASS     |
| FUN-04    | Submitting a disaster tweet shows 'Disaster'                            | label 'Disaster', score +2.1655 (same as API)                           | shown=True, label='Disaster', score=+2.1655                                                                       | PASS     |
| FUN-05    | Result display shows sentence, score, cleaned text and recognised terms | all fields filled and equal to the API response                         | 'This tweet appears to be about a real disaste...', clean='train derail near station morning severa...', terms=12 | PASS     |
| FUN-06    | Submitting a non-disaster tweet (with Ctrl+Enter) shows 'Not Disaster'  | label 'Not Disaster', score -1.1551                                     | label='Not Disaster', score=-1.1551                                                                               | PASS     |
| FUN-10    | Score meter marker is drawn at the position of the decision score       | score +2.1655 -> 100% along the bar, score -1.1551 -> 21% along the bar | 100.0%, 21.1%                                                                                                     | PASS     |
| FUN-07    | Clear button empties the text area and hides the result                 | empty text, result hidden, counter '0 / 280'                            | {'value': '', 'hidden': True, 'count': '0 / 280 characters (tweet length)', 'errHidden': True}                    | PASS     |
| FUN-08    | 'How it works' panel shows the 5 system stages                          | User interface -> API request -> Preprocessing -> ML model -> Output    | User interface -> API request -> Preprocessing -> ML model -> Output                                              | PASS     |
| FUN-09    | Performance panel shows the real Phase 4 test metrics                   | 62.4%, 69.6%, 56.6%, 85.3%                                              | 62.4%, 69.6%, 56.6%, 85.3%                                                                                        | PASS     |

## 2. API tests

| Test ID   | Description                                           | Expected Result                                 | Actual Result                                                                                                            | Status   |
|:----------|:------------------------------------------------------|:------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:---------|
| API-01    | GET / returns the web page                            | HTTP 200; HTML page with title                  | HTTP 200; text/html; charset=utf-8 (6780 bytes)                                                                          | PASS     |
| API-02    | GET /api/health reports the loaded model              | HTTP 200; status ok, LinearSVC, 13,221 features | HTTP 200; {"status": "ok", "model": "Support Vector Machine (LinearSVC)", "features": 13221, "labels": {"0": "Not Disast | PASS     |
| API-03    | POST /api/predict with a disaster tweet               | HTTP 200; label 1 'Disaster'                    | HTTP 200; {"success": true, "input": "Train derailed near the station this morning, several passengers injured and taken | PASS     |
| API-04    | POST /api/predict with a non-disaster tweet           | HTTP 200; label 0 'Not Disaster'                | HTTP 200; {"success": true, "input": "Going to the beach this weekend with friends, can't wait!", "label": 0, "label_nam | PASS     |
| API-05    | Empty text                                            | HTTP 400; error message                         | HTTP 400; {"success": false, "error": "Please enter a tweet."}                                                           | PASS     |
| API-06    | Whitespace-only text                                  | HTTP 400; error message                         | HTTP 400; {"success": false, "error": "Please enter a tweet."}                                                           | PASS     |
| API-07    | Missing 'text' field                                  | HTTP 400; error explaining format               | HTTP 400; {"success": false, "error": "Send JSON like {\"text\": \"your tweet\"}."}                                      | PASS     |
| API-08    | Malformed JSON body                                   | HTTP 400; JSON error, no crash                  | HTTP 400; {"success": false, "error": "Send JSON like {\"text\": \"your tweet\"}."}                                      | PASS     |
| API-09    | Body is not JSON (text/plain)                         | HTTP 400; JSON error                            | HTTP 400; {"success": false, "error": "Send JSON like {\"text\": \"your tweet\"}."}                                      | PASS     |
| API-10    | JSON array instead of object                          | HTTP 400; JSON error                            | HTTP 400; {"success": false, "error": "Send JSON like {\"text\": \"your tweet\"}."}                                      | PASS     |
| API-11    | Non-string input (number)                             | HTTP 400; 'must be text'                        | HTTP 400; {"success": false, "error": "The tweet must be text."}                                                         | PASS     |
| API-12    | Non-string input (list)                               | HTTP 400; 'must be text'                        | HTTP 400; {"success": false, "error": "The tweet must be text."}                                                         | PASS     |
| API-13    | Non-string input (null)                               | HTTP 400; error message                         | HTTP 400; {"success": false, "error": "Please enter a tweet."}                                                           | PASS     |
| API-14    | Input of 1,001 characters                             | HTTP 400; 'too long'                            | HTTP 400; {"success": false, "error": "The tweet is too long (1001 characters). Maximum is 1000."}                       | PASS     |
| API-15    | Input of exactly 1,000 characters (boundary, allowed) | HTTP 200; accepted                              | HTTP 200; {"success": true, "input": "flood flood flood flood flood flood flood flood flood flood flood flood flood floo | PASS     |
| API-16    | Only a link and emojis (nothing left after cleaning)  | HTTP 400; 'no meaningful words'                 | HTTP 400; {"success": false, "error": "The tweet has no meaningful words after cleaning (only links, mentions, numbers,  | PASS     |
| API-17    | Request body larger than 16 KB                        | HTTP 413; 'too large'                           | HTTP 413; {"success": false, "error": "Request is too large."}                                                           | PASS     |
| API-18    | Invalid method GET /api/predict                       | HTTP 405; JSON 405 error                        | HTTP 405; {"success": false, "error": "Method not allowed. Use POST for /api/predict."}                                  | PASS     |
| API-19    | Invalid method PUT /api/predict                       | HTTP 405; JSON 405 error                        | HTTP 405; {"success": false, "error": "Method not allowed. Use POST for /api/predict."}                                  | PASS     |
| API-20    | Invalid method DELETE /api/predict                    | HTTP 405; JSON 405 error                        | HTTP 405; {"success": false, "error": "Method not allowed. Use POST for /api/predict."}                                  | PASS     |
| API-21    | Invalid method PATCH /api/predict                     | HTTP 405; JSON 405 error                        | HTTP 405; {"success": false, "error": "Method not allowed. Use POST for /api/predict."}                                  | PASS     |
| API-22    | Invalid method POST /api/health                       | HTTP 405; JSON 405 error                        | HTTP 405; {"success": false, "error": "Method not allowed. Use POST for /api/predict."}                                  | PASS     |
| API-23    | Unknown API endpoint                                  | HTTP 404; JSON 404 error                        | HTTP 404; {"success": false, "error": "API endpoint not found."}                                                         | PASS     |
| API-24    | Unknown page                                          | HTTP 404; 404 page                              | HTTP 404; text/html; charset=utf-8 (207 bytes)                                                                           | PASS     |
| FMT-01    | Tweet format: ALL CAPS                                | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.8715); cleaned 'huge explosion chemical plant people injure'                                       | PASS     |
| FMT-02    | Tweet format: Hashtags and mentions                   | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.187); cleaned 'flood emergency road close flood'                                                   | PASS     |
| FMT-03    | Tweet format: URL inside text                         | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.5897); cleaned 'earthquake hit region soon'                                                        | PASS     |
| FMT-04    | Tweet format: Emojis with text                        | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.5892); cleaned 'wildfire spread near town'                                                         | PASS     |
| FMT-05    | Tweet format: Curly apostrophes / contractions        | HTTP 200 and a valid label                      | HTTP 200; Not Disaster (-1.301); cleaned 'not safe bridge collapse not cross'                                            | PASS     |
| FMT-06    | Tweet format: Multi-line text                         | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.545); cleaned 'storm update power line down stay indoors'                                          | PASS     |
| FMT-07    | Tweet format: HTML entity                             | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.1506); cleaned 'fire smoke report downtown'                                                        | PASS     |
| FMT-08    | Tweet format: Very short (one word)                   | HTTP 200 and a valid label                      | HTTP 200; Disaster (0.7162); cleaned 'earthquake'                                                                        | PASS     |
| FMT-09    | Tweet format: Repeated punctuation                    | HTTP 200 and a valid label                      | HTTP 200; Not Disaster (-0.2307); cleaned 'help flood everywhere'                                                        | PASS     |
| FMT-10    | Tweet format: Non-English (Filipino)                  | HTTP 200 and a valid label                      | HTTP 200; Not Disaster (-0.8991); cleaned 'malakas na lindol sa batangas maraming bahay ang nasira'                      | PASS     |

## 3. Machine learning integration tests

| Test ID   | Description                                                                            | Expected Result                                                | Actual Result                                                   | Status   |
|:----------|:---------------------------------------------------------------------------------------|:---------------------------------------------------------------|:----------------------------------------------------------------|:---------|
| ML-01     | App uses the saved LinearSVC model (best_model.pkl)                                    | LinearSVC with identical coefficients and intercept            | LinearSVC, coef equal = True, intercept equal = True            | PASS     |
| ML-02     | App uses the saved TF-IDF vectorizer (tfidf_vectorizer.pkl)                            | Same vocabulary (13,221 terms), same IDF weights, ngram (1, 2) | vocab 13,221, same vocab = True, same idf = True, ngram (1, 2)  | PASS     |
| ML-03     | App uses the same preprocessing function as training                                   | predictor.clean_text IS src/preprocessing.clean_text           | same function object = True; module file = src\preprocessing.py | PASS     |
| ML-04     | API predictions for all 2,156 test tweets match the evaluated model (Phase 5)          | 2,156 / 2,156 identical labels                                 | 2,156 / 2,156 identical labels; API accuracy 0.8530             | PASS     |
| ML-05     | Predictions are generated dynamically (scores differ between tweets)                   | Many different decision scores                                 | 2,046 distinct scores out of 2,156                              | PASS     |
| ML-06     | Output changes when the model object is replaced (no hidden rules)                     | labels flip with a flipped model, then return to normal        | normal [1, 0] -> flipped model [0, 1] -> restored [1, 0]        | PASS     |
| ML-07     | No hardcoded disaster keywords in app.py, script.js, predictor.py                      | none of 15 disaster words appear in the code                   | none found                                                      | PASS     |
| ML-08     | Correct labels: 1 = 'Disaster', 0 = 'Not Disaster', label = sign of score (300 tweets) | all consistent                                                 | all consistent                                                  | PASS     |

## 4. User interface tests

| Test ID   | Description                                                         | Expected Result                                                            | Actual Result                                                                                                                                                  | Status   |
|:----------|:--------------------------------------------------------------------|:---------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------|
| UI-01     | Desktop layout (1280 px wide)                                       | no horizontal scroll; 5-column 'How it works'; 4 metric tiles in a row     | width 1280px, horizontal overflow=False, pipeline columns=5, metric columns=4                                                                                  | PASS     |
| UI-02     | Error message for empty input (client-side validation)              | red message 'Please enter a tweet before classifying.' and highlighted box | visible=True, text='Please enter a tweet before classifying.', highlighted=True                                                                                | PASS     |
| UI-03     | Server-side error message is shown on the page (link + emojis only) | message from the API: '...no meaningful words after cleaning...'           | 'The tweet has no meaningful words after cleaning (only links, mentions, numbers, emojis or very common words).'                                               | PASS     |
| UI-04     | Error message when the server cannot be reached                     | 'Could not reach the server...'                                            | 'Could not reach the server. Make sure the Flask app is running.'                                                                                              | PASS     |
| UI-05     | Loading state while waiting for the API                             | button disabled, 'Classifying...', spinner visible; restored afterwards    | during: {'disabled': True, 'text': 'Classifying...', 'spinner': 'block'}; after: {'disabled': False, 'text': 'Classify Tweet'}                                 | PASS     |
| UI-06     | Both result types are visually distinct                             | Disaster = red border + '!'; Not Disaster = green border + check mark      | Disaster: {'border': 'rgb(217, 58, 50)', 'label': 'Disaster', 'icon': '!'}; Not Disaster: {'border': 'rgb(31, 138, 84)', 'label': 'Not Disaster', 'icon': '✓'} | PASS     |
| UI-07     | Mobile layout (375 px wide)                                         | no horizontal scroll; 'How it works' stacked (1 column); metrics 2 per row | width 375px, horizontal overflow=False, pipeline columns=1, metric columns=2, button inside screen=True                                                        | PASS     |
| UI-08     | Prediction works and fits the screen on mobile                      | 'Disaster' shown, no horizontal scroll                                     | label='Disaster', horizontal overflow=False                                                                                                                    | PASS     |

## 5. Performance tests

| Test ID   | Description                                                 | Expected Result       | Actual Result                                                         | Status   |
|:----------|:------------------------------------------------------------|:----------------------|:----------------------------------------------------------------------|:---------|
| PERF-01   | Application startup time (process start -> /api/health OK)  | < 30 s                | 5.34 s                                                                | PASS     |
| PERF-02   | 200 consecutive prediction requests - average response time | average < 200 ms      | mean 19.3 ms, median 14.2 ms, 95th percentile 32.6 ms, max 103.1 ms   | PASS     |
| PERF-03   | 200 consecutive requests - failures                         | 0 errors              | 0 errors                                                              | PASS     |
| PERF-04   | 100 requests sent by 10 users at the same time              | 0 errors              | 0 errors; total 0.69 s (145.0 requests/s), mean 65.4 ms, max 120.0 ms | PASS     |
| PERF-05   | Server still healthy after all tests                        | GET /api/health = 200 | HTTP 200                                                              | PASS     |

## Performance details

| test                  |   requests |   mean_ms |   median_ms |   p95_ms |   min_ms |   max_ms |   errors |   throughput_per_s |   wall_s |
|:----------------------|-----------:|----------:|------------:|---------:|---------:|---------:|---------:|-------------------:|---------:|
| consecutive           |        200 |     19.27 |        14.2 |    32.62 |     7.92 |   103.07 |        0 |              51.88 |   nan    |
| concurrent (10 users) |        100 |     65.36 |       nan   |    92.97 |   nan    |   119.96 |        0 |             144.98 |     0.69 |

Thresholds (startup < 30 s, average response < 200 ms, 0 errors) were set before running the tests as reasonable targets for an interactive local web app.

## Screenshots (generated by the tests)

| File | Shows |
|---|---|
| `screenshots/desktop_home.png` | Home page, desktop |
| `screenshots/desktop_disaster_result.png` | Disaster prediction |
| `screenshots/desktop_not_disaster_result.png` | Not Disaster prediction with processing details |
| `screenshots/desktop_loading_state.png` | Loading state |
| `screenshots/desktop_error_empty.png` | Empty input error |
| `screenshots/desktop_error_server.png` | Server-side validation error |
| `screenshots/mobile_home.png` | Home page, mobile |
| `screenshots/mobile_result.png` | Prediction on mobile |

## Failed tests

None.

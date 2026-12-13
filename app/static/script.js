// Disaster Tweet Classifier - front end
// Sends the tweet to the Flask API and displays the prediction returned by the trained model.
// No prediction logic lives here: every label comes from POST /api/predict.

(function () {
  "use strict";

  const form = document.getElementById("tweet-form");
  const textarea = document.getElementById("tweet");
  const charCount = document.getElementById("char-count");
  const formError = document.getElementById("form-error");
  const classifyBtn = document.getElementById("classify-btn");
  const clearBtn = document.getElementById("clear-btn");
  const result = document.getElementById("result");

  const MAX_CHARS = parseInt(charCount.dataset.max, 10) || 1000;
  const TWEET_LENGTH = 280;
  const METER_RANGE = 2; // the meter shows scores from -2 to +2 (values beyond are clamped)

  function updateCount() {
    const n = textarea.value.length;
    charCount.textContent = `${n} / ${TWEET_LENGTH} characters (tweet length)`;
    charCount.classList.toggle("over", n > TWEET_LENGTH);
  }

  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
    textarea.classList.add("invalid");
  }

  function clearError() {
    formError.hidden = true;
    formError.textContent = "";
    textarea.classList.remove("invalid");
  }

  function setLoading(loading) {
    classifyBtn.disabled = loading;
    classifyBtn.classList.toggle("loading", loading);
    classifyBtn.querySelector(".btn-label").textContent = loading ? "Classifying..." : "Classify Tweet";
  }

  function strengthText(score) {
    const a = Math.abs(score);
    if (a < 0.25) return "close to the boundary - low certainty";
    if (a < 0.75) return "moderate distance from the boundary";
    return "far from the boundary - high certainty";
  }

  function renderResult(data) {
    const disaster = data.is_disaster;
    result.classList.toggle("is-disaster", disaster);
    result.classList.toggle("is-safe", !disaster);
    document.getElementById("result-icon").textContent = disaster ? "!" : "✓";
    document.getElementById("result-label").textContent = data.label_name;
    document.getElementById("result-sentence").textContent = disaster
      ? "This tweet appears to be about a real disaster or emergency."
      : "This tweet does not appear to be about a real disaster.";

    const score = data.decision_score;
    document.getElementById("score-value").textContent = (score > 0 ? "+" : "") + score.toFixed(4);
    document.getElementById("score-strength").textContent = strengthText(score);
    const clamped = Math.max(-METER_RANGE, Math.min(METER_RANGE, score));
    document.getElementById("meter-marker").style.left = `${((clamped + METER_RANGE) / (2 * METER_RANGE)) * 100}%`;

    document.getElementById("detail-input").textContent = data.input;
    document.getElementById("detail-clean").textContent = data.clean_text;
    document.getElementById("detail-term-count").textContent = data.known_terms.length;
    const terms = document.getElementById("detail-terms");
    terms.replaceChildren();
    if (data.known_terms.length === 0) {
      const span = document.createElement("span");
      span.className = "term-empty";
      span.textContent = "None of these words appeared in the training vocabulary, so the prediction is based only on the model's bias.";
      terms.appendChild(span);
    } else {
      data.known_terms.forEach((t) => {
        const span = document.createElement("span");
        span.className = "term";
        span.textContent = t;
        terms.appendChild(span);
      });
    }

    result.hidden = false;
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function classify() {
    clearError();
    const text = textarea.value.trim();

    // Client-side validation (the server validates again)
    if (!text) {
      showError("Please enter a tweet before classifying.");
      textarea.focus();
      return;
    }
    if (text.length > MAX_CHARS) {
      showError(`The tweet is too long (${text.length} characters). Maximum is ${MAX_CHARS}.`);
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text }),
      });
      let data;
      try {
        data = await response.json();
      } catch (e) {
        throw new Error(`The server returned an unexpected response (HTTP ${response.status}).`);
      }
      if (!response.ok || !data.success) {
        result.hidden = true;
        showError(data.error || `Request failed (HTTP ${response.status}).`);
        return;
      }
      renderResult(data);
    } catch (err) {
      result.hidden = true;
      showError(err.message.startsWith("The server")
        ? err.message
        : "Could not reach the server. Make sure the Flask app is running.");
    } finally {
      setLoading(false);
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    classify();
  });

  textarea.addEventListener("input", () => {
    updateCount();
    if (!formError.hidden) clearError();
  });

  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      classify();
    }
  });

  clearBtn.addEventListener("click", () => {
    textarea.value = "";
    updateCount();
    clearError();
    result.hidden = true;
    textarea.focus();
  });

  document.querySelectorAll(".chip[data-example]").forEach((chip) => {
    chip.addEventListener("click", () => {
      textarea.value = chip.dataset.example;
      updateCount();
      clearError();
      textarea.focus();
    });
  });

  updateCount();
})();

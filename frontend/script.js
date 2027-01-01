
const API_URL = "http://127.0.0.1:8000";

const emailInput = document.getElementById("emailInput");
const resultCard = document.getElementById("resultCard");
const resultDiv = document.getElementById("predictionText");
const checkBtn = document.getElementById("checkBtn");

// Character counter
emailInput.addEventListener("input", () => {
    document.getElementById("charCount").innerText =
        `${emailInput.value.length} / 1000`;
});

async function checkSpam() {

    const email = emailInput.value.trim();

    if (email === "") {
        alert("Please enter an email message.");
        return;
    }

    checkBtn.disabled = true;
    document.getElementById("buttonText").innerText = "Analyzing...";
    resultCard.classList.add("hidden");

    try {

        const response = await fetch(`${API_URL}/predict`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                email: email
            })

        });

        const responseData = await response.json();

        if (!response.ok) {
            throw new Error("Prediction request failed");
        }

        // Support both direct and wrapped API responses
        const data = responseData.data ?? responseData;

        const prediction = String(
            typeof data.prediction === "object"
                ? data.prediction.prediction
                : data.prediction
        ).toUpperCase();

        let probability = Number(
            data.spam_probability ??
            data.probability ??
            data.prediction?.spam_probability
        );

        if (!Number.isFinite(probability)) {
            throw new Error("Spam probability missing from API response");
        }

        // Convert probability from 0-1 to 0-100 if necessary
        if (probability <= 1) {
            probability *= 100;
        }

        probability = Math.min(100, Math.max(0, probability));

        const isSpam =
            prediction === "SPAM" ||
            prediction === "SPAM EMAIL";

        const confidence = isSpam
            ? probability
            : 100 - probability;

        // Show result card
        resultCard.classList.remove("hidden");

        // Prediction banner
        const banner = document.getElementById("predictionBanner");

        banner.classList.toggle("safe", !isSpam);

        resultDiv.innerText = isSpam
            ? "SPAM EMAIL"
            : "NOT SPAM";

        document.getElementById("resultIcon").innerText =
            isSpam ? "!" : "✓";

        document.getElementById("predictionDescription").innerText =
            isSpam
                ? "This email has been classified as spam."
                : "This email has been classified as legitimate.";

        // Probability and confidence
        document.getElementById("spamProbability").innerText =
            `${probability.toFixed(2)}%`;

        document.getElementById("confidence").innerText =
            `${confidence.toFixed(2)}%`;

        document.getElementById("probabilityLabel").innerText =
            `${probability.toFixed(2)}%`;

        // Progress bar
        const bar = document.getElementById("probabilityBar");

        bar.style.width = `${probability}%`;

        bar.classList.toggle("safe", !isSpam);

        // Show original email safely
        document.getElementById("analyzedEmail").textContent = email;

        // Scroll to result
        resultCard.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {

        console.error("Prediction error:", error);

        alert(error.message || "Unable to connect to the server.");

    } finally {

        checkBtn.disabled = false;

        document.getElementById("buttonText").innerText =
            "Analyze Email";

    }
}


// Reset and analyze another email
function resetAnalysis() {

    emailInput.value = "";

    document.getElementById("charCount").innerText = "0 / 10000";

    resultCard.classList.add("hidden");

    emailInput.focus();

}

async function predict(type) {
  const fileInput = document.getElementById(type + "Image");
  const resultEl = document.getElementById(type + "Result");

  if (!fileInput.files.length) {
    alert("Please select an image first!");
    return;
  }

  // Add a loading animation
  resultEl.textContent = "Analyzing...";
  resultEl.style.color = '#45a29e';
  resultEl.style.animation = 'pulse 1s infinite';

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const response = await fetch(`http://127.0.0.1:8000/predict/${type}`, {
      method: "POST",
      body: formData
    });

    const data = await response.json();
    
    // Animate the result text
    resultEl.style.animation = ''; // Reset animation
    resultEl.textContent = "Prediction: " + data.prediction;
    resultEl.style.color = '#66fcf1'; // Change color to highlight result
    resultEl.style.animation = 'fadeInResult 1s ease-out';
    
  } catch (error) {
    resultEl.textContent = "Prediction failed. Please try again.";
    resultEl.style.color = '#ff6b6b';
    resultEl.style.animation = 'shake 0.5s';
  }
}
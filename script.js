let session = null;

const xMeans = [0.00144181, 0.00018389, 0.00173566, 0.00117939, -0.00055551];
const xScales = [0.04626839, 0.04757647, 0.04720827, 0.04840002, 0.04771808];

const yMean = 153.73654391;
const yScale = 77.95125408;

async function loadModel() {
  const resultText = document.getElementById("result");

  try {
    resultText.innerText = "Loading";
    session = await ort.InferenceSession.create("diabetes_model.onnx", {
      executionProviders: ['wasm']
    });
    resultText.innerText = "Enter values and click predict";
  } catch (error) {
    console.error("error:", error);
    resultText.innerText = "Error loading model: " + error.message;
  }
}

function scaleInput(values) {
  return values.map((v, i) => (v - xMeans[i]) / xScales[i]);
}

function unscaleOutput(value) {
  return value * yScale + yMean;
}

async function predictValue() {
  const resultText = document.getElementById("result");

  if (!session) {
    resultText.innerText = "Model failed to load";
    return;
  }

  const values = [
    parseFloat(document.getElementById("feature1").value),
    parseFloat(document.getElementById("feature2").value),
    parseFloat(document.getElementById("feature3").value),
    parseFloat(document.getElementById("feature4").value),
    parseFloat(document.getElementById("feature5").value)
  ];

  if (values.some(isNaN)) {
    resultText.innerText = "enter all values.";
    return;
  }

  try {
    const scaled = scaleInput(values);
    const tensor = new ort.Tensor("float32", Float32Array.from(scaled), [1, 5]);

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    const results = await session.run({ [inputName]: tensor });
    const predictionScaled = results[outputName].data[0];
    const prediction = unscaleOutput(predictionScaled);

    resultText.innerText = "Predicted value: " + prediction.toFixed(2);
  } catch (error) {
    console.error("Prediction error:", error);
    resultText.innerText = "Prediction failed: " + error.message;
  }
}

loadModel();
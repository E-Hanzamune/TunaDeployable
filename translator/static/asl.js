// -------------------------
// MODEL + LABELS
// -------------------------
const labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10","A","B","C","D","E","F","Father","Food","G","H","I","I Love You","J","K","L","Me","Mother","O","P","Play","Q","R","S","T","U","V","W","X","Y","Z","M","N","Remove", "RemoveAll", "ChangeModel"];

const IMG_SIZE = 300;
const OFFSET = 20;

// Prediction smoothing buffer
const predictionBuffer = [];
const BUFFER_SIZE = 5;

let model;

// -------------------------
// LOAD TFJS MODEL
// -------------------------
const MODEL_URL = "http://localhost:8080/package/Model/model.json";
async function loadModel() {
  const model = await tf.loadLayersModel(MODEL_URL);
  console.log("Model loaded.");
}

loadModel();

// -------------------------
// DOM ELEMENTS
// -------------------------
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// -------------------------
// START CAMERA
// -------------------------
navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
  video.srcObject = stream;
});

// -------------------------
// MEDIAPIPE HAND SETUP
// -------------------------

const MEDIA_PACKAGE_URL = "http://localhost:8080/package/hands/";

const hands = new Hands({
  locateFile: (file) => MEDIA_PACKAGE_URL + file
});



hands.setOptions({
  maxNumHands: 1,
  minDetectionConfidence: 0.6,
  minTrackingConfidence: 0.6
});

hands.onResults(onHandResults);


const camera = new Camera(video, {
  onFrame: async () => {
    await hands.send({ image: video });
  },
  width: 640,
  height: 480
});
camera.start();

// -------------------------
// MAIN HANDLER
// -------------------------
async function onHandResults(results) {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) return;

  const hand = results.multiHandLandmarks[0];

  // Convert landmarks to bounding box (like cvzone bbox)
  const xPoints = hand.map(p => p.x * canvas.width);
  const yPoints = hand.map(p => p.y * canvas.height);

  const xMin = Math.min(...xPoints);
  const xMax = Math.max(...xPoints);
  const yMin = Math.min(...yPoints);
  const yMax = Math.max(...yPoints);

  const w = xMax - xMin;
  const h = yMax - yMin;

  // Add offset
  let x1 = Math.max(0, xMin - OFFSET);
  let y1 = Math.max(0, yMin - OFFSET);
  let x2 = Math.min(canvas.width, xMax + OFFSET);
  let y2 = Math.min(canvas.height, yMax + OFFSET);

  // Crop image
  const cropWidth = x2 - x1;
  const cropHeight = y2 - y1;

  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = cropWidth;
  cropCanvas.height = cropHeight;
  const cropCtx = cropCanvas.getContext("2d");
  cropCtx.drawImage(canvas, x1, y1, cropWidth, cropHeight, 0, 0, cropWidth, cropHeight);

  // Resize into white 300x300 background
  const imgWhite = document.createElement("canvas");
  imgWhite.width = IMG_SIZE;
  imgWhite.height = IMG_SIZE;
  const wctx = imgWhite.getContext("2d");

  wctx.fillStyle = "white";
  wctx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);

  let newW, newH;
  if (h > w) {
    // Tall
    const scale = IMG_SIZE / h;
    newW = Math.ceil(scale * w);
    newH = IMG_SIZE;
    const gap = Math.floor((IMG_SIZE - newW) / 2);
    wctx.drawImage(cropCanvas, 0, 0, w, h, gap, 0, newW, newH);
  } else {
    // Wide
    const scale = IMG_SIZE / w;
    newH = Math.ceil(scale * h);
    newW = IMG_SIZE;
    const gap = Math.floor((IMG_SIZE - newH) / 2);
    wctx.drawImage(cropCanvas, 0, 0, w, h, 0, gap, newW, newH);
  }

  // Convert image to tensor
  const input = tf.browser.fromPixels(imgWhite).toFloat().expandDims(0);

  // Predict
  const prediction = await model.predict(input).data();
  input.dispose();

  // Add to smoothing buffer
  predictionBuffer.push(prediction);
  if (predictionBuffer.length > BUFFER_SIZE) predictionBuffer.shift();

  // Smooth prediction
  let finalIndex = 0;
  if (predictionBuffer.length === BUFFER_SIZE) {
    const avg = tf.tensor(predictionBuffer).mean(0).dataSync();
    finalIndex = avg.indexOf(Math.max(...avg));
  } else {
    finalIndex = prediction.indexOf(Math.max(...prediction));
  }

  const label = labels[finalIndex];

  // Draw box + label
  ctx.strokeStyle = "magenta";
  ctx.lineWidth = 4;
  ctx.strokeRect(x1, y1, cropWidth, cropHeight);

  ctx.fillStyle = "magenta";
  ctx.fillRect(x1, y1 - 40, 140, 40);

  ctx.fillStyle = "white";
  ctx.font = "24px Arial";
  ctx.fillText(label, x1 + 10, y1 - 10);
}

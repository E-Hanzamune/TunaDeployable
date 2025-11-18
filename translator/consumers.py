# translator/consumers.py
import json, base64
import numpy as np
import cv2
import mediapipe as mp
from google import genai

from channels.generic.websocket import AsyncWebsocketConsumer
from sympy import false
from tensorflow.keras.models import load_model
import asyncio
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
from tensorflow.keras.layers import LSTM, Dense
import math
from tensorflow.keras.models import Sequential


mp_holistic = mp.solutions.holistic

# Load model once
from django.conf import settings
import os

mp_holistic = mp.solutions.holistic  # Holistic model
mp_drawing = mp.solutions.drawing_utils  # Drawing utilities
actions = np.array(['first', 'good', 'goodbye', 'hello', 'I\'m finished', 'it was delicious', 'me', 'morning', 'shower', 'whitespace'])

def mediapipe_detection(image, model):
    image = cv2.flip(image, 1)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False  # Image is no longer writeable
    results = model.process(image)  # Make prediction
    image.flags.writeable = True  # Image is now writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # COLOR COVERSION RGB 2 BGR
    return image, results


def draw_landmarks(image, results):
    # Draw face connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)  # Draw pose connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks,
                              mp_holistic.HAND_CONNECTIONS)  # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks,
                              mp_holistic.HAND_CONNECTIONS)  # Draw right hand connections


def draw_styled_landmarks(image, results):
    # Draw face connections

    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2)
                              )
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
                              )
    # Draw right hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
                              )



model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.load_weights(os.path.join(settings.BASE_DIR, 'translator', 'action.h5'),by_name=True, skip_mismatch=True)

model_path = os.path.join(settings.BASE_DIR, "translator", "Model", "keras_model.h5")
labels_path = os.path.join(settings.BASE_DIR, "translator", "Model", "labels.txt")
classifier = Classifier(model_path, labels_path)

model.summary()
sequence = []
sentence = []
predictions = []
threshold = 0.8
CONF_THRESHOLD = 0.95

offset = 20
imgSize = 300
labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "B", "C", "D", "E", "F", "Father", "Food",
          "G", "H", "I", "I Love You", "J", "K", "L", "Me", "Mother", "O", "P", "Play", "Q", "R", "S", "T",
          "U",
          "V", "W", "X", "Y", "Z", "M", "N", "Remove", "RemoveAll", "ChangeModel"]
# Smoothing buffer
prediction_buffer = []
BUFFER_SIZE = 5  # change to 5, 10, 15 etc.
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

class ASLConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.accept()
        self.sequence = []
        self.sentence = []
        self.predictions = []
        self.prediction_buffer = []
        self.BUFFER_SIZE = 5
        self.threshold = 0.8
        self.CONF_THRESHOLD = 0.95
        self.offset = 20
        self.imgSize = 300
        self.labels = [
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "B", "C", "D", "E", "F", "Father", "Food",
            "G", "H", "I", "I Love You", "J", "K", "L", "Me", "Mother", "O", "P", "Play", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z", "M", "N", "Remove", "RemoveAll", "ChangeModel"
        ]
        self.useactionai = False
        self.numm = 1
        self.client = genai.Client(api_key="AIzaSyBTc2S6D4eP3fEyXD6FrrW04bsqIQQxKOQ")
        self.detector = HandDetector(maxHands=1)
        self.holistic = mp_holistic.Holistic(min_detection_confidence=0.3, min_tracking_confidence=0.3)
        self.filename1 = os.path.join('output_folder1', f"frame_{self.numm:04d}.jpg")
        self.filename2= os.path.join('output_folder2', f"frame_{self.numm:04d}.jpg")
        self.filename3 = os.path.join('output_folder3', f"frame_{self.numm:04d}.jpg")
        self.filename4 = os.path.join('output_folder4', f"frame_{self.numm:04d}.jpg")
        self.holistic = mp_holistic.Holistic(min_detection_confidence=0.3, min_tracking_confidence=0.3)

    async def disconnect(self, close_code):
        self.holistic.close()

    async def receive(self, text_data=None, bytes_data=None):
        # Handle JSON/text messages
        if text_data is not None:
            data = json.loads(text_data)
            # handle metadata here
            print("Metadata:", data)
            msg_type = data.get("type")
            payload = data.get("data")
            sent = " ".join(sentence)

            if payload == "english":
                response = self.client.models.generate_content(
                    model="gemini-2.0-flash-lite",
                    contents="Translate these ASL Words into proper English. No explanation needed: " + sent
                )

                translated_text = response.text  # <-- correct way to extract

                await self.send(text_data=json.dumps({
                    "type": "translated",
                    "text": translated_text
                }))

                await asyncio.sleep(0)

            if payload == "X":
                if sentence:  # prevent pop() on empty list
                    sentence.pop()

                await self.send(text_data=json.dumps({
                    "type": "translation_update",
                    "translation": " ".join(sentence)
                }))

                await asyncio.sleep(0)

            if payload == "tagalog":
                response = self.client.models.generate_content(
                    model="gemini-2.0-flash-lite",
                    contents=f"Translate these ASL words into proper Tagalog sentence. No explanation needed:" + sent
                )

                translated_text = response.text  # EXTRACT CORRECT TEXT

                await self.send(text_data=json.dumps({
                    "type": "translated",
                    "text": translated_text
                }))

                await asyncio.sleep(0)
            return

        # Handle binary frames
        if bytes_data is not None:
            # Convert to np.array and decode with OpenCV
            nparr = np.frombuffer(bytes_data, np.uint8)
            self.numm+=1
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            os.makedirs('output_folder1', exist_ok=True)
            os.makedirs('output_folder2', exist_ok=True)
            os.makedirs('output_folder3', exist_ok=True)
            os.makedirs('output_folder4', exist_ok=True)
            frame = cv2.flip(frame, 1)


            image_rgb, results = mediapipe_detection(frame, self.holistic)
            draw_styled_landmarks(image_rgb, results)
            keypoints = extract_keypoints(results)
            global sequence, predictions
            sequence.append(keypoints)
            sequence = sequence[-30:]

            if(self.useactionai==True):
                imgOutput = frame.copy()
                hands, img = self.detector.findHands(frame)
                if hands:
                    hand = hands[0]
                    x, y, w, h = hand['bbox']

                    imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                    imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]
                    # SAFE CROP SECTION — prevents crash
                    hImg, wImg = img.shape[:2]

                    x1 = max(0, x - offset)
                    y1 = max(0, y - offset)
                    x2 = min(wImg, x + w + offset)
                    y2 = min(hImg, y + h + offset)

                    imgCrop = img[y1:y2, x1:x2]

                    # Safety check
                    if imgCrop is None or imgCrop.size == 0:
                        print("Crop is empty, skipping frame")

                    imgCropShape = imgCrop.shape
                    aspectRatio = h / w
                    if aspectRatio > 1:
                        k = imgSize / h
                        wCal = math.ceil(k * w)
                        wCal = min(wCal, imgSize)
                        imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                        imgResizeShape = imgResize.shape
                        wGap = math.ceil((imgSize - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                        cv2.imwrite(self.filename1, imgResize)
                        prediction, index = classifier.getPrediction(imgWhite, draw=False)

                        # Add to buffer
                        prediction_buffer.append(prediction)

                        # Keep buffer size fixed
                        if len(prediction_buffer) > BUFFER_SIZE:
                            prediction_buffer.pop(0)

                        # Only compute smoothed prediction when enough frames collected
                        if len(prediction_buffer) == BUFFER_SIZE:
                            # Average the confidence scores across frames
                            avg_confidence = np.mean(prediction_buffer, axis=0)

                            # Pick the highest-scoring label
                            smooth_index = int(np.argmax(avg_confidence))

                            # CONFIDENCE OF SMOOTHED OUTPUT (optional)
                            smooth_conf = avg_confidence[smooth_index]

                            # Print smooth result
                            print("Smoothed:", labels[smooth_index], "Confidence:", smooth_conf)

                            best_index = int(np.argmax(avg_confidence))
                            best_conf = float(avg_confidence[best_index])
                            best_label = labels[best_index]

                            if ((best_conf >= CONF_THRESHOLD)):
                                if (best_label == "Remove"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.pop()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif (best_label == "RemoveAll"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.clear()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif (best_label == "ChangeModel"and(best_label!="RemoveAll")):
                                    self.useactionai = False
                                    print("Model Changed! to gestures only")


                            else:
                                print("Below threshold – skipped.")
                            # Clear buffer for next 5-frame batch
                            prediction_buffer.clear()

                            await self.send(text_data=json.dumps({
                                'translation': ' '.join(sentence)
                            }))
                            smooth_index = int(np.argmax(avg_confidence))  # CONFIDENCE OF SMOOTHED OUTPUT (optional)

                            # Use smoothed label for drawing
                            final_label = labels[smooth_index]
                        else:
                            # Not enough frames yet → fallback to instant prediction
                            final_label = labels[index]

                    else:
                        k = imgSize / w
                        hCal = math.ceil(k * h)
                        hCal = min(hCal, imgSize)
                        imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                        imgResizeShape = imgResize.shape
                        hGap = math.ceil((imgSize - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize
                        cv2.imwrite(self.filename2, imgResize)

                        prediction, index = classifier.getPrediction(imgWhite, draw=False)

                        # Add to buffer
                        prediction_buffer.append(prediction)

                        # Keep buffer size fixed
                        if len(prediction_buffer) > BUFFER_SIZE:
                            prediction_buffer.pop(0)

                        # Only compute smoothed prediction when enough frames collected
                        if len(prediction_buffer) == BUFFER_SIZE:
                            # Average the confidence scores across frames
                            avg_confidence = np.mean(prediction_buffer, axis=0)
                            # Pick the highest-scoring label
                            smooth_index = int(np.argmax(avg_confidence))

                            # CONFIDENCE OF SMOOTHED OUTPUT (optional)
                            smooth_conf = avg_confidence[smooth_index]

                            # Print smooth result
                            print("Smoothed:", labels[smooth_index], "Confidence:", smooth_conf)

                            best_index = int(np.argmax(avg_confidence))
                            best_conf = float(avg_confidence[best_index])
                            best_label = labels[best_index]

                            if ((best_conf >= CONF_THRESHOLD)):
                                if (best_label == "Remove"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.pop()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif (best_label == "RemoveAll"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.clear()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif (best_label == "ChangeModel"and(best_label!="RemoveAll")):
                                    self.useactionai = False
                                    print("Model Changed! to gestures only")
                            else:
                                pass
                            # Clear buffer for next 5-frame batch
                            prediction_buffer.clear()
                if len(sequence) == 30:
                    print("igothere")
                    res = model.predict(np.expand_dims(sequence, axis=0))[0]
                    print(actions[np.argmax(res)])
                    predictions.append(np.argmax(res))
                    if np.unique(predictions[-10:])[0] == np.argmax(res):
                        if res[np.argmax(res)] > threshold:

                            if len(sentence) > 0:
                                if actions[np.argmax(res)] != sentence[-1]:
                                    if (actions[np.argmax(res)] != 'whitespace'):
                                        sentence.append(actions[np.argmax(res)])
                            else:
                                if (actions[np.argmax(res)] != 'whitespace'):
                                    sentence.append(actions[np.argmax(res)])

                await self.send(text_data=json.dumps({
                    'translation': ' '.join(sentence)
                }))

                await asyncio.sleep(0)

            if(self.useactionai==False):
                imgOutput = frame.copy()
                hands, img = self.detector.findHands(frame)
                if hands:
                    hand = hands[0]
                    x, y, w, h = hand['bbox']

                    imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                    imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]
                    # SAFE CROP SECTION — prevents crash
                    hImg, wImg = img.shape[:2]

                    x1 = max(0, x - offset)
                    y1 = max(0, y - offset)
                    x2 = min(wImg, x + w + offset)
                    y2 = min(hImg, y + h + offset)

                    imgCrop = img[y1:y2, x1:x2]

                    # Safety check
                    if imgCrop is None or imgCrop.size == 0:
                        print("Crop is empty, skipping frame")



                    imgCropShape = imgCrop.shape
                    aspectRatio = h / w
                    if aspectRatio > 1:
                        k = imgSize / h
                        wCal = math.ceil(k * w)
                        wCal = min(wCal, imgSize)
                        imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                        imgResizeShape = imgResize.shape
                        wGap = math.ceil((imgSize - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                        cv2.imwrite(self.filename3, imgResize)

                        if (self.useactionai != True):
                            prediction, index = classifier.getPrediction(imgWhite, draw=False)
                        else:
                            prediction = None
                            index = None
                        # Add to buffer
                        prediction_buffer.append(prediction)

                        # Keep buffer size fixed
                        if len(prediction_buffer) > BUFFER_SIZE:
                            prediction_buffer.pop(0)

                        # Only compute smoothed prediction when enough frames collected
                        if len(prediction_buffer) == BUFFER_SIZE:
                            # Average the confidence scores across frames
                            avg_confidence = np.mean(prediction_buffer, axis=0)

                            # Pick the highest-scoring label
                            smooth_index = int(np.argmax(avg_confidence))

                            # CONFIDENCE OF SMOOTHED OUTPUT (optional)
                            smooth_conf = avg_confidence[smooth_index]

                            # Print smooth result
                            print("Smoothed:", labels[smooth_index], "Confidence:", smooth_conf)

                            best_index = int(np.argmax(avg_confidence))
                            best_conf = float(avg_confidence[best_index])
                            best_label = labels[best_index]

                            if ((best_conf >= CONF_THRESHOLD)):
                                if(best_label=="Remove"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.pop()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif(best_label=="RemoveAll"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.clear()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif(best_label=="ChangeModel"):
                                    self.useactionai=True
                                    print("Model Changed to actions")
                                if (not sentence and(best_label!="RemoveAll")and(best_label!="Remove")and(best_label!="ChangeModel")):
                                    prediction_buffer.clear()
                                    sentence.append(best_label)
                                elif (best_label != sentence[-1]and(best_label!="RemoveAll")and(best_label!="Remove")and(best_label!="ChangeModel")):
                                    prediction_buffer.clear()
                                    sentence.append(best_label)
                            else:
                                print("Below threshold – skipped.")
                            # Clear buffer for next 5-frame batch
                            prediction_buffer.clear()

                            await self.send(text_data=json.dumps({
                                'translation': ' '.join(sentence)
                            }))
                            smooth_index = int(np.argmax(avg_confidence))  # CONFIDENCE OF SMOOTHED OUTPUT (optional)

                            # Use smoothed label for drawing
                            final_label = labels[smooth_index]
                        else:
                            # Not enough frames yet → fallback to instant prediction
                            final_label = labels[index]

                    else:
                        k = imgSize / w
                        hCal = math.ceil(k * h)
                        hCal = min(hCal, imgSize)
                        imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                        imgResizeShape = imgResize.shape
                        hGap = math.ceil((imgSize - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize
                        cv2.imwrite(self.filename4, imgResize)

                        prediction, index = classifier.getPrediction(imgWhite, draw=False)

                        # Add to buffer
                        prediction_buffer.append(prediction)

                        # Keep buffer size fixed
                        if len(prediction_buffer) > BUFFER_SIZE:
                            prediction_buffer.pop(0)

                        # Only compute smoothed prediction when enough frames collected
                        if len(prediction_buffer) == BUFFER_SIZE:
                            # Average the confidence scores across frames
                            avg_confidence = np.mean(prediction_buffer, axis=0)
                            # Pick the highest-scoring label
                            smooth_index = int(np.argmax(avg_confidence))

                            # CONFIDENCE OF SMOOTHED OUTPUT (optional)
                            smooth_conf = avg_confidence[smooth_index]

                            # Print smooth result
                            print("Smoothed:", labels[smooth_index], "Confidence:", smooth_conf)

                            best_index = int(np.argmax(avg_confidence))
                            best_conf = float(avg_confidence[best_index])
                            best_label = labels[best_index]

                            if ((best_conf >= CONF_THRESHOLD)):
                                if(best_label=="Remove"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.pop()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif(best_label=="RemoveAll"):
                                    if sentence:  # prevent pop() on empty list
                                        sentence.clear()

                                    await self.send(text_data=json.dumps({
                                        "type": "translation_update",
                                        "translation": " ".join(sentence)
                                    }))
                                elif(best_label=="ChangeModel"):
                                    self.useactionai=True
                                    print("Model Changed to actions")

                                elif (not sentence and(best_label!="RemoveAll")and(best_label!="Remove")and(best_label!="ChangeModel")):
                                    prediction_buffer.clear()
                                    sentence.append(best_label)
                                elif (best_label != sentence[-1] and(best_label!="RemoveAll")and(best_label!="Remove")and(best_label!="ChangeModel")):
                                    sentence.append(best_label)
                            else:
                                print("Below threshold – skipped.")
                            # Clear buffer for next 5-frame batch
                            prediction_buffer.clear()

                            await self.send(text_data=json.dumps({
                                'translation': ' '.join(sentence)
                            }))

                            await asyncio.sleep(0)

#!/usr/bin/env python
# coding: utf-8

# # Import and Install Dependencies

# In[10]:


pip install tensorflow opencv-python mediapipe scikit-learn matplotlib


# In[2]:


import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import mediapipe as mp


# # keypoints using mp holistic

# In[3]:


mp_holistic=mp.solutions.holistic
mp_drawing=mp.solutions.drawing_utils


# In[4]:


def mediapipe_detection(image,model):
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB) # COLOR CONVERSION
    image.flags.writeable=False
    results=model.process(image)
    image.flags.writeable=True
    image=cv2.cvtColor(image, cv2.COLOR_RGB2BGR) #COLOR COVERSION
    return image,results


# In[5]:


def draw_landmarks(image,results):
    mp_drawing.draw_landmarks(image,results.face_landmarks,mp_holistic.FACEMESH_TESSELATION,
                             mp_drawing.DrawingSpec(color=(0,255,255), thickness=1, circle_radius=1),
                             mp_drawing.DrawingSpec(color=(0,0,0), thickness=2, circle_radius=2)
                             )                            
    mp_drawing.draw_landmarks(image,results.pose_landmarks,mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(60,260,95), thickness=1, circle_radius=1),
                             mp_drawing.DrawingSpec(color=(0,0,0), thickness=1, circle_radius=1)
                             )                                
    mp_drawing.draw_landmarks(image,results.left_hand_landmarks,mp_holistic.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(60,260,95), thickness=1, circle_radius=1),
                             mp_drawing.DrawingSpec(color=(0,0,0), thickness=1, circle_radius=1)
                             )                            
    mp_drawing.draw_landmarks(image,results.right_hand_landmarks,mp_holistic.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(60,260,95), thickness=1, circle_radius=1),
                             mp_drawing.DrawingSpec(color=(0,0,0), thickness=1, circle_radius=1)
                             )                            


# #Red: (0, 0, 255)
# Green: (0, 255, 0)
# Blue: (255, 0, 0)
# Yellow: (0, 255, 255)
# Cyan: (255, 255, 0)
# Magenta: (255, 0, 255)
# Black: (0, 0, 0)
# White: (255, 255, 255)
# Gray: (128, 128, 128)
# Orange: (0, 165, 255)
# Purple: (128, 0, 128)
# Brown: (42, 42, 165)
# Pink: (203, 192, 255)
# Light Blue: (230, 216, 173)
# Dark Green: (0, 100, 0) 

# In[6]:


cap = cv2.VideoCapture(0)
# Set mediapipe model 
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():

        # Read feed
        ret, frame = cap.read()

        # Make detections
        image, results = mediapipe_detection(frame, holistic)
        print(results)
        
        # Draw landmarks
        draw_landmarks(image, results)

        # Show to screen
        cv2.imshow('OpenCV Feed', image)

        # Break gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


# In[6]:


len(results.right_hand_landmarks.landmark)


# In[7]:


results.face_landmarks


# In[8]:


draw_landmarks(frame,results)


# In[9]:


plt.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


# # extract keypoint values

# In[10]:


len(results.pose_landmarks.landmark)


# In[7]:


pose=[]
for res in results.pose_landmarks.landmark:
    test=np.array([res.x,res.y,res.z,res.visibility])
    pose.append(test)


# In[8]:


pose=np.array([[res.x,res.y,res.z,res.visibility]for res in results.pose_landmarks.landmark])


# In[9]:


pose.shape


# In[10]:


pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
face= np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]). flatten() if results.face_landmarks else np.zeros(1404)
lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]). flatten() if results.left_hand_landmarks else np.zeros(21*3)
rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]). flatten() if results.right_hand_landmarks else np.zeros(21*3)


# In[15]:


len(results.face_landmarks.landmark)


# In[16]:


lh


# In[17]:


np.zeros(21*3)


# In[11]:


def extract_keypoints (results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face= np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]). flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]). flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]). flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])


# In[12]:


result_test = extract_keypoints(results)


# In[13]:


result_test


# In[14]:


np.save('0', result_test)


# In[15]:


np.load('0.npy')


# In[16]:


extract_keypoints(results)[:10]


# # Setup Folders for Collection

# In[18]:


# Path for exported data, numpy arrays
DATA_PATH = os.path.join('MP_Data') 

# Actions that we try to detectb
actions = np.array(['hello','thanks','super'])

# Thirty videos worth of data
no_sequences = 30

# Videos are going to be 30 frames in length
sequence_length = 30


# In[19]:


for action in actions: 
    for sequence in range(no_sequences):
        try: 
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass


# # Collect Keypoint Values for Training and Testing

# In[36]:


cap = cv2.VideoCapture(0)
# Set mediapipe model 
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    # NEW LOOP
    # Loop through actions
    for action in actions:
        # Loop through sequences aka videos
        for sequence in range(no_sequences):
            # Loop through video length aka sequence length
            for frame_num in range(sequence_length):

                # Read feed
                ret, frame = cap.read()

                # Make detections
                image, results = mediapipe_detection(frame, holistic)


                # Draw landmarks
                draw_landmarks(image, results)
                
                # NEW Apply wait logic
                if frame_num == 0: 
                    cv2.putText(image, 'STARTING COLLECTION', (120,200), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                    cv2.waitKey(2000)
                else: 
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                
                # NEW Export keypoints
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                # Break gracefully
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                    
    cap.release()
    cv2.destroyAllWindows()


# # Preprocess Data and Create Labels and Features

# In[20]:


from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
label_map = {label:num for num, label in enumerate(actions)}
sequences, labels=[], []
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            res=np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])


# In[21]:


np.array(sequences).shape
np.array(labels).shape
X = np.array(sequences)
X.shape
y = to_categorical(labels).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)
y_test.shape


# # Build and Train LSTM Neural Network

# In[22]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard


# In[23]:


log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

 


# In[24]:


model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))


# In[25]:


model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])


# In[26]:


model.fit(X_train, y_train, epochs=2000, callbacks=[tb_callback])


# In[27]:


model.summary()


# # Make Predictions

# In[28]:


res = model.predict(X_test)


# In[29]:


actions[np.argmax(res[1])]


# In[30]:


actions[np.argmax(y_test[2])]


# In[31]:


# Save Weights


# In[32]:


model.save('action.keras')


# # Evaluation using Confusion Matrix and Accuracy

# In[33]:


from sklearn.metrics import multilabel_confusion_matrix, accuracy_score


# In[34]:


yhat = model.predict(X_test)
ytrue = np.argmax(y_test, axis=1).tolist()
yhat = np.argmax(yhat, axis=1).tolist()


# In[35]:


multilabel_confusion_matrix(ytrue, yhat)


# In[36]:


accuracy_score(ytrue, yhat)


# # Test in Real Time

# In[37]:


colors = [(245,117,16), (117,245,16), (16,117,245)]
def prob_viz(res, actions, input_frame, colors):
    output_frame = input_frame.copy()
    
    # Ensure colors list is long enough
    if len(colors) < len(res):
        colors.extend([colors[-1]] * (len(res) - len(colors)))
    
    for num, prob in enumerate(res):
        cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), colors[num], -1)
        cv2.putText(output_frame, actions[num], (0, 85 + num * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    return output_frame


# In[38]:


from scipy import stats


# In[45]:


#plt.figure(figsize=(18,18))
plt.imshow(prob_viz(res, actions, image, colors))


# In[39]:


# 1. New detection variables
sequence = []
sentence = []
predictions = []
threshold = 0.1

cap = cv2.VideoCapture(0)
# Set mediapipe model 
with mp_holistic.Holistic(min_detection_confidence=0.1, min_tracking_confidence=0.1) as holistic:
    while cap.isOpened():

        # Read feed
        ret, frame = cap.read()

        # Make detections
        image, results = mediapipe_detection(frame, holistic)
        print(results)
        
        # Draw landmarks
        draw_landmarks(image, results)
        
        # 2. Prediction logic
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]
        
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            print(actions[np.argmax(res)])
            predictions.append(np.argmax(res))
            if np.unique(predictions[-10:])[0]==np.argmax(res): 
                if res[np.argmax(res)] > threshold: 
                    
                    if len(sentence) > 0: 
                        if actions[np.argmax(res)] != sentence[-1]:
                            sentence.append(actions[np.argmax(res)])
                    else:
                        sentence.append(actions[np.argmax(res)])

            if len(sentence) > 5: 
                sentence = sentence[-5:]

            # Viz probabilities
            image = prob_viz(res, actions, image, colors)
            
        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Show to screen
        cv2.imshow('OpenCV Feed', image)

        # Break gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


# In[50]:


cap.release()
cv2.destroyAllWindows()


# In[51]:


res[np.argmax(res)] > threshold


# In[52]:


model.predict(np.expand_dims(X_test[0], axis=0))


# In[ ]:





# In[ ]:





# In[ ]:





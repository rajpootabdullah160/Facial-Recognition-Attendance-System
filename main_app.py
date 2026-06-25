
# FACE RECOGNITION ATTENDANCE SYSTEM



import os
import cv2
import csv
import datetime
import numpy as np
import tensorflow as tf
import streamlit as st
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity


# CONFIGURATION

TARGET_FACE_SIZE = (160, 160)
FACE_DB_FILE = "face_database.npy"
ATTENDANCE_FILE = "attendance.csv"



# MODEL LOADER

@st.cache_resource
def load_mobilenet():
    try:
        base_model = MobileNetV2(
            input_shape=TARGET_FACE_SIZE + (3,),
            include_top=False,
            weights="imagenet"
        )
    except Exception:
        with tf.name_scope(None):
            base_model = MobileNetV2(
                input_shape=TARGET_FACE_SIZE + (3,),
                include_top=False,
                weights="imagenet"
            )
    x = base_model.output
    output = GlobalAveragePooling2D()(x)
    return Model(inputs=base_model.input, outputs=output)



# FEATURE EXTRACTION

def extract_features(model, face_image):
    try:
        face_image = cv2.resize(face_image, TARGET_FACE_SIZE)
        face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        face_image = tf.keras.applications.mobilenet_v2.preprocess_input(face_image)
        face_batch = np.expand_dims(face_image, axis=0)
        features = model.predict(face_batch, verbose=0)
        return features.flatten()
    except Exception as e:
        st.error(f"❌ Feature extraction error: {e}")
        return None



# DATABASE MANAGEMENT

def load_face_database():
    if os.path.exists(FACE_DB_FILE):
        return np.load(FACE_DB_FILE, allow_pickle=True).item()
    return {}


def save_face_database(face_database):
    np.save(FACE_DB_FILE, face_database)


def delete_all_faces():
    if os.path.exists(FACE_DB_FILE):
        os.remove(FACE_DB_FILE)
    st.success("🗑️ All faces deleted!")



# ATTENDANCE MANAGEMENT

def init_attendance_file():
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Name', 'Date', 'Time', 'Timestamp'])


def mark_attendance(name, marked_set):
    if name in marked_set:
        return False

    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    with open(ATTENDANCE_FILE, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([name, date_str, time_str, now.isoformat()])

    marked_set.add(name)
    st.write(f"✅ Attendance marked for {name} at {time_str}")
    return True


def delete_attendance(name_to_delete=None):
    """Delete one student's or all attendance records."""
    if not os.path.exists(ATTENDANCE_FILE):
        st.warning("⚠️ Attendance file not found.")
        return

    if name_to_delete is None:
        os.remove(ATTENDANCE_FILE)
        init_attendance_file()
        st.success("🗑️ All attendance records deleted!")
    else:
        try:
            with open(ATTENDANCE_FILE, 'r') as file:
                rows = list(csv.reader(file))
            header = rows[0]
            filtered_rows = [row for row in rows[1:] if row[0] != name_to_delete]

            with open(ATTENDANCE_FILE, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(filtered_rows)

            st.success(f"🧹 Attendance records for '{name_to_delete}' deleted successfully.")
        except Exception as e:
            st.error(f"Error deleting attendance: {e}")



# FACE DETECTION

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')



# FACE REGISTRATION

def register_face(name, num_samples=80):
    model = load_mobilenet()
    database = load_face_database()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Camera not found!")
        return

    st.info(f"📸 Registering {name}. Move your head slightly for better angles. Press 'q' to stop early.")
    samples, collected = [], 0
    frame_window = st.image([])

    while collected < num_samples:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                              scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        for (x, y, w, h) in faces:
            face = frame[y:y + h, x:x + w]
            features = extract_features(model, face)
            if features is not None:
                samples.append(features)
                collected += 1
                st.write(f"Captured sample {collected}/{num_samples}")

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

    if samples:
        avg_feat = np.mean(samples, axis=0)
        database[name] = avg_feat
        save_face_database(database)
        st.success(f"🎉 {name} successfully registered with {num_samples} samples!")
    else:
        st.error("❌ No face samples collected.")



# FACE RECOGNITION

def run_recognition(similarity_threshold):
    model = load_mobilenet()
    database = load_face_database()
    if not database:
        st.error("❌ No registered faces. Please register first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Camera not found!")
        return

    st.info("🎯 Recognition started. Press 'Stop Recognition' to end.")
    stop = st.button("🛑 Stop Recognition")

    marked_this_session = set()
    init_attendance_file()
    frame_window = st.image([])

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y + h, x:x + w]
            features = extract_features(model, face)
            if features is None:
                continue

            best_name, best_similarity = "Unknown", -1
            for name, db_feat in database.items():
                sim = cosine_similarity([features], [db_feat])[0][0]
                if sim > best_similarity:
                    best_similarity = sim
                    best_name = name

            accuracy = best_similarity * 100
            if best_similarity >= similarity_threshold:
                label = f"{best_name} ({accuracy:.1f}%)"
                color = (0, 255, 0)
                mark_attendance(best_name, marked_this_session)
            else:
                label = f"Unknown ({accuracy:.1f}%)"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if stop:
            break

    cap.release()
    st.success("📋 Recognition stopped.")



# STREAMLIT UI

st.set_page_config(page_title="Face Attendance System", page_icon="👤", layout="wide")

st.title("👤 Face Recognition Attendance System")

menu = st.sidebar.selectbox("Menu", ["Home", "Register Face", "Start Recognition", "View Attendance", "Delete All Faces"])

if menu == "Home":
    st.write("""
    ### Welcome to the Face Recognition Attendance System 👋  
    - Register your face (80 samples recommended)  
    - Start recognition live  
    - Unknown faces will be labeled 'Unknown'  
    - Accuracy percentage shown for each recognition  
    """)

elif menu == "Register Face":
    name = st.text_input("Enter name:")
    if st.button("Register"):
        if name:
            register_face(name)
        else:
            st.warning("Please enter a name first.")

elif menu == "Start Recognition":
    similarity_threshold = st.sidebar.slider("🔧 Similarity Threshold", 0.5, 0.95, 0.8, 0.01)
    run_recognition(similarity_threshold)

elif menu == "View Attendance":
    if os.path.exists(ATTENDANCE_FILE):
        try:
            data = np.genfromtxt(ATTENDANCE_FILE, delimiter=',', dtype=str, skip_header=1)
            if data.size == 0:
                st.info("📄 No attendance records yet.")
            else:
                if data.ndim == 1:
                    data = np.expand_dims(data, axis=0)
                st.dataframe({"Name": data[:, 0], "Date": data[:, 1], "Time": data[:, 2]})
                st.download_button("📥 Download CSV", open(ATTENDANCE_FILE, 'rb'), file_name="attendance.csv")

                # Delete attendance options
                st.subheader("🧹 Manage Attendance Records")
                delete_choice = st.radio("Choose an option:", ["Delete one student's record", "Delete all records"])

                if delete_choice == "Delete one student's record":
                    name_to_delete = st.text_input("Enter the student's name to delete:")
                    if st.button("Delete Record"):
                        if name_to_delete.strip():
                            delete_attendance(name_to_delete.strip())
                        else:
                            st.warning("Please enter a valid name.")
                elif delete_choice == "Delete all records":
                    if st.button("Delete All Attendance"):
                        delete_attendance()

        except Exception as e:
            st.error(f"Error reading attendance: {e}")
    else:
        st.info("📄 Attendance file not found.")

elif menu == "Delete All Faces":
    if st.button("Delete"):
        delete_all_faces()

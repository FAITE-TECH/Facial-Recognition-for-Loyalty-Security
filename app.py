import streamlit as st
import cv2
import numpy as np
import threading
import time
import queue
from src.main import FacialRecognitionApp
from utils.helpers import draw_detections

# Initialize thread-safe queue for sharing data between threads
frame_queue = queue.Queue(maxsize=1)
results_queue = queue.Queue(maxsize=1)

def process_frames(app, frame_queue, results_queue, stop_event):
    """Process frames in a separate thread"""
    while not stop_event.is_set():
        frame, results = app.process_frame()
        if frame is not None:
            # Update queues with new data
            try:
                frame_queue.put_nowait(frame)
                results_queue.put_nowait(results)
            except queue.Full:
                # If queue is full, skip this frame
                pass
        time.sleep(0.1)

# UI Layout
st.set_page_config(layout="wide")
st.title("Facial Recognition for Loyalty & Security")

# Initialize session state
if 'app' not in st.session_state:
    st.session_state.app = FacialRecognitionApp()
    st.session_state.running = False
    st.session_state.stop_event = threading.Event()
    st.session_state.processing_thread = None

# Control buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("Start Recognition"):
        if not st.session_state.running:
            st.session_state.running = True
            st.session_state.stop_event.clear()
            st.session_state.processing_thread = threading.Thread(
                target=process_frames,
                args=(st.session_state.app, frame_queue, results_queue, st.session_state.stop_event),
                daemon=True
            )
            st.session_state.processing_thread.start()
with col2:
    if st.button("Stop Recognition"):
        if st.session_state.running:
            st.session_state.running = False
            st.session_state.stop_event.set()
            if st.session_state.processing_thread:
                st.session_state.processing_thread.join(timeout=1.0)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Camera Feed")
    camera_placeholder = st.empty()
    
    # Try to get the latest frame from the queue
    try:
        frame = frame_queue.get_nowait()
        results = results_queue.get_nowait()
        
        frame = draw_detections(frame.copy(), results)
        camera_placeholder.image(frame, channels="BGR")
    except queue.Empty:
        camera_placeholder.info("Camera feed will appear here")

with col2:
    st.subheader("Recognition Events")
    try:
        events = st.session_state.app.get_recent_events()
        if events:
            for event in events:
                with st.expander(f"{event[1]} - {event[3]}"):
                    st.write(f"Person ID: {event[2]}")
                    st.write(f"Location: {event[4]}")
                    st.write(f"Confidence: {event[5]}")
        else:
            st.info("No recent events")
    except Exception as e:
        st.error(f"Error retrieving events: {str(e)}")

# Auto-refresh the page to update the display
if st.session_state.running:
    time.sleep(0.1)
    st.rerun()
import os
import sqlite3
import threading
from datetime import datetime
from config.settings import DATABASE_URL

class EventLogger:
    def __init__(self):
        # Extract the directory path from DATABASE_URL
        db_path = DATABASE_URL.replace("sqlite:///", "")
        db_dir = os.path.dirname(db_path)
        
        # Create directory if it doesn't exist
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
            
        self.db_path = db_path
        self._local = threading.local()
    
    @property
    def conn(self):
        if not hasattr(self._local, 'conn'):
            self._local.conn = sqlite3.connect(self.db_path)
            self._create_tables()
        return self._local.conn
    
    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS recognition_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            person_id TEXT,
            event_type TEXT,
            location TEXT,
            confidence REAL
        )
        """)
        self.conn.commit()
    
    def log_event(self, person_id, event_type, location="Main Entrance", confidence=None):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO recognition_events (timestamp, person_id, event_type, location, confidence) VALUES (?, ?, ?, ?, ?)",
            (timestamp, person_id, event_type, location, confidence)
        )
        self.conn.commit()
        return cursor.lastrowid
    
    def get_recent_events(self, limit=10):
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM recognition_events ORDER BY timestamp DESC LIMIT ?",
            (limit,)
        )
        return cursor.fetchall()
    
    def close(self):
        if hasattr(self._local, 'conn'):
            self._local.conn.close()
            del self._local.conn
"""
Database Module for Waste Detection Records

This module provides functionality to store and retrieve waste detection records
using SQLite database. It manages detection history, statistics, and analytics.
"""

import sqlite3
import pandas as pd
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WasteDetectionDB:
    """
    Database class for managing waste detection records.
    
    This class handles database creation, record insertion, and data retrieval
    for the waste management system.
    """
    
    def __init__(self, db_path: str = "data/waste_detections.db"):
        """
        Initialize the database connection and create tables if needed.
        
        Args:
            db_path (str): Path to the SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.connection = None
        self._connect()
        self._create_tables()
        
        logger.info(f"WasteDetectionDB initialized with database: {db_path}")
    
    def _connect(self) -> None:
        """Establish connection to the SQLite database."""
        try:
            self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.connection.row_factory = sqlite3.Row  # Enable dict-like access to rows
            logger.debug(f"Connected to database: {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise
    
    def _create_tables(self) -> None:
        """Create the necessary database tables if they don't exist."""
        try:
            cursor = self.connection.cursor()
            
            # Create detections table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    object_name TEXT NOT NULL,
                    waste_category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_x1 INTEGER,
                    bbox_y1 INTEGER,
                    bbox_x2 INTEGER,
                    bbox_y2 INTEGER,
                    image_path TEXT,
                    source_type TEXT DEFAULT 'unknown',
                    additional_info TEXT
                )
            """)
            
            # Create sessions table to track detection sessions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    source_type TEXT NOT NULL,
                    total_detections INTEGER DEFAULT 0,
                    session_notes TEXT
                )
            """)
            
            # Create waste_statistics table for aggregated data
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS waste_statistics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    waste_category TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    average_confidence REAL,
                    UNIQUE(date, waste_category)
                )
            """)
            
            self.connection.commit()
            logger.info("Database tables created successfully")
            
        except Exception as e:
            logger.error(f"Failed to create database tables: {e}")
            raise
    
    def add_detection(
        self,
        object_name: str,
        waste_category: str,
        confidence: float,
        bbox: Optional[List[int]] = None,
        image_path: Optional[str] = None,
        source_type: str = "unknown",
        additional_info: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Add a new detection record to the database.
        
        Args:
            object_name (str): Name of the detected object
            waste_category (str): Waste category classification
            confidence (float): Detection confidence score
            bbox (Optional[List[int]]): Bounding box coordinates [x1, y1, x2, y2]
            image_path (Optional[str]): Path to the source image
            source_type (str): Source of detection (webcam, upload, etc.)
            additional_info (Optional[Dict[str, Any]]): Additional metadata
            
        Returns:
            int: ID of the inserted record
        """
        try:
            cursor = self.connection.cursor()
            
            # Prepare bounding box data
            bbox_x1, bbox_y1, bbox_x2, bbox_y2 = bbox if bbox else (None, None, None, None)
            
            # Convert additional info to JSON string
            additional_info_json = json.dumps(additional_info) if additional_info else None
            
            # Insert the record
            cursor.execute("""
                INSERT INTO detections (
                    timestamp, object_name, waste_category, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, image_path,
                    source_type, additional_info
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                object_name,
                waste_category,
                confidence,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                image_path,
                source_type,
                additional_info_json
            ))
            
            record_id = cursor.lastrowid
            self.connection.commit()
            
            logger.debug(f"Added detection record: {object_name} -> {waste_category} (ID: {record_id})")
            return record_id
            
        except Exception as e:
            logger.error(f"Failed to add detection record: {e}")
            self.connection.rollback()
            raise
    
    def add_detection_batch(self, detections: List[Dict[str, Any]]) -> List[int]:
        """
        Add multiple detection records in a batch operation.
        
        Args:
            detections (List[Dict[str, Any]]): List of detection dictionaries
            
        Returns:
            List[int]: List of inserted record IDs
        """
        record_ids = []
        
        try:
            cursor = self.connection.cursor()
            
            for detection in detections:
                bbox = detection.get('bbox')
                bbox_x1, bbox_y1, bbox_x2, bbox_y2 = bbox if bbox else (None, None, None, None)
                
                additional_info_json = json.dumps(detection.get('additional_info')) if detection.get('additional_info') else None
                
                cursor.execute("""
                    INSERT INTO detections (
                        timestamp, object_name, waste_category, confidence,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2, image_path,
                        source_type, additional_info
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.now().isoformat(),
                    detection['object_name'],
                    detection['waste_category'],
                    detection['confidence'],
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    detection.get('image_path'),
                    detection.get('source_type', 'unknown'),
                    additional_info_json
                ))
                
                record_ids.append(cursor.lastrowid)
            
            self.connection.commit()
            logger.info(f"Added {len(detections)} detection records in batch")
            return record_ids
            
        except Exception as e:
            logger.error(f"Failed to add detection batch: {e}")
            self.connection.rollback()
            raise
    
    def get_recent_detections(self, limit: int = 100, hours: int = None, days: int = None) -> List[Dict[str, Any]]:
        """
        Get recent detection records.
        
        Args:
            limit (int): Maximum number of records to return
            hours (int): Number of hours to look back (takes precedence over days)
            days (int): Number of days to look back
            
        Returns:
            List[Dict[str, Any]]: List of detection records
        """
        try:
            cursor = self.connection.cursor()
            
            # Determine cutoff time
            if hours is not None:
                cutoff_time = (datetime.now() - timedelta(hours=hours)).isoformat()
            elif days is not None:
                cutoff_time = (datetime.now() - timedelta(days=days)).isoformat()
            else:
                cutoff_time = (datetime.now() - timedelta(hours=24)).isoformat()  # Default 24 hours
            
            cursor.execute("""
                SELECT * FROM detections 
                WHERE timestamp >= ?
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (cutoff_time, limit))
            
            records = []
            for row in cursor.fetchall():
                record = dict(row)
                # Parse additional_info JSON
                if record['additional_info']:
                    try:
                        record['additional_info'] = json.loads(record['additional_info'])
                    except (json.JSONDecodeError, TypeError):
                        record['additional_info'] = None
                records.append(record)
            
            logger.debug(f"Retrieved {len(records)} recent detections")
            return records
            
        except Exception as e:
            logger.error(f"Failed to get recent detections: {e}")
            return []
    
    def get_detections_by_category(self, category: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get detection records filtered by waste category.
        
        Args:
            category (str): Waste category to filter by
            limit (int): Maximum number of records to return
            
        Returns:
            List[Dict[str, Any]]: List of detection records
        """
        try:
            cursor = self.connection.cursor()
            
            cursor.execute("""
                SELECT * FROM detections 
                WHERE waste_category = ?
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (category, limit))
            
            records = []
            for row in cursor.fetchall():
                record = dict(row)
                if record['additional_info']:
                    record['additional_info'] = json.loads(record['additional_info'])
                records.append(record)
            
            logger.debug(f"Retrieved {len(records)} detections for category: {category}")
            return records
            
        except Exception as e:
            logger.error(f"Failed to get detections by category: {e}")
            return []
    
    def get_detection_statistics(self, days: int = 7) -> Dict[str, Any]:
        """
        Get detection statistics for the specified time period.
        
        Args:
            days (int): Number of days to analyze
            
        Returns:
            Dict[str, Any]: Statistics dictionary
        """
        try:
            cursor = self.connection.cursor()
            
            cutoff_time = (datetime.now() - timedelta(days=days)).isoformat()
            
            # Get total counts by category
            cursor.execute("""
                SELECT waste_category, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM detections 
                WHERE timestamp >= ?
                GROUP BY waste_category
                ORDER BY count DESC
            """, (cutoff_time,))
            
            category_stats = {}
            total_detections = 0
            
            for row in cursor.fetchall():
                category = row['waste_category']
                count = row['count']
                avg_confidence = row['avg_confidence']
                
                category_stats[category] = {
                    'count': count,
                    'avg_confidence': round(avg_confidence, 3),
                    'percentage': 0  # Will be calculated after getting total
                }
                total_detections += count
            
            # Calculate percentages
            for category in category_stats:
                category_stats[category]['percentage'] = round(
                    (category_stats[category]['count'] / total_detections) * 100, 1
                ) if total_detections > 0 else 0
            
            # Get daily counts
            cursor.execute("""
                SELECT DATE(timestamp) as date, COUNT(*) as count
                FROM detections 
                WHERE timestamp >= ?
                GROUP BY DATE(timestamp)
                ORDER BY date
            """, (cutoff_time,))
            
            daily_stats = {row['date']: row['count'] for row in cursor.fetchall()}
            
            # Get recyclable vs non-recyclable stats (based on categories)
            recyclable_categories = {'Plastic', 'Metal', 'Paper', 'Electronic'}
            recyclable_count = sum(
                stats['count'] for category, stats in category_stats.items() 
                if category in recyclable_categories
            )
            non_recyclable_count = total_detections - recyclable_count
            
            statistics = {
                'total_detections': total_detections,
                'category_breakdown': category_stats,
                'daily_counts': daily_stats,
                'recyclable_count': recyclable_count,
                'non_recyclable_count': non_recyclable_count,
                'recyclable_percentage': round(
                    (recyclable_count / total_detections) * 100, 1
                ) if total_detections > 0 else 0,
                'period_days': days
            }
            
            logger.debug(f"Generated statistics for {days} days: {total_detections} total detections")
            return statistics
            
        except Exception as e:
            logger.error(f"Failed to get detection statistics: {e}")
            return {}
    
    def get_detections_dataframe(self, limit: int = None) -> pd.DataFrame:
        """
        Get detection records as a pandas DataFrame for analysis.
        
        Args:
            limit (int): Maximum number of records to return
            
        Returns:
            pd.DataFrame: DataFrame containing detection records
        """
        try:
            query = "SELECT * FROM detections ORDER BY timestamp DESC"
            if limit:
                query += f" LIMIT {limit}"
            
            df = pd.read_sql_query(query, self.connection)
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            logger.debug(f"Retrieved {len(df)} records as DataFrame")
            return df
            
        except Exception as e:
            logger.error(f"Failed to get detections DataFrame: {e}")
            return pd.DataFrame()
    
    def export_to_csv(self, file_path: str, days: int = None) -> bool:
        """
        Export detection records to CSV file.
        
        Args:
            file_path (str): Path for the output CSV file
            days (int): Number of days to export (None for all records)
            
        Returns:
            bool: True if export successful, False otherwise
        """
        try:
            query = "SELECT * FROM detections"
            params = []
            
            if days:
                cutoff_time = (datetime.now() - timedelta(days=days)).isoformat()
                query += " WHERE timestamp >= ?"
                params.append(cutoff_time)
            
            query += " ORDER BY timestamp DESC"
            
            df = pd.read_sql_query(query, self.connection, params=params)
            df.to_csv(file_path, index=False)
            
            logger.info(f"Exported {len(df)} records to CSV: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export to CSV: {e}")
            return False
    
    def clear_old_records(self, days: int = 30) -> int:
        """
        Delete records older than specified number of days.
        
        Args:
            days (int): Number of days to keep
            
        Returns:
            int: Number of records deleted
        """
        try:
            cursor = self.connection.cursor()
            
            cutoff_time = (datetime.now() - timedelta(days=days)).isoformat()
            
            cursor.execute("DELETE FROM detections WHERE timestamp < ?", (cutoff_time,))
            deleted_count = cursor.rowcount
            
            self.connection.commit()
            
            logger.info(f"Deleted {deleted_count} old records (older than {days} days)")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to clear old records: {e}")
            return 0
    
    def get_database_info(self) -> Dict[str, Any]:
        """
        Get information about the database.
        
        Returns:
            Dict[str, Any]: Database information
        """
        try:
            cursor = self.connection.cursor()
            
            # Get total record count
            cursor.execute("SELECT COUNT(*) as total FROM detections")
            total_records = cursor.fetchone()['total']
            
            # Get date range
            cursor.execute("SELECT MIN(timestamp) as oldest, MAX(timestamp) as newest FROM detections")
            date_info = cursor.fetchone()
            
            # Get database file size
            db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
            
            info = {
                'database_path': str(self.db_path),
                'total_records': total_records,
                'oldest_record': date_info['oldest'],
                'newest_record': date_info['newest'],
                'database_size_bytes': db_size,
                'database_size_mb': round(db_size / (1024 * 1024), 2)
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Failed to get database info: {e}")
            return {}
    
    def close(self) -> None:
        """Close the database connection."""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")


def main():
    """Demonstration of the WasteDetectionDB functionality."""
    try:
        # Initialize database
        db = WasteDetectionDB("data/test_waste_detections.db")
        
        # Add some test records
        print("Adding test detection records...")
        test_detections = [
            {
                'object_name': 'bottle',
                'waste_category': 'Plastic',
                'confidence': 0.95,
                'bbox': [100, 100, 200, 200],
                'source_type': 'webcam'
            },
            {
                'object_name': 'can',
                'waste_category': 'Metal',
                'confidence': 0.88,
                'bbox': [150, 150, 250, 250],
                'source_type': 'upload'
            },
            {
                'object_name': 'apple',
                'waste_category': 'Organic',
                'confidence': 0.92,
                'source_type': 'webcam'
            }
        ]
        
        for detection in test_detections:
            db.add_detection(**detection)
        
        # Get statistics
        print("\nDetection Statistics:")
        stats = db.get_detection_statistics()
        print(f"Total detections: {stats['total_detections']}")
        print("Category breakdown:")
        for category, data in stats['category_breakdown'].items():
            print(f"  {category}: {data['count']} ({data['percentage']}%)")
        
        # Get recent detections
        print("\nRecent Detections:")
        recent = db.get_recent_detections(limit=5)
        for record in recent:
            print(f"  {record['timestamp']}: {record['object_name']} -> {record['waste_category']} ({record['confidence']:.2f})")
        
        # Get database info
        print("\nDatabase Info:")
        db_info = db.get_database_info()
        print(f"Total records: {db_info['total_records']}")
        print(f"Database size: {db_info['database_size_mb']} MB")
        
        # Export to CSV
        print("\nExporting to CSV...")
        db.export_to_csv("data/test_export.csv")
        
        # Close database
        db.close()
        print("\nWasteDetectionDB demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")


if __name__ == "__main__":
    main()
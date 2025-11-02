"""
Waste Classification Module

This module provides functionality to classify detected objects into appropriate waste categories.
It maps object names to waste types: Plastic, Metal, Organic, Electronic, Hazardous, or Paper.
"""

import logging
from typing import Dict, Optional, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WasteClassifier:
    """
    A classifier that maps detected objects to appropriate waste categories.
    
    Waste Categories:
    - Plastic: Bottles, containers, plastic bags, etc.
    - Metal: Cans, aluminum foil, metal containers, etc.
    - Organic: Food waste, fruits, vegetables, etc.
    - Electronic: Batteries, wires, electronic components, etc.
    - Hazardous: Batteries, chemicals, dangerous items, etc.
    - Paper: Paper products, cardboard, newspapers, etc.
    """
    
    def __init__(self):
        """Initialize the waste classifier with object-to-category mappings."""
        self.waste_mapping = self._initialize_waste_mapping()
        self.waste_categories = {
            "Plastic": {"color": (255, 0, 0), "recyclable": True},      # Blue
            "Metal": {"color": (0, 255, 0), "recyclable": True},       # Green  
            "Organic": {"color": (0, 165, 255), "recyclable": False},  # Orange
            "Electronic": {"color": (255, 255, 0), "recyclable": True}, # Cyan
            "Hazardous": {"color": (0, 0, 255), "recyclable": False},  # Red
            "Paper": {"color": (255, 0, 255), "recyclable": True},     # Magenta
            "Unknown": {"color": (128, 128, 128), "recyclable": False} # Gray
        }
        logger.info("Waste classifier initialized with %d object mappings", len(self.waste_mapping))
    
    def _initialize_waste_mapping(self) -> Dict[str, str]:
        """
        Initialize the mapping dictionary from object names to waste categories.
        
        Returns:
            Dict[str, str]: Dictionary mapping object names to waste categories
        """
        return {
            # Plastic items - Enhanced bottle detection
            "bottle": "Plastic",
            "plastic bottle": "Plastic",
            "water bottle": "Plastic",
            "soda bottle": "Plastic",
            "drink bottle": "Plastic",
            "beverage bottle": "Plastic",
            "juice bottle": "Plastic",
            "milk bottle": "Plastic",
            "detergent bottle": "Plastic",
            "shampoo bottle": "Plastic",
            "lotion bottle": "Plastic",
            "plastic bag": "Plastic",
            "plastic container": "Plastic",
            "container": "Plastic",
            "cup": "Plastic",
            "plastic cup": "Plastic",
            "disposable cup": "Plastic",
            "straw": "Plastic",
            "plastic spoon": "Plastic",
            "plastic fork": "Plastic",
            "plastic plate": "Plastic",
            "disposable plate": "Plastic",
            "yogurt container": "Plastic",
            "takeout container": "Plastic",
            "food container": "Plastic",
            
            # Metal items - Enhanced detection
            "can": "Metal",
            "soda can": "Metal",
            "beer can": "Metal",
            "aluminum can": "Metal",
            "tin can": "Metal",
            "metal bottle": "Metal",
            "aluminum foil": "Metal",
            "metal container": "Metal",
            "metal spoon": "Metal",
            "metal fork": "Metal",
            "metal knife": "Metal",
            "metal plate": "Metal",
            "scrap metal": "Metal",
            "metal scrap": "Metal",
            "aluminum": "Metal",
            "steel": "Metal",
            "iron": "Metal",
            "copper": "Metal",
            "brass": "Metal",
            "tin": "Metal",
            "metal wire": "Metal",
            "metal piece": "Metal",
            "metal object": "Metal",
            "foil": "Metal",
            
            # Organic waste
            "apple": "Organic",
            "banana": "Organic",
            "orange": "Organic",
            "food": "Organic",
            "fruit": "Organic",
            "vegetable": "Organic",
            "bread": "Organic",
            "sandwich": "Organic",
            "pizza": "Organic",
            "cake": "Organic",
            "food waste": "Organic",
            "leftovers": "Organic",
            "peel": "Organic",
            "core": "Organic",
            
            # Electronic waste
            "wire": "Electronic",
            "cable": "Electronic",
            "phone": "Electronic",
            "laptop": "Electronic",
            "computer": "Electronic",
            "keyboard": "Electronic",
            "mouse": "Electronic",
            "circuit board": "Electronic",
            "electronic component": "Electronic",
            "charger": "Electronic",
            "adapter": "Electronic",
            
            # Hazardous waste - Enhanced battery detection
            "battery": "Hazardous",
            "batteries": "Hazardous",
            "car battery": "Hazardous",
            "phone battery": "Hazardous",
            "laptop battery": "Hazardous",
            "aa battery": "Hazardous",
            "aaa battery": "Hazardous",
            "lithium battery": "Hazardous",
            "rechargeable battery": "Hazardous",
            "alkaline battery": "Hazardous",
            "cell battery": "Hazardous",
            "chemical": "Hazardous",
            "paint": "Hazardous",
            "solvent": "Hazardous",
            "oil": "Hazardous",
            "pesticide": "Hazardous",
            
            # Paper items
            "paper": "Paper",
            "newspaper": "Paper",
            "magazine": "Paper",
            "cardboard": "Paper",
            "box": "Paper",
            "paper bag": "Paper",
            "receipt": "Paper",
            "document": "Paper",
            "book": "Paper",
            "notebook": "Paper",
            "envelope": "Paper",
            "paper cup": "Paper",
            "paper plate": "Paper",
            "tissue": "Paper",
            "napkin": "Paper",
            
            # Additional common objects that might appear in waste detection
            "glass": "Metal",  # Glass bottles often detected as generic objects
            "wine glass": "Metal",
            "jar": "Plastic",  # Glass jars often misidentified
            "plastic": "Plastic",
            "trash": "Unknown",
            "garbage": "Unknown",
            "waste": "Unknown",
            
            # Common misclassifications - YOLOv8 sometimes confuses these
            "vase": "Plastic",  # Water bottles often detected as vases
            "flower vase": "Plastic",
            "ceramic vase": "Plastic",
        }
    
    def classify_object(self, object_name: str, detection_data: dict = None) -> str:
        """
        Classify a detected object into a waste category.
        
        Args:
            object_name (str): Name of the detected object
            detection_data (dict): Additional detection information including battery analysis
            
        Returns:
            str: Waste category (Plastic, Metal, Organic, Electronic, Hazardous, Paper, or Unknown)
        """
        if not object_name:
            return "Unknown"
        
        # Check for battery analysis first
        if detection_data and 'battery_analysis' in detection_data:
            battery_analysis = detection_data['battery_analysis']
            if battery_analysis.get('is_likely_battery', False):
                logger.info("Battery detected: %s -> Hazardous (confidence: %.1f%%)", 
                          object_name, battery_analysis.get('confidence', 0) * 100)
                return "Hazardous"  # Batteries are hazardous waste
        
        # Normalize the object name (lowercase, strip whitespace)
        normalized_name = object_name.lower().strip()
        
        # Special handling for common misclassifications
        category = self._handle_misclassifications(normalized_name)
        if category:
            logger.debug("Object '%s' reclassified from misdetection -> '%s'", object_name, category)
            return category
        
        # Direct lookup
        if normalized_name in self.waste_mapping:
            category = self.waste_mapping[normalized_name]
            logger.debug("Object '%s' classified as '%s'", object_name, category)
            return category
        
        # Fuzzy matching - check if any key is contained in the object name
        for key, category in self.waste_mapping.items():
            if key in normalized_name or normalized_name in key:
                logger.debug("Object '%s' fuzzy matched to '%s' -> '%s'", object_name, key, category)
                return category
        
        # No match found
        logger.warning("Object '%s' could not be classified, returning 'Unknown'", object_name)
        return "Unknown"
    
    def _handle_misclassifications(self, normalized_name: str) -> Optional[str]:
        """
        Handle common YOLOv8 misclassifications for various waste objects.
        
        Args:
            normalized_name (str): Normalized object name
            
        Returns:
            Optional[str]: Corrected waste category or None if no correction needed
        """
        # Vases are often water bottles or similar containers
        if normalized_name in ['vase', 'flower vase', 'ceramic vase']:
            logger.info("Detected '%s' - likely a bottle misclassified as vase", normalized_name)
            return "Plastic"
        
        # Metal objects sometimes misclassified
        if any(keyword in normalized_name for keyword in ['screw', 'nail', 'bolt', 'nut', 'washer']):
            logger.info("Detected '%s' - likely metal hardware", normalized_name)
            return "Metal"
        
        # Battery detection - YOLOv8 might detect batteries as these objects
        battery_like_objects = {
            'remote': 'Likely remote control (contains batteries)',
            'cell phone': 'Cell phone (contains battery)', 
            'book': 'Possibly battery pack if rectangular and small',
            'mouse': 'Computer mouse (often contains batteries)',
            'clock': 'Clock (often contains batteries)',
            'toothbrush': 'Electric toothbrush (contains battery)'
        }
        
        if normalized_name in battery_like_objects:
            logger.info("Detected '%s' - %s", normalized_name, battery_like_objects[normalized_name])
            # For now, classify as Electronic (they contain batteries)
            # Could be enhanced with size/context analysis for pure batteries
            return "Electronic"
        
        # Objects that might contain metal
        if any(keyword in normalized_name for keyword in ['scissors', 'knife', 'fork', 'spoon']):
            if normalized_name not in self.waste_mapping:  # Only if not already mapped
                logger.info("Detected '%s' - likely metal utensil", normalized_name)
                return "Metal"
        
        return None
    
    def classify_multiple_objects(self, object_names: List[str]) -> Dict[str, str]:
        """
        Classify multiple objects at once.
        
        Args:
            object_names (List[str]): List of object names to classify
            
        Returns:
            Dict[str, str]: Dictionary mapping object names to waste categories
        """
        return {obj_name: self.classify_object(obj_name) for obj_name in object_names}
    
    def get_category_info(self, category: str) -> Dict[str, any]:
        """
        Get information about a waste category including color and recyclability.
        
        Args:
            category (str): Waste category name
            
        Returns:
            Dict[str, any]: Dictionary containing category information
        """
        return self.waste_categories.get(category, self.waste_categories["Unknown"])
    
    def is_recyclable(self, category: str) -> bool:
        """
        Check if items in a waste category are recyclable.
        
        Args:
            category (str): Waste category name
            
        Returns:
            bool: True if recyclable, False otherwise
        """
        category_info = self.get_category_info(category)
        return category_info.get("recyclable", False)
    
    def get_category_color(self, category: str) -> tuple:
        """
        Get the display color for a waste category (BGR format for OpenCV).
        
        Args:
            category (str): Waste category name
            
        Returns:
            tuple: BGR color tuple for OpenCV
        """
        category_info = self.get_category_info(category)
        return category_info.get("color", (128, 128, 128))
    
    def add_custom_mapping(self, object_name: str, category: str) -> None:
        """
        Add a custom object-to-category mapping.
        
        Args:
            object_name (str): Object name to add
            category (str): Waste category to map to
        """
        if category in self.waste_categories:
            self.waste_mapping[object_name.lower().strip()] = category
            logger.info("Added custom mapping: '%s' -> '%s'", object_name, category)
        else:
            logger.error("Invalid category '%s'. Must be one of: %s", 
                        category, list(self.waste_categories.keys()))
    
    def get_statistics(self) -> Dict[str, int]:
        """
        Get statistics about the waste mapping.
        
        Returns:
            Dict[str, int]: Dictionary with category counts
        """
        stats = {}
        for category in self.waste_categories.keys():
            if category != "Unknown":
                stats[category] = sum(1 for cat in self.waste_mapping.values() if cat == category)
        return stats


def main():
    """Demonstration of the WasteClassifier functionality."""
    classifier = WasteClassifier()
    
    # Test classifications
    test_objects = [
        "bottle", "can", "apple", "battery", "wire", "paper", 
        "plastic bottle", "aluminum can", "banana peel", "unknown_item"
    ]
    
    print("Waste Classification Demo")
    print("=" * 40)
    
    for obj in test_objects:
        category = classifier.classify_object(obj)
        is_recyclable = classifier.is_recyclable(category)
        color = classifier.get_category_color(category)
        
        print(f"Object: {obj:<15} | Category: {category:<10} | Recyclable: {is_recyclable} | Color: {color}")
    
    print("\nCategory Statistics:")
    print("-" * 20)
    stats = classifier.get_statistics()
    for category, count in stats.items():
        print(f"{category}: {count} mappings")


if __name__ == "__main__":
    main()
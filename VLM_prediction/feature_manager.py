import json
import os
import random
from typing import Dict, List, Any, Optional

class FeatureManager:
    def __init__(self, config_path='features_config.json'):
        self.config_path = config_path
        self.config = self.load_config()
        
    def load_config(self) -> Dict:
        """Load feature configuration from JSON file."""
        try:
            with open(self.config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Feature config file {self.config_path} not found. Using default configuration.")
            return self.get_default_config()
        except json.JSONDecodeError as e:
            print(f"Error parsing {self.config_path}: {e}. Using default configuration.")
            return self.get_default_config()
    
    def get_default_config(self) -> Dict:
        """Return default configuration if config file is missing."""
        return {
            "features": {
                "gender": {"type": "categorical", "options": ["male", "female"], "required": True, "display_name": "Gender"},
                "age_group": {"type": "categorical", "options": ["[0–5]", "[5–12]", "[13–18]", "[18–28]", "[28–38]", "[38–48]", "[48–58]", "[58–68]", "68+"], "required": True, "display_name": "Age Group"},
                "exact_age": {"type": "numeric", "min_value": 0, "max_value": 100, "required": True, "display_name": "Exact Age"}
            },
            "client_settings": {"enabled_features": ["gender", "age_group", "exact_age"], "filter_sample_size": 10}
        }
    def get_all_features(self) -> List[str]:
        """Get all available features."""
        return list(self.config['features'].keys())
    
    def get_enabled_features(self) -> List[str]:
        """Get list of features enabled for the current client."""
        return self.config.get('client_settings', {}).get('enabled_features', [])
    
    def get_feature_config(self, feature_name: str) -> Dict:
        """Get configuration for a specific feature."""
        return self.config.get('features', {}).get(feature_name, {})
    
    def get_boolean_features(self) -> List[str]:
        """Get list of boolean features."""
        enabled = self.get_enabled_features()
        return [name for name in enabled 
                if self.get_feature_config(name).get('type') == 'boolean']
    
    def get_categorical_features(self) -> List[str]:
        """Get list of categorical features."""
        enabled = self.get_enabled_features()
        return [name for name in enabled 
                if self.get_feature_config(name).get('type') == 'categorical']
    
    def get_numeric_features(self) -> List[str]:
        """Get list of numeric features.""" 
        enabled = self.get_enabled_features()
        return [name for name in enabled 
                if self.get_feature_config(name).get('type') == 'numeric']
    
    def get_features_by_category(self, category: str) -> List[str]:
        """Get features belonging to a specific category."""
        enabled = self.get_enabled_features()
        categories = self.config.get('categories', {})
        category_features = categories.get(category, [])
        return [f for f in category_features if f in enabled]
    
    def generate_prompt(self) -> str:
        """Generate dynamic AI prompt based on enabled features."""
        enabled_features = self.get_enabled_features()
        features_config = self.config.get('features', {})
        
        # Build JSON structure for prompt
        json_structure = {}
        attributes = {}
        
        for feature in enabled_features:
            config = features_config.get(feature, {})
            feature_type = config.get('type', 'unknown')
            
            if feature_type == 'categorical':
                options = config.get('options', [])
                json_structure[feature] = f"one of: {', '.join(options)}"
            elif feature_type == 'numeric':
                min_val = config.get('min_value', 0)
                max_val = config.get('max_value', 100)
                json_structure[feature] = f"number between {min_val} and {max_val}"
            elif feature_type == 'boolean':
                attributes[feature] = "true or false"
        
        # If we have boolean features, nest them under attributes
        if attributes:
            json_structure['attributes'] = attributes
        
        # Create example JSON
        example_json = self._create_example_json(json_structure)
        
        prompt = f"""
You are an expert in demographic analysis of people in retail environments.
Analyze this cropped image of a person and classify the following attributes. 
Return ONLY a valid JSON response in exactly this format (no additional text or markdown):

{json.dumps(example_json, indent=2)}

Guidelines:
"""
        
        # Add specific guidelines for each feature
        for feature in enabled_features:
            config = features_config.get(feature, {})
            description = config.get('description', '')
            if description:
                prompt += f"- For {feature}: {description}\n"
        
        return prompt
    
    def _create_example_json(self, structure: Dict) -> Dict:
        """Create example JSON structure for the prompt."""
        example = {}
        for key, value in structure.items():
            if key == 'attributes' and isinstance(value, dict):
                example[key] = {attr: False for attr in value.keys()}
            elif 'one of:' in str(value):
                # Take first option as example
                options = str(value).replace('one of: ', '').split(', ')
                example[key] = options[0] if options else "unknown"
            elif 'number between' in str(value):
                example[key] = 25  # Default example number
            else:
                example[key] = str(value)
        return example
    
    def filter_data(self, data: List[Dict], filters: Dict[str, Any], sample_size: Optional[int] = None) -> List[Dict]:
        """Filter data based on feature criteria and return random sample."""
        if not filters:
            return data
        
        # Apply filters
        filtered_data = []
        for item in data:
            matches = True
            for feature, expected_value in filters.items():
                if feature == 'attributes':
                    # Handle nested attributes
                    for attr_name, attr_value in expected_value.items():
                        item_value = item.get(attr_name, False)
                        if isinstance(item_value, str):
                            item_value = item_value.lower() == 'true'
                        if item_value != attr_value:
                            matches = False
                            break
                else:
                    item_value = item.get(feature)
                    if item_value != expected_value:
                        matches = False
                        break
            
            if matches:
                filtered_data.append(item)
        
        # Return random sample if requested
        if sample_size and len(filtered_data) > sample_size:
            return random.sample(filtered_data, sample_size)
        
        return filtered_data
    
    def get_filter_sample_size(self) -> int:
        """Get default sample size for filtering."""
        return self.config.get('client_settings', {}).get('filter_sample_size', 10)
    
    
    
    def validate_data_item(self, item: Dict) -> bool:
        """Validate that a data item contains all required features."""
        required_features = [name for name in self.get_enabled_features() 
                           if self.get_feature_config(name).get('required', False)]
        
        for feature in required_features:
            if feature not in item:
                return False
        
        return True
    
    def get_feature_display_name(self, feature_name: str) -> str:
        """Get display name for a feature."""
        config = self.get_feature_config(feature_name)
        return config.get('display_name', feature_name.title())
    
    def export_vgg_attributes(self, annotations: Dict) -> Dict:
        """Export annotations in VGG format based on enabled features."""
        vgg_attributes = {}
        enabled_features = self.get_enabled_features()
        
        for feature in enabled_features:
            config = self.get_feature_config(feature)
            feature_type = config.get('type')
            
            if feature_type == 'boolean':
                value = annotations.get('attributes', {}).get(feature, False)
                vgg_attributes[feature] = str(value)
            elif feature_type in ['categorical', 'numeric']:
                value = annotations.get(feature, 'unknown')
                vgg_attributes[feature] = str(value)
        
        return vgg_attributes
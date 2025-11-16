"""Configuration loader"""
import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    def __init__(self):
        config_path = "config.json"
        with open(config_path) as f:
            self.data = json.load(f)
        
        # Load API key from environment
        self.api_key = os.getenv(self.data["llm"]["api_key_env"])
        if not self.api_key:
            raise ValueError(f"{self.data['llm']['api_key_env']} not found in environment")
    
    def get(self, key_path):
        """Get config value using dot notation: llm.model"""
        keys = key_path.split('.')
        value = self.data
        for key in keys:
            value = value[key]
        return value
    
    def get_path(self, key):
        """Get absolute path from config"""
        rel_path = self.data["paths"][key]
        return Path(__file__).parent.parent / rel_path

config = Config()

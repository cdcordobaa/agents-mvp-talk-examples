"""Handit.ai service initialization and configuration.
This file creates a singleton tracker instance that can be imported across your application."""

import os
from pathlib import Path
from dotenv import load_dotenv
from handit import HanditTracker

# Load environment variables from .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

# Create a singleton tracker instance
tracker = HanditTracker()  # Creates a global tracker instance for consistent tracing across the app

# Configure with your API key
api_key = os.getenv("HANDIT_API_KEY")
if api_key:
    tracker.config(api_key=api_key)  # Sets up authentication for Handit.ai services
else:
    print("Warning: HANDIT_API_KEY not found in environment variables") 
# === HASHICORP VAULT SECURITY ===
# This configuration retrieves API credentials from HashiCorp Vault
# NEVER hardcode credentials - always use Vault for enterprise security

import os
from datetime import datetime
import hvac  # HashiCorp Vault client

# ===================================================================
# HASHICORP VAULT CONFIGURATION
# ===================================================================
def load_vault_secrets():
    """
    Load TikTok API credentials from HashiCorp Vault.
    
    Returns:
        tuple: (client_key, client_secret)
    """
    # Vault connection parameters
    vault_addr = os.getenv('VAULT_ADDR', 'http://localhost:8200')
    vault_token = os.getenv('VAULT_TOKEN')
    secret_path = os.getenv('VAULT_SECRET_PATH', 'secret/data/tiktok')
    
    try:
        # Initialize Vault client
        client = hvac.Client(url=vault_addr, token=vault_token)
        
        # Verify authentication
        if not client.is_authenticated():
            raise Exception("❌ Vault authentication failed! Check VAULT_TOKEN.")
        
        # Read secrets from Vault
        secret_response = client.secrets.kv.v2.read_secret_version(
            path='tiktok',  # Path under secret/data/
            mount_point='secret'
        )
        
        # Extract credentials
        secrets = secret_response['data']['data']
        client_key = secrets.get('client_key')
        client_secret = secrets.get('client_secret')
        
        if not client_key or not client_secret:
            raise Exception("❌ Vault secrets missing 'client_key' or 'client_secret'")
        
        print("✅ Successfully loaded credentials from HashiCorp Vault")
        return client_key, client_secret
        
    except Exception as e:
        print(f"❌ Failed to load secrets from Vault: {e}")
        print(f"   Vault Address: {vault_addr}")
        print(f"   Secret Path: {secret_path}")
        raise

# Load API credentials from Vault
CLIENT_KEY, CLIENT_SECRET = load_vault_secrets()

# ===================================================================
# API RATE LIMITING
# ===================================================================
QPS = 5  # Queries Per Second - TikTok API allows max 5 requests/second
SLEEP_INTERVAL = 1 / QPS  # Calculates: 1/5 = 0.2 seconds between requests

# ===================================================================
# 3x3 FACTORIAL DESIGN VARIABLES
# ===================================================================

# === FACTOR 1: LANGUAGES ===
LANGUAGES = ["en", "it", "ro"]
# - "en" = English (control/baseline language)
# - "it" = Italian 
# - "ro" = Romanian

# === FACTOR 2: REGIONS ===
REGIONS = ["GB", "IT", "RO"]
# - "GB" = Great Britain (United Kingdom) - ISO country code
# - "IT" = Italy
# - "RO" = Romania

# ===================================================================
# TIME WINDOWS (Event-Based Temporal Design)
# ===================================================================
TIME_WINDOWS = [
    # === CHRISTMAS 2023 ===
    {
        "name": "Christmas_2023_Pre60",
        "start_date": "20231026",  # Oct 26, 2023
        "end_date": "20231124",    # Nov 24, 2023
    },
    {
        "name": "Christmas_2023_Pre30",
        "start_date": "20231125",  # Nov 25, 2023
        "end_date": "20231224",    # Dec 24, 2023
    },
    {
        "name": "Christmas_2023_Post30",
        "start_date": "20231225",  # Dec 25, 2023
        "end_date": "20240123",    # Jan 23, 2024
    },
    
    # === EASTER 2023 ===
    {
        "name": "Easter_2023_Pre60",
        "start_date": "20230208",  # Feb 8, 2023
        "end_date": "20230309",    # Mar 9, 2023
    },
    {
        "name": "Easter_2023_Pre30",
        "start_date": "20230310",  # Mar 10, 2023
        "end_date": "20230408",    # Apr 8, 2023
    },
    {
        "name": "Easter_2023_Post30",
        "start_date": "20230409",  # Apr 9, 2023
        "end_date": "20230508",    # May 8, 2023
    },
    
    # === CHRISTMAS 2024 ===
    {
        "name": "Christmas_2024_Pre60",
        "start_date": "20241026",  # Oct 26, 2024
        "end_date": "20241124",    # Nov 24, 2024
    },
    {
        "name": "Christmas_2024_Pre30",
        "start_date": "20241125",  # Nov 25, 2024
        "end_date": "20241224",    # Dec 24, 2024
    },
    {
        "name": "Christmas_2024_Post30",
        "start_date": "20241225",  # Dec 25, 2024
        "end_date": "20250123",    # Jan 23, 2025
    },
    
    # === EASTER 2024 ===
    {
        "name": "Easter_2024_Pre60",
        "start_date": "20240201",  # Feb 1, 2024
        "end_date": "20240229",    # Feb 29, 2024
    },
    {
        "name": "Easter_2024_Pre30",
        "start_date": "20240301",  # Mar 1, 2024
        "end_date": "20240330",    # Mar 30, 2024
    },
    {
        "name": "Easter_2024_Post30",
        "start_date": "20240331",  # Mar 31, 2024
        "end_date": "20240429",    # Apr 29, 2024
    },
]

# ===================================================================
# OUTPUT CONFIGURATION
# ===================================================================
# Data saved to a restricted location outside the code workspace
OUTPUT_DIR = "tiktok_data_3x3"  # Maps to /app/tiktok_data_3x3 in Docker
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "collection_progress.json")  # Tracks collection progress

# ===================================================================
# VIDEO FIELDS TO COLLECT
# ===================================================================
# These are the fields we'll request from TikTok's Video Query API
# Field names match the official TikTok Research API v2 documentation

VIDEO_FIELDS = [
    # === IDENTIFIERS ===
    "id",                      # Unique video identifier
    "create_time",             # Unix timestamp of video creation

    # === CONTENT METADATA ===
    "video_description",       # Video caption/description text
    "hashtag_names",          # List of hashtags
    "username",               # Creator's username

    # === ENGAGEMENT METRICS ===
    "like_count",             # Number of likes
    "comment_count",          # Number of comments
    "share_count",            # Number of shares
    "view_count",             # Number of views

    # === AUDIO/MUSIC ===
    "music_id",               # ID of the music/sound used
    "voice_to_text",          # Auto-generated speech-to-text transcription

    # === VIDEO PROPERTIES ===
    "region_code",            # Geographic region code (e.g., "GB", "IT", "RO")
    "video_duration",         # Length of video in seconds

    # === ADDITIONAL METADATA ===
    "effect_ids",             # List of visual effects used
    "playlist_id",            # Playlist identifier (if video is in playlist)

    # === HASHTAG METADATA ===
    "hashtag_info_list",      # Detailed hashtag information with counts

    # === TAGGING/MENTIONS ===
    "video_tag",              # User-applied tags/categories
    "video_mention_list",     # List of @mentioned users

    # === STICKERS/EFFECTS METADATA ===
    "sticker_info_list",      # Detailed sticker information
    "effect_info_list",       # Detailed effect information with names
]

# ===================================================================
# RESEARCH DESIGN SUMMARY
# ===================================================================
# 3 Languages × 3 Regions × 4 Time Windows = 36 data collection cells
# Each cell collects up to 10,000 videos per query
# Expected total: ~360,000 videos (depending on availability)

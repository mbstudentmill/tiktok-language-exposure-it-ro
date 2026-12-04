import os
import json
import pandas as pd
import time
import requests
from datetime import datetime, timezone
from config_vault import *

# TikTok Research API endpoint
API_BASE_URL = "https://open.tiktokapis.com/v2"
TOKEN_URL = f"{API_BASE_URL}/oauth/token/"
QUERY_URL = f"{API_BASE_URL}/research/video/query/"

# === Helper: Save / Load progress ===
def save_progress(window_name, region, start_date, end_date,
                 search_id=None, cursor=0, accumulated_videos=0):
    progress = {
        "window_name": window_name,
        "region": region,
        "start_date": start_date,
        "end_date": end_date,
        "search_id": search_id,
        "cursor": cursor,
        "accumulated_videos": accumulated_videos
    }
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(progress, f, indent=2)
    print(f"💾 Checkpoint: {window_name}/{region} | Cursor: {cursor} | Videos: {accumulated_videos}")

def load_progress():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            return json.load(f)
    return None

def get_access_token():
    data = {
        "client_key": CLIENT_KEY,
        "client_secret": CLIENT_SECRET,
        "grant_type": "client_credentials"
    }
    response = requests.post(TOKEN_URL, data=data)
    if response.status_code != 200:
        raise Exception(f"Failed to get access token: {response.text}")
    return response.json()["access_token"]

def query_videos(region, start_date, end_date, max_count=10000, cursor=0, search_id=None, access_token=None):
    query_body = {
        "query": {
            "and": [
                {
                    "operation": "IN",
                    "field_name": "region_code",
                    "field_values": [region]
                }
            ]
        },
        "start_date": start_date,
        "end_date": end_date,
        "max_count": min(max_count, 100),
        "cursor": cursor
    }
    if search_id:
        query_body["search_id"] = search_id
    fields_param = ",".join(VIDEO_FIELDS)
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }
    response = requests.post(
        f"{QUERY_URL}?fields={fields_param}",
        headers=headers,
        json=query_body
    )
    if response.status_code != 200:
        print(f"❌ API request failed: {response.status_code}")
        print(f"Response: {response.text}")
        return {"videos": [], "cursor": cursor, "has_more": False, "search_id": search_id}
    result = response.json()
    return {
        "videos": result.get("data", {}).get("videos", []),
        "cursor": result.get("data", {}).get("cursor", 0),
        "has_more": result.get("data", {}).get("has_more", False),
        "search_id": result.get("data", {}).get("search_id", search_id)
    }

def fetch_videos_for_region(window_name, start_date, end_date, region, max_videos=10000):
    print(f"\n📥 Fetching videos: {window_name} + {region}")
    print(f"   Date range: {start_date} to {end_date}")
    print(f"   Max videos: {max_videos}")
    access_token = get_access_token()
    all_videos = []
    cursor = 0
    search_id = None
    while len(all_videos) < max_videos:
        result = query_videos(region, start_date, end_date, max_count=max_videos - len(all_videos), cursor=cursor, search_id=search_id, access_token=access_token)
        videos = result["videos"]
        cursor = result["cursor"]
        has_more = result["has_more"]
        search_id = result["search_id"]
        if videos:
            all_videos.extend(videos)
            print(f"   ✅ Fetched {len(videos)} videos (total: {len(all_videos)})")
            save_progress(window_name, region, start_date, end_date, search_id, cursor, len(all_videos))
        if not has_more or len(videos) == 0:
            print(f"   ✅ Collection complete for {window_name}/{region}")
            break
        time.sleep(0.2)
    return all_videos

import os
import json
import pandas as pd
import time
import requests
from datetime import datetime
from config_vault import *

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    total_queries = len(TIME_WINDOWS) * len(REGIONS)
    query_count = 0
    
    for window in TIME_WINDOWS:
        window_name = window["name"]
        start_date = window["start_date"]
        end_date = window["end_date"]
        
        for region in REGIONS:
            query_count += 1
            print(f"\n[{query_count}/{total_queries}] Collecting: {window_name} + {region}")
            
            videos = fetch_videos_for_region(window_name, start_date, end_date, region, max_videos=100)  # PILOT: Limited to 100 videos per query to prove methodology. Increase to 10000 after validation.
            output_file = os.path.join(OUTPUT_DIR, f"{window_name}_{region}_all_videos.csv")
            
            if videos:
                df = pd.DataFrame(videos)
                # Ensure ALL configured VIDEO_FIELDS columns are present (fill with None if missing)
                for field in VIDEO_FIELDS:
                    if field not in df.columns:
                        df[field] = None
                # Reorder columns to match VIDEO_FIELDS order
                df = df[VIDEO_FIELDS]
                df.to_csv(output_file, index=False)
                print(f"   💾 Saved {len(videos)} videos to: {output_file}")
            else:
                print(f"   ⚠️  No videos found for {window_name}/{region}")
    
    print(f"\n✅ All queries complete! Total videos collected: Check your files.")

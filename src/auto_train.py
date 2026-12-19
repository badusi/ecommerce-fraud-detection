import schedule
import time
import json
import os
from utils import retrain_models, get_training_status

def auto_retrain_job():
    """Run auto-retrain if enabled"""
    config_file = 'models/auto_retrain_config.json'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        if config.get('enabled', False):
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Checking for retraining...")
            result = retrain_models()
            
            if result['status'] == 'success':
                print(f"✅ {result['message']}")
                print(f"   Samples: {result['samples']}")
            elif result['status'] == 'skipped':
                print(f"⏭️ {result['message']}")
            else:
                print(f"❌ Error: {result['message']}")

def start_auto_train():
    """Start the auto-retrain scheduler"""
    # Load config
    config_file = 'models/auto_retrain_config.json'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        if config.get('enabled', False):
            interval = config.get('interval', 24)
            schedule.every(interval).hours.do(auto_retrain_job)
            print(f"🔄 Auto-retrain scheduled every {interval} hours")
            
            # Run once immediately
            auto_retrain_job()
    
    # Keep running
    while True:
        schedule.run_pending()
        time.sleep(60)

if __name__ == "__main__":
    start_auto_train()
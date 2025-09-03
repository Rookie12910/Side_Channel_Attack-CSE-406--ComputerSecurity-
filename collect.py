import time
import json
import os
import signal
import sys
import random
import traceback
import socket
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
#from webdriver_manager.chrome import ChromeDriverManager
import database
from database import Database
from selenium.webdriver.common.keys import Keys

WEBSITES = [
    # websites of your choice
    "https://cse.buet.ac.bd/moodle/",
    "https://google.com",
    "https://prothomalo.com",
]

TRACES_PER_SITE = 1000
FINGERPRINTING_URL = "http://localhost:5000" 
OUTPUT_PATH = "dataset.json"

# Initialize the database to save trace data reliably
database.db = Database(WEBSITES)

""" Signal handler to ensure data is saved before quitting. """
def signal_handler(sig, frame):
    print("\nReceived termination signal. Exiting gracefully...")
    try:
        database.db.export_to_json(OUTPUT_PATH)
    except:
        pass
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)


"""
Some helper functions to make your life easier.
"""

def is_server_running(host='127.0.0.1', port=5000):
    """Check if the Flask server is running."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex((host, port))
    sock.close()
    return result == 0

def setup_webdriver():
    """Set up the Selenium WebDriver with Chrome options."""
    chrome_options = Options()
    chrome_options.add_argument("--window-size=1920,1080")
    service = Service(executable_path="chromedriver/chromedriver.exe") #added
    #service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    return driver

def retrieve_traces_from_backend(driver):
    """Retrieve traces from the backend API."""
    traces = driver.execute_script("""
        return fetch('/api/get_results')
            .then(response => response.ok ? response.json() : {traces: []})
            .then(data => data.traces || [])
            .catch(() => []);
    """)
    
    count = len(traces) if traces else 0
    print(f"  - Retrieved {count} traces from backend API" if count else "  - No traces found in backend storage")
    return traces or []

def clear_trace_results(driver, wait):
    """Clear all results from the backend by pressing the button."""
    clear_button = driver.find_element(By.XPATH, "//button[contains(text(), 'Clear Results')]")
    clear_button.click()

    wait.until(EC.text_to_be_present_in_element(
        (By.XPATH, "//div[@role='alert']"), "Results cleared."))
    
def is_collection_complete():
    """Check if target number of traces have been collected."""
    current_counts = database.db.get_traces_collected()
    remaining_counts = {website: max(0, TRACES_PER_SITE - count) 
                      for website, count in current_counts.items()}
    return sum(remaining_counts.values()) == 0

"""
Your implementation starts here.
"""
def collect_single_trace(driver, wait, website_url):
    """ Implement the trace collection logic here. 
    1. Open the fingerprinting website
    2. Click the button to collect trace
    3. Open the target website in a new tab
    4. Interact with the target website (scroll, click, etc.)
    5. Return to the fingerprinting tab and close the target website tab
    6. Wait for the trace to be collected
    7. Return success or failure status
    """
    try:
        # Open the fingerprinting website in the first tab
        driver.get(FINGERPRINTING_URL)
        # Click the 'Collect Trace' button
        driver.find_element(By.XPATH, "//button[contains(text(), 'Collect Trace')]").click()
        
        # Open the target website in a new tab
        driver.execute_script("window.open(arguments[0], '_blank');", website_url)
        driver.switch_to.window(driver.window_handles[1])
        # Wait for the page to load fully
        time.sleep(5) 

        # Check if the website is google.com to perform a specific action
        if "google.com" in website_url:
            print("  -> Simulating search on Google.com")
            # Find the search bar element, which has the name 'q'
            search_box = driver.find_element(By.NAME, "q")
            # Type a search query into the search bar
            search_box.send_keys("What is a side-channel attack?")
            # Simulate pressing the 'Enter' key to start the search
            search_box.send_keys(Keys.RETURN)
            # Wait for the search results to load
            time.sleep(5)
        else:
            # For all other websites, simulate user activity by scrolling
            print(f"  -> Simulating scroll on {website_url}")
            for _ in range(5):
                driver.execute_script("window.scrollBy(0, 250);")
                time.sleep(random.uniform(0.5, 1.5))
                
        # Close the target website's tab and switch back to the main tab
        driver.close()
        driver.switch_to.window(driver.window_handles[0])
        
        # Wait until the heatmap image is displayed
        wait.until(EC.presence_of_element_located((By.TAG_NAME, "img")))
        return True

    except Exception as e:
        print(f"An error occurred while collecting trace for {website_url}: {e}")
        traceback.print_exc()
        return False
    

def collect_fingerprints(driver, target_counts=None):
    """ Implement the main logic to collect fingerprints.
    1. Calculate the number of traces remaining for each website
    2. Open the fingerprinting website
    3. Collect traces for each website until the target number is reached
    4. Save the traces to the database
    5. Return the total number of new traces collected
    """
    wait = WebDriverWait(driver, 30)
    new_traces_collected = 0

    if target_counts is None:
        target_counts = {website: TRACES_PER_SITE for website in WEBSITES}

    for site_idx, website in enumerate(WEBSITES):
        traces_needed = target_counts.get(website, TRACES_PER_SITE)
        
        while database.db.get_traces_collected().get(website, 0) < traces_needed:
            print(f"Collecting trace for {website}...")
            if collect_single_trace(driver, wait, website):
                trace = retrieve_traces_from_backend(driver)
                if trace:
                    database.db.save_trace(website, site_idx, trace[-1])
                    new_traces_collected += 1
                clear_trace_results(driver, wait)
            else:
                print(f"Failed to collect trace for {website}. Retrying...")
                driver.get(FINGERPRINTING_URL)
                clear_trace_results(driver, wait)

    return new_traces_collected

def main():
    """ Implement the main function to start the collection process.
    1. Check if the Flask server is running
    2. Initialize the database
    3. Set up the WebDriver
    4. Start the collection process, continuing until the target number of traces is reached
    5. Handle any exceptions and ensure the WebDriver is closed at the end
    6. Export the collected data to a JSON file
    7. Retry if the collection is not complete
    """
    if not is_server_running():
        print("The Flask server is not running. Please start app.py in a separate terminal.")
        sys.exit(1)

    database.db.init_database()
    driver = setup_webdriver()
    
    try:
        while not is_collection_complete():
            collect_fingerprints(driver)
            if not is_collection_complete():
                print("Collection is not yet complete. Retrying in 10 seconds.")
                time.sleep(10)
    finally:
        print("Closing WebDriver.")
        driver.quit()

    database.db.export_to_json(OUTPUT_PATH)
    print("Automated data collection is complete.")

if __name__ == "__main__":
    main()

#!/bin/bash

# Script to log energy consumption based on values from a power
# meter, and save the samples in a CSV file every second.

# Getting input argument
PROJECT_DIRECTORY=$1
PM_SAMPLING_FN=$2
KEY=$3
URL="https://shelly-189-eu.shelly.cloud/v2/devices/api/get?auth_key="$KEY
DEVICE_ID=$4

# Create ec log folder
mkdir -p ${PROJECT_DIRECTORY}/experiments/ec_logs
#OUTPUT_CSV=${PROJECT_DIRECTORY}"/experiments/ec_logs/pm_ec_stats_$(date +%Y%m%d_%H%M%S).csv"
OUTPUT_CSV=$PROJECT_DIRECTORY/experiments/ec_logs/$PM_SAMPLING_FN
SAMPLE_INTERVAL=1 # Seconds

# --- Prepare CSV Header ---
CSV_HEADER="Timestamp,power,energy_consumption,voltage,current,frequency"
echo "$CSV_HEADER" > "$OUTPUT_CSV"

echo "Logging energy consumption to $OUTPUT_CSV every $SAMPLE_INTERVAL second(s)."

# --- Main Loop ---
while true; do
	CURRENT_TIMESTAMP=$(date +%Y-%m-%d_%H:%M:%S.%N | cut -b1-23) # Timestamp with milliseconds
	# Get values from the power meter API service
	
    # Check if jq is installed
    if ! command -v jq &> /dev/null
    then
        echo "Error: jq is not installed. Please install it to run this script."
        echo "For example, on Debian/Ubuntu: sudo apt-get install jq"
        exit 1
    fi

    # The JSON input provided by the user
	JSON_DATA=$(curl -X POST $URL -H 'Content-Type: application/json' -d '{"ids":["'$DEVICE_ID'"],"select":["status"],"pick":{"status":["switch:0"]}}')

    # Parse the values using jq
    apower=$(echo "$JSON_DATA" | jq -r '.[].status."switch:0".apower')
    voltage=$(echo "$JSON_DATA" | jq -r '.[].status."switch:0".voltage')
    freq=$(echo "$JSON_DATA" | jq -r '.[].status."switch:0".freq')
    current=$(echo "$JSON_DATA" | jq -r '.[].status."switch:0".current')

    # Print the parsed values
    echo "Apparent Power (apower): $apower"
    echo "Voltage: $voltage"
    echo "Frequency (freq): $freq"
    echo "Current: $current"

	# Convert from apparent power to energy consumption in a specific interval of 1sec
	ec=$(echo "scale=10; $apower * (1 / 3600)" | bc -l)

    # You can also use a single jq command to get all values if you prefer a different output format
    echo ""
    echo "--- Alternative Output ---"
    echo "$JSON_DATA" | jq -r '.[0].status."switch:0" | "Apparent Power: \(.apower)\nVoltage: \(.voltage)\nFrequency: \(.freq)\nCurrent: \(.current)"'

	echo "\"$CURRENT_TIMESTAMP\",$apower,$ec,$voltage,$current,$freq" >> "$OUTPUT_CSV"

    sleep "$SAMPLE_INTERVAL"
done

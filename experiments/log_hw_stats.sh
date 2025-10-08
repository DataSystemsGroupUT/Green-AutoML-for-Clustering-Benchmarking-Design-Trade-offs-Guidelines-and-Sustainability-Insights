#!/bin/bash

# Script to log CPU statistics (per-core or aggregate) and system
# Memory/Swap information from 'top' to a CSV file every second.

# Getting input argument
PROJECT_DIRECTORY=$1
CONTAINER_NAME=$2
HPC_OR_PC=$3

#OUTPUT_CSV=${PROJECT_DIRECTORY}"/cpu_mem_swap_stats_$(date +%Y%m%d_%H%M%S).csv"
OUTPUT_CSV=${PROJECT_DIRECTORY}/${CONTAINER_NAME}".csv"
SAMPLE_INTERVAL=1 # Seconds

# --- Helper to get number of CPU cores/threads ---
get_ncpus() {
    grep -c ^processor /proc/cpuinfo || echo 1 # Fallback to 1
}

# This function help to parse better the CPU usage parameters
extract_cpu_values() {
   local input_string="$1"
   local -a values

   # This command extracts lines like "0.0 us", "3.2 sy", etc.
   local extracted_lines
   extracted_lines=$(grep -oE '[0-9]+([.,][0-9]+)? (us|sy|ni|id|wa|hi|si|st)' <<< "$input_string")

   # This command takes the extracted lines, removes the alphabetic labels (us, sy, etc.)
   # and the space before them, leaving just the numbers, each on a new line.
   # Then, 'read' populates the 'values' array with these numbers.
   # Using a robust way to read newline-separated values into an array:
   IFS=$'\n' read -r -d '' -a values < <(echo "$extracted_lines" | tr -d '[:alpha:] ' && printf '\0')

   echo "${values[0]},${values[1]},${values[2]},${values[3]},${values[4]},${values[5]},${values[6]},${values[7]}"
}

# Parse the memory info
parse_mem_string() {
  local input_string="$1"
  UNIT=$(echo "$input_string" | awk '{print $1}') # MiB, GiB, or KiB

  # Initialize variables (good practice)
  local Mem_Total_MiB=""
  local Mem_Used_MiB=""
  local Mem_Free_MiB=""
  local Mem_BuffCache_MiB=""

  # Extract values using grep and sed with regular expressions
  # The 'sed -n' command with 's/pattern/replacement/p' is key here.
  # We capture the number group \([0-9.]*\) or \([0-9.]\+\) (one or more digits/dots)
  # between known text patterns like 'total', 'free', 'used', etc.

  # Memory Line Parsing
  MEM_TOTAL=$(echo "$input_string" | grep "MiB Mem" | sed -n 's/.*: *\([0-9.]\+\)[^0-9.]*total.*/\1/p')
  MEM_FREE=$(echo "$input_string" | grep "MiB Mem" | sed -n 's/.* \([0-9.]\+\)[^0-9.]*free.*/\1/p')
  MEM_USED=$(echo "$input_string" | grep "MiB Mem" | sed -n 's/.* \([0-9.]\+\)[^0-9.]*used.*/\1/p')
  MEM_BUFFCACHE=$(echo "$input_string" | grep "MiB Mem" | sed -n 's/.* \([0-9.]\+\)[^0-9.]*buff[-/]cache.*/\1/p') # handles "buff-cache" or "buff/cache"

  # Convert to MiB if necessary
  if [ "$UNIT" = "KiB" ]; then
    MEM_TOTAL_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_TOTAL / 1024}")
    MEM_FREE_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_FREE / 1024}")
    MEM_USED_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_USED / 1024}")
    MEM_BUFFCACHE_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_BUFFCACHE / 1024}")
  elif [ "$UNIT" = "GiB" ]; then
    MEM_TOTAL_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_TOTAL * 1024}")
    MEM_FREE_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_FREE * 1024}")
    MEM_USED_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_USED * 1024}")
    MEM_BUFFCACHE_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_BUFFCACHE * 1024}")
  else # Assume MiB
    MEM_TOTAL_MIB=$MEM_TOTAL
    MEM_FREE_MIB=$MEM_FREE
    MEM_USED_MIB=$MEM_USED
    MEM_BUFFCACHE_MIB=$MEM_BUFFCACHE
  fi

  # Print the extracted values
  echo "$MEM_TOTAL_MIB,$MEM_FREE_MIB,$MEM_USED_MIB,$MEM_BUFFCACHE_MIB"
}


# --- Initial Setup ---
NCPUS=$(get_ncpus)

# --- Prepare CSV Header ---
CSV_HEADER="Timestamp,Cpu_Number,Cpu_us,Cpu_sy,Cpu_ni,Cpu_id,Cpu_wa,Cpu_hi,Cpu_si,Cpu_st,Mem_Total_MiB,Mem_Used_MiB,Mem_Free_MiB,Mem_BuffCache_MiB,Swap_Total_MiB,Swap_Used_MiB,Swap_Free_MiB,Mem_Avail_MiB"
echo "$CSV_HEADER" > "$OUTPUT_CSV"

echo "Logging CPU, Memory, and Swap stats from 'top' to $OUTPUT_CSV every $SAMPLE_INTERVAL second(s)."

# --- Main Loop ---
while true; do
    CURRENT_TIMESTAMP=$(date +%Y-%m-%d_%H:%M:%S.%N | cut -b1-23) # Timestamp with milliseconds

    # Run top in batch mode for one iteration.
    # LC_ALL=C ensures consistent output format from top.
    # -w 512: Set width to avoid line wrapping.
    TOP_OUTPUT=$(LC_ALL=C top -b -n 1 -w 512) # TODO: add top for sharing CPU usage by CPU core

    # --- Parse Memory and Swap Statistics ---
    # These values will be the same for all CPU lines logged for this timestamp.
    # Default to N/A in case parsing fails or lines are not present.
    MEM_TOTAL_MIB="N/A"; MEM_USED_MIB="N/A"; MEM_FREE_MIB="N/A"; MEM_BUFFCACHE_MIB="N/A"
    SWAP_TOTAL_MIB="N/A"; SWAP_USED_MIB="N/A"; SWAP_FREE_MIB="N/A"; MEM_AVAIL_MIB="N/A"

    # Try to find memory line (can be "MiB Mem", "GiB Mem", "KiB Mem")
    MEM_LINE=$(echo "$TOP_OUTPUT" | grep -E "^(MiB Mem|GiB Mem|KiB Mem)[ ]*:")
    if [ -n "$MEM_LINE" ]; then
        #UNIT=$(echo "$MEM_LINE" | awk '{print $1}') # MiB, GiB, or KiB

	    if [ "$HPC_OR_PC" = "pc" ] || [ "$HPC_OR_PC" = "minipc" ]; then
            # Example: MiB Mem :   7783.9 total,   2408.3 free,   3490.5 used,   1885.1 buff/cache
            # Awk fields: $4=total, $6=free, $8=used, $10=buff/cache (approx.)
            MEM_TOTAL=$(echo "$MEM_LINE" | awk '{print $4}')
            MEM_FREE=$(echo "$MEM_LINE" | awk '{print $6}')
            MEM_USED=$(echo "$MEM_LINE" | awk '{print $8}')
            MEM_BUFFCACHE=$(echo "$MEM_LINE" | awk '{print $10}')

			PARSED_MEM_VALS="${MEM_TOTAL},${MEM_FREE},${MEM_USED},${MEM_BUFFCACHE}"
        elif [ "$HPC_OR_PC" = "hpc" ]; then
			# Memory here is usually larger
            # MiB Mem : 1031290.+total, 998861.0 free,  33815.7 used,   4772.9 buff/cache
			# 1031290.+total,,33766.5,998909.2,4773.8,

            #MEM_TOTAL=$(echo "$MEM_LINE" | awk '{print $4}')
			#MEM_TOTAL=${MEM_TOTAL::-8} # removing .+total,
            #MEM_FREE=$(echo "$MEM_LINE" | awk '{print $5}')
            #MEM_USED=$(echo "$MEM_LINE" | awk '{print $7}')
            #MEM_BUFFCACHE=$(echo "$MEM_LINE" | awk '{print $9}')

			# Parse Mem values
			PARSED_MEM_VALS=$(parse_mem_string "$MEM_LINE")
		fi
    fi

	# TODO: improve this parse, it is not ready as wrong values are gotten
    #SWAP_LINE=$(echo "$TOP_OUTPUT" | grep -E "^(MiB Swap|GiB Swap|KiB Swap)[ ]*:")
    #if [ -n "$SWAP_LINE" ]; then
    #    UNIT=$(echo "$SWAP_LINE" | awk '{print $1}') # MiB, GiB, or KiB
        # Example: MiB Swap:      0.0 total,      0.0 free,      0.0 used.   3681.8 avail Mem
        # Awk fields: $4=total, $6=free, $8=used, $(NF-2)=avail (approx.)
    #    SWAP_TOTAL=$(echo "$SWAP_LINE" | awk '{print $4}')
    #    SWAP_FREE=$(echo "$SWAP_LINE" | awk '{print $6}')
    #    SWAP_USED=$(echo "$SWAP_LINE" | awk '{print $8}')
    #    MEM_AVAIL=$(echo "$SWAP_LINE" | awk '{print $(NF-2)}') # Avail Mem from Swap line

    #    if [ "$UNIT" = "KiB" ]; then
    #        SWAP_TOTAL_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_TOTAL / 1024}")
    #        SWAP_FREE_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_FREE / 1024}")
    #        SWAP_USED_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_USED / 1024}")
    #        MEM_AVAIL_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_AVAIL / 1024}")
    #    elif [ "$UNIT" = "GiB" ]; then
    #        SWAP_TOTAL_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_TOTAL * 1024}")
    #        SWAP_FREE_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_FREE * 1024}")
    #        SWAP_USED_MIB=$(awk "BEGIN {printf \"%.1f\", $SWAP_USED * 1024}")
    #        MEM_AVAIL_MIB=$(awk "BEGIN {printf \"%.1f\", $MEM_AVAIL * 1024}")
    #    else # Assume MiB
    #        SWAP_TOTAL_MIB=$SWAP_TOTAL
    #        SWAP_FREE_MIB=$SWAP_FREE
    #        SWAP_USED_MIB=$SWAP_USED
    #        MEM_AVAIL_MIB=$MEM_AVAIL
    #    fi
    #fi

    #MEM_SWAP_STRING="${MEM_TOTAL_MIB},${MEM_USED_MIB},${MEM_FREE_MIB},${MEM_BUFFCACHE_MIB},${SWAP_TOTAL_MIB},${SWAP_USED_MIB},${SWAP_FREE_MIB},${MEM_AVAIL_MIB}"
    MEM_SWAP_STRING="${PARSED_MEM_VALS},${SWAP_TOTAL_MIB},${SWAP_USED_MIB},${SWAP_FREE_MIB},${MEM_AVAIL_MIB}"
	

    # --- Parse CPU Statistics ---
	

    # Try to parse per-core stats first
	# Is not ready yet to parce multicore CPU
	# TODO
    PER_CORE_FOUND_THIS_ITERATION=0
    for i in $(seq 0 $((NCPUS - 1))); do
        CPU_LINE=$(echo "$TOP_OUTPUT" | grep "^%Cpu${i} ") # Match lines like "%Cpu0  :"
        if [ -n "$CPU_LINE" ]; then
            PER_CORE_FOUND_THIS_ITERATION=1
            # Example: %Cpu0  :  0.7 us,  0.3 sy,  0.0 ni, 99.0 id,  0.0 wa,  0.0 hi,  0.0 si,  0.0 st
            CPU_DATA_STRING=$(echo "$CPU_LINE" | awk '{
                us=$2; sy=$4; ni=$6; id=$8; wa=$10; hi=$12; si=$14; st=$16;
                gsub(",","",us); gsub(",","",sy); gsub(",","",ni); gsub(",","",id);
                gsub(",","",wa); gsub(",","",hi); gsub(",","",si); gsub(",","",st);
                printf "Cpu%s,%s,%s,%s,%s,%s,%s,%s,%s", substr($1,5,length($1)-5), us, sy, ni, id, wa, hi, si, st;
            }') # substr($1,5,length($1)-5) extracts core number from "%CpuN :"
            echo "\"$CURRENT_TIMESTAMP\",$CPU_DATA_STRING,$MEM_SWAP_STRING" >> "$OUTPUT_CSV"
        fi
    done

    # If no per-core data found, parse aggregate CPU line
    if [ "$PER_CORE_FOUND_THIS_ITERATION" -eq 0 ]; then
        CPU_LINE_AGG=$(echo "$TOP_OUTPUT" | grep "^%Cpu(s):") # Match aggregate line like "%Cpu(s):"
         if [ -z "$CPU_LINE_AGG" ]; then # Fallback for some top versions
            CPU_LINE_AGG=$(echo "$TOP_OUTPUT" | grep "^%Cpu  :") # Match "%Cpu  :" (two spaces)
        fi

        if [ -n "$CPU_LINE_AGG" ]; then
            #CPU_DATA_STRING_AGG=$(echo "$CPU_LINE_AGG" | awk '{
            #    us=$2; sy=$4; ni=$6; id=$8; wa=$10; hi=$12; si=$14; st=$16;
            #    gsub(",","",us); gsub(",","",sy); gsub(",","",ni); gsub(",","",id);
            #    gsub(",","",wa); gsub(",","",hi); gsub(",","",si); gsub(",","",st);
            #    printf "Aggregate,%s,%s,%s,%s,%s,%s,%s,%s", us, sy, ni, id, wa, hi, si, st;
            #}')
			CPU_DATA_STRING_AGG='Aggregate,'$(extract_cpu_values "$CPU_LINE_AGG")

            echo "\"$CURRENT_TIMESTAMP\",$CPU_DATA_STRING_AGG,$MEM_SWAP_STRING" >> "$OUTPUT_CSV"

        else
            # If no CPU data at all, print with N/A for CPU fields
            echo "\"$CURRENT_TIMESTAMP\",N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,$MEM_SWAP_STRING" >> "$OUTPUT_CSV"
        fi
    fi

    sleep "$SAMPLE_INTERVAL"
done
